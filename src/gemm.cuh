// Matrix multiplies with the shapes of Llama-3-8B, through cuBLAS or cuBLASLt, and the synthetic GEMV.
//
// Every shape computes out[M x N] = activations[M x K] * weights[N x K]^T in bf16, where M is the
// number of tokens. cuBLAS chooses the GPU kernel itself. With cuBLASLt we can choose one of its candidates.
#pragma once
#include "partitions.cuh"
#include <random>

struct Shape { int M, N, K; };

inline size_t round_up_256(size_t bytes) { return (bytes + 255) & ~(size_t)255; }
constexpr size_t WORKSPACE = (size_t)32 << 20;

// name[:batch size] -> shape
inline bool shape_of(const std::string& name, int batch, Shape& s) {
    if (name == "prefill") s = {512, 4096, 4096};             // attention output projection, 512 tokens
    else if (name == "prefill2") s = {4096, 28672, 4096};     // gate and up projection, 4,096 tokens
    else if (name == "prefill-down") s = {4096, 4096, 14336}; // down projection, 4,096 tokens
    else if (name == "decode") s = {batch, 28672, 4096};      // gate and up projection, one token per sequence
    else if (name == "decode2") s = {batch, 4096, 14336};     // down projection, one token per sequence
    else return false;
    return true;
}

// ---- cuBLASLt kernel candidates -------------------------------------------------------------

struct Candidate { cublasLtMatmulAlgo_t algo; int id; uint32_t tile, split_k; float waves; };

struct LtGemm {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatmulDesc_t op = nullptr;
    cublasLtMatrixLayout_t a = nullptr, b = nullptr, d = nullptr;

    // Uses the context that is current now.
    void create(const Shape& s) {
        BLASLT(cublasLtCreate(&handle));
        BLASLT(cublasLtMatmulDescCreate(&op, CUBLAS_COMPUTE_32F, CUDA_R_32F));
        cublasOperation_t t = CUBLAS_OP_T, n = CUBLAS_OP_N;
        BLASLT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSA, &t, sizeof t));
        BLASLT(cublasLtMatmulDescSetAttribute(op, CUBLASLT_MATMUL_DESC_TRANSB, &n, sizeof n));
        BLASLT(cublasLtMatrixLayoutCreate(&a, CUDA_R_16BF, s.K, s.M, s.K));
        BLASLT(cublasLtMatrixLayoutCreate(&b, CUDA_R_16BF, s.K, s.N, s.K));
        BLASLT(cublasLtMatrixLayoutCreate(&d, CUDA_R_16BF, s.M, s.N, s.M));
    }

    // The candidates in the order in which the heuristic ranks them.
    std::vector<Candidate> candidates() const {
        const int at_most = 16;
        cublasLtMatmulPreference_t preference;
        BLASLT(cublasLtMatmulPreferenceCreate(&preference));
        size_t workspace = WORKSPACE;
        BLASLT(cublasLtMatmulPreferenceSetAttribute(preference, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace, sizeof workspace));
        std::vector<cublasLtMatmulHeuristicResult_t> found(at_most);
        int n = 0;
        BLASLT(cublasLtMatmulAlgoGetHeuristic(handle, op, a, b, d, d, preference, at_most, found.data(), &n));
        BLASLT(cublasLtMatmulPreferenceDestroy(preference));
        std::vector<Candidate> out;
        for (int i = 0; i < n; ++i) {
            if (found[i].state != CUBLAS_STATUS_SUCCESS) continue;
            Candidate c{found[i].algo, 0, 0, 0, found[i].wavesCount};
            size_t size;
            BLASLT(cublasLtMatmulAlgoConfigGetAttribute(&c.algo, CUBLASLT_ALGO_CONFIG_ID, &c.id, sizeof c.id, &size));
            BLASLT(cublasLtMatmulAlgoConfigGetAttribute(&c.algo, CUBLASLT_ALGO_CONFIG_TILE_ID, &c.tile, sizeof c.tile, &size));
            BLASLT(cublasLtMatmulAlgoConfigGetAttribute(&c.algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &c.split_k, sizeof c.split_k, &size));
            out.push_back(c);
        }
        return out;
    }
};

// ---- one matrix multiply in one partition ---------------------------------------------------

struct GemmOptions {
    int candidate = -1;      // cuBLASLt candidate to run, or -1 to let cuBLAS choose
    int gemv_loads = 0;      // > 0: run the synthetic GEMV instead, with this many loads per thread
    int gemv_blocks = 0;     // thread blocks per SM of the synthetic GEMV
    int weight_copies = 1;   // launches cycle through this many copies of the weights
};

class Gemm {
    const Partition* part = nullptr;
    GemmOptions opt;
    cublasHandle_t blas = nullptr;
    LtGemm lt;
    cublasLtMatmulAlgo_t algo{};
    void* workspace = nullptr;
    float* gemv_out = nullptr;
    long launches = 0;
    static constexpr uint32_t SEED_X = 0x1234567u, SEED_W = 0x7654321u;

    void launch_gemv(const __nv_bfloat16* w) {
        const unsigned blocks = opt.gemv_blocks * part->sms;
        const size_t shared = shape.K * sizeof(float);
        if (opt.gemv_loads == 4) synthetic_gemv<4><<<blocks, 256, shared, part->stream()>>>(w, x, gemv_out, shape.N, shape.K);
        else synthetic_gemv<8><<<blocks, 256, shared, part->stream()>>>(w, x, gemv_out, shape.N, shape.K);
        CUDA(cudaGetLastError());
    }

    // Compares 64 outputs with a double-precision dot product on the host.
    void check_output() {
        launch();
        part->wait();
        std::mt19937 rng(12345u);
        std::vector<double> want, got;
        double squares = 0;
        for (int s = 0; s < 64; ++s) {
            const int m = s == 0 ? 0 : s == 1 ? shape.M - 1 : (int)(rng() % (unsigned)shape.M);
            const int n = s == 0 ? 0 : s == 1 ? shape.N - 1 : (int)(rng() % (unsigned)shape.N);
            double sum = 0;
            for (int k = 0; k < shape.K; ++k)
                sum += (double)matrix_value((size_t)m * shape.K + k, SEED_X) * (double)matrix_value((size_t)n * shape.K + k, SEED_W);
            double value;
            if (opt.gemv_loads) {
                float v;
                CUDA(cudaMemcpy(&v, gemv_out + n, sizeof v, cudaMemcpyDeviceToHost));
                value = v;
            } else {
                __nv_bfloat16 v;   // cuBLASLt writes M x N, cuBLAS writes N x M, both column-major
                const size_t at = opt.candidate >= 0 ? (size_t)n * shape.M + m : (size_t)m * shape.N + n;
                CUDA(cudaMemcpy(&v, out + at, sizeof v, cudaMemcpyDeviceToHost));
                value = __bfloat162float(v);
            }
            want.push_back(sum); got.push_back(value); squares += sum * sum;
        }
        const double typical = std::sqrt(squares / want.size());
        for (size_t i = 0; i < want.size(); ++i)
            if (!(std::fabs(got[i] - want[i]) <= 2e-2 * std::max(std::fabs(want[i]), typical)))
                die("wrong result: expected " + std::to_string(want[i]) + ", got " + std::to_string(got[i]));
    }

public:
    Shape shape{};
    size_t bytes = 0;                    // activations, weights and output
    __nv_bfloat16 *x = nullptr, *out = nullptr;
    std::vector<__nv_bfloat16*> weights;

    void create(const Partition& p, const Shape& s, const GemmOptions& options) {
        part = &p; shape = s; opt = options;
        p.use();
        const size_t nx = (size_t)s.M * s.K, nw = (size_t)s.N * s.K, nout = (size_t)s.M * s.N;
        bytes = round_up_256(2 * nx) + round_up_256(2 * nw) + round_up_256(2 * nout);

        // One allocation for the activations, the first copy of the weights and the output.
        char* base;
        CUDA(cudaMalloc((void**)&base, bytes));
        x = (__nv_bfloat16*)base;
        weights = {(__nv_bfloat16*)(base + round_up_256(2 * nx))};
        out = (__nv_bfloat16*)(base + round_up_256(2 * nx) + round_up_256(2 * nw));
        fill_matrix<<<256, 256, 0, p.stream()>>>(x, nx, SEED_X);
        fill_matrix<<<256, 256, 0, p.stream()>>>(weights[0], nw, SEED_W);
        CUDA(cudaGetLastError());
        for (int i = 1; i < opt.weight_copies; ++i) {
            __nv_bfloat16* copy;
            CUDA(cudaMalloc((void**)&copy, 2 * nw));
            CUDA(cudaMemcpyAsync(copy, weights[0], 2 * nw, cudaMemcpyDeviceToDevice, p.stream()));
            weights.push_back(copy);
        }

        if (opt.gemv_loads) {
            if (s.M != 1 || (opt.gemv_loads != 4 && opt.gemv_loads != 8)) die("the synthetic GEMV takes 4 or 8 loads and one column");
            CUDA(cudaMalloc((void**)&gemv_out, s.N * sizeof(float)));
            int resident = 0;   // all blocks must fit on the SMs at once, or fewer bytes are in flight than we say
            const size_t shared = s.K * sizeof(float);
            if (opt.gemv_loads == 4) CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, synthetic_gemv<4>, 256, shared));
            else CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&resident, synthetic_gemv<8>, 256, shared));
            if (opt.gemv_blocks < 1 || resident < opt.gemv_blocks) die("at most " + std::to_string(resident) + " blocks of the synthetic GEMV fit on an SM");
        } else {
            CUDA(cudaMalloc(&workspace, WORKSPACE));
            if (opt.candidate >= 0) {
                lt.create(s);
                const std::vector<Candidate> c = lt.candidates();
                if (opt.candidate >= (int)c.size()) die("cuBLASLt returned only " + std::to_string(c.size()) + " candidates");
                algo = c[opt.candidate].algo;
            } else {
                BLAS(cublasCreate(&blas));
                BLAS(cublasSetStream(blas, p.stream()));
                BLAS(cublasSetWorkspace(blas, workspace, WORKSPACE));
            }
        }
        check_output();
    }

    // Queues one matrix multiply. The context of the partition must be current.
    void launch() {
        const __nv_bfloat16* w = weights[launches++ % weights.size()];
        const float one = 1.f, zero = 0.f;
        if (opt.gemv_loads) launch_gemv(w);
        else if (opt.candidate >= 0)
            BLASLT(cublasLtMatmul(lt.handle, lt.op, &one, x, lt.a, w, lt.b, &zero, out, lt.d, out, lt.d, &algo, workspace, WORKSPACE, part->stream()));
        else   // the call that PyTorch's F.linear makes
            BLAS(cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, shape.N, shape.M, shape.K, &one, w, CUDA_R_16BF, shape.K,
                              x, CUDA_R_16BF, shape.K, &zero, out, CUDA_R_16BF, shape.N, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
    }

    // Median time of n launches, after three launches that are not timed.
    double time_ms(int n) {
        part->use();
        for (int i = 0; i < 3; ++i) launch();
        std::vector<cudaEvent_t> ev(n + 1);
        for (auto& e : ev) CUDA(cudaEventCreate(&e));
        CUDA(cudaEventRecord(ev[0], part->stream()));
        for (int i = 0; i < n; ++i) { launch(); CUDA(cudaEventRecord(ev[i + 1], part->stream())); }
        part->wait();
        std::vector<double> t(n);
        for (int i = 0; i < n; ++i) { float ms; CUDA(cudaEventElapsedTime(&ms, ev[i], ev[i + 1])); t[i] = ms; }
        for (auto& e : ev) CUDA(cudaEventDestroy(e));
        return median(t);
    }
};
