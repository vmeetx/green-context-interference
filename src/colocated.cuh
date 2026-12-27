// The colocated kernel: runs in the other partition from start() until stop().
#pragma once
#include "measured.cuh"
#include <atomic>
#include <chrono>
#include <thread>

struct ColocatedOptions {
    std::string kernel = "none";   // a cuBLAS kernel, gemv, stream, reader, spin or none
    int active_percent = 100;      // share of the time in which the kernel runs, see PERIOD_NS
    int pause_cycles = 0;          // reader: wait after every 2 KiB that a warp reads
    int candidate = -1;            // cuBLASLt candidate, or -1 for cuBLAS
    int gemv_loads = 4, gemv_blocks = 2;
};

// What the colocated kernel did between start() and stop(). Times are from the GPU timer.
struct Activity {
    u64 start_ns = 0, stop_ns = 0, bytes = 0;
    std::vector<std::pair<u64, u64>> launches;   // start and stop of every matrix multiply

    double gbps() const { return stop_ns > start_ns ? (double)bytes / (double)(stop_ns - start_ns) : NAN; }

    // Share of [from, to] in which a launch was running.
    double busy(u64 from, u64 to) const {
        double ns = 0;
        for (const auto& l : launches) ns += overlap(l, from, to);
        return ns / (double)(to - from);
    }
    // Number of launches inside [from, to]; a launch that is partly inside counts for that part.
    double launches_in(u64 from, u64 to) const {
        double n = 0;
        for (const auto& l : launches) if (l.second > l.first) n += overlap(l, from, to) / (double)(l.second - l.first);
        return n;
    }
private:
    static double overlap(const std::pair<u64, u64>& l, u64 from, u64 to) {
        const u64 a = std::max(l.first, from), b = std::min(l.second, to);
        return b > a ? (double)(b - a) : 0.0;
    }
};

class ColocatedKernel {
    // With --active below 100 the reader follows this period exactly. A matrix multiply cannot stop halfway: it runs
    // the whole number of launches (at least one) closest to its share of the period, then idles in proportion.
    static constexpr u64 PERIOD_NS = 200000;
    static constexpr size_t READER_BYTES = (size_t)256 << 20;
    static constexpr long MAX_LAUNCHES = 1L << 16;
    enum Kind { NONE, READER, SPIN, GEMM };

    const Partition& part;
    const Shared& shared;
    Kind kind = NONE;
    ColocatedOptions opt;

    // reader and spin: one launch that runs until *stop_flag is set
    unsigned blocks = 0;
    uint4 *buffer = nullptr, *sink = nullptr;
    ReaderResult* result = nullptr;
    uint32_t* stop_flag = nullptr;

    // matrix multiplies: a host thread keeps up to four launches queued
    std::thread feeder;
    std::atomic<bool> stop_feeding{false};
    u64* times = nullptr;             // on the GPU: start and stop of every launch
    long launch_count = 0;
    long launches_per_period = 1;
    u64 idle_ns = 0;

    void feed() {
        part.use();
        SharedFlags* flags = shared.device();
        cudaEvent_t queued[4];
        for (auto& e : queued) CUDA(cudaEventCreate(&e));
        long n = 0;
        for (long item = 0; !stop_feeding; ++item) {
            if (item >= 4) CUDA(cudaEventSynchronize(queued[item % 4]));
            if (idle_ns && item % (launches_per_period + 1) == launches_per_period) {
                read_clock<<<1, 1, 0, part.stream()>>>(nullptr, idle_ns, nullptr);   // one spinning thread: no memory traffic
            } else {
                if (n == MAX_LAUNCHES) die("too many colocated launches in one block");
                timestamp<<<1, 1, 0, part.stream()>>>(times + 2 * n, nullptr);
                gemm.launch();
                timestamp<<<1, 1, 0, part.stream()>>>(times + 2 * n + 1, n == 0 ? &flags->colocated_started : nullptr);
                ++n;
            }
            CUDA(cudaGetLastError());
            CUDA(cudaEventRecord(queued[item % 4], part.stream()));
        }
        part.wait();
        for (auto& e : queued) CUDA(cudaEventDestroy(e));
        launch_count = n;
    }

    void start_reader() {
        const ReaderResult empty{0, ~0ull, 0};
        CUDA(cudaMemcpyAsync(result, &empty, sizeof empty, cudaMemcpyHostToDevice, part.stream()));
        CUDA(cudaMemsetAsync(stop_flag, 0, sizeof(uint32_t), part.stream()));
        volatile uint32_t* started = &shared.device()->colocated_started;
        if (kind == SPIN)
            spin<<<blocks, READER_THREADS, 0, part.stream()>>>(stop_flag, result, started);
        else
            reader<<<blocks, READER_THREADS, 0, part.stream()>>>(buffer, READER_BYTES / (16 * READER_TILE), opt.pause_cycles,
                PERIOD_NS * opt.active_percent / 100, PERIOD_NS, stop_flag, result, started, sink);
        CUDA(cudaGetLastError());
    }

public:
    Gemm gemm;

    ColocatedKernel(const Partition& p, const Shared& s, const ColocatedOptions& options) : part(p), shared(s), opt(options) {
        p.use();
        const auto name = split_name(opt.kernel, 1);
        Shape shape;
        if (opt.kernel == "none") kind = NONE;
        else if (opt.kernel == "stream" || opt.kernel == "reader" || opt.kernel == "spin") {
            kind = opt.kernel == "spin" ? SPIN : READER;
            CUDA(cudaMalloc(&result, sizeof(ReaderResult)));
            CUDA(cudaMalloc(&stop_flag, sizeof(uint32_t)));
            if (kind == SPIN) {
                int per_sm = 0;
                CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, spin, READER_THREADS, 0));
                blocks = per_sm * p.sms;
            } else {
                blocks = opt.kernel == "stream" ? 64 : 512;
                CUDA(cudaMalloc((void**)&buffer, READER_BYTES));
                CUDA(cudaMalloc((void**)&sink, sizeof(uint4)));
                CUDA(cudaMemsetAsync(buffer, 0x11, READER_BYTES, p.stream()));
            }
        } else if (name.first == "gemv" || shape_of(name.first, name.second, shape)) {
            kind = GEMM;
            GemmOptions o;
            o.candidate = opt.candidate;
            if (name.first == "gemv") {   // same matrix as decode at batch size 1
                shape_of("decode", 1, shape);
                o.gemv_loads = opt.gemv_loads;
                o.gemv_blocks = opt.gemv_blocks;
            }
            gemm.create(p, shape, o);
            CUDA(cudaMalloc(&times, 2 * MAX_LAUNCHES * sizeof(u64)));
            if (opt.active_percent < 100) {
                const double launch_ns = gemm.time_ms(10) * 1e6;
                launches_per_period = std::max(1L, std::lround(PERIOD_NS * opt.active_percent / 100.0 / launch_ns));
                idle_ns = (u64)(launches_per_period * launch_ns * (100 - opt.active_percent) / opt.active_percent);
            }
        } else die("unknown colocated kernel " + opt.kernel);
        if (opt.pause_cycles && kind != READER) die("--pause applies only to the reader");
        if (opt.active_percent != 100 && kind != READER && kind != GEMM) die("--active needs a kernel that can pause");
        if (opt.candidate >= 0 && kind != GEMM) die("--candidate needs a cuBLAS kernel");
        p.wait();
    }

    bool exists() const { return kind != NONE; }
    bool is_gemm() const { return kind == GEMM; }

    // Returns once the kernel is running.
    void start() {
        if (kind == NONE) return;
        shared.host->colocated_started = 0;
        part.use();
        if (kind == GEMM) {
            stop_feeding = false;
            feeder = std::thread([this] { feed(); });
        } else start_reader();
        const auto begin = std::chrono::steady_clock::now();
        while (!shared.host->colocated_started)
            if (std::chrono::steady_clock::now() - begin > std::chrono::seconds(10)) die("the colocated kernel did not start");
    }

    Activity stop() {
        Activity a;
        if (kind == NONE) return a;
        part.use();
        if (kind == GEMM) {
            stop_feeding = true;
            feeder.join();
            std::vector<u64> t(2 * launch_count);
            CUDA(cudaMemcpy(t.data(), times, t.size() * sizeof(u64), cudaMemcpyDeviceToHost));
            for (long i = 0; i < launch_count; ++i) a.launches.push_back({t[2 * i], t[2 * i + 1]});
            a.start_ns = a.launches.front().first;
            a.stop_ns = a.launches.back().second;
            a.bytes = (u64)launch_count * gemm.bytes;
        } else {
            CUDA(cudaMemsetAsync(stop_flag, 1, sizeof(uint32_t), part.control()));
            part.wait();
            ReaderResult r;
            CUDA(cudaMemcpy(&r, result, sizeof r, cudaMemcpyDeviceToHost));
            a.start_ns = r.start_ns; a.stop_ns = r.stop_ns; a.bytes = r.bytes;
        }
        return a;
    }

    // Marks the weights or the buffer to be evicted from the L2 first.
    void evict_first() {
        part.use();
        int max_window = 0;
        CUDA(cudaDeviceGetAttribute(&max_window, cudaDevAttrMaxAccessPolicyWindowSize, 0));
        cudaStreamAttrValue v{};
        const size_t bytes = kind == GEMM ? (size_t)gemm.shape.N * gemm.shape.K * 2 : READER_BYTES;
        v.accessPolicyWindow.base_ptr = kind == GEMM ? (void*)gemm.weights[0] : (void*)buffer;
        v.accessPolicyWindow.num_bytes = std::min(bytes, (size_t)max_window);
        v.accessPolicyWindow.hitRatio = 1.f;
        v.accessPolicyWindow.hitProp = cudaAccessPropertyStreaming;
        v.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
        CUDA(cudaStreamSetAttribute(part.stream(), cudaStreamAttributeAccessPolicyWindow, &v));
    }
};
