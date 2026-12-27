// Measures how two kernels in separate green contexts of one GPU affect each other.
#include "colocated.cuh"
#include <sys/stat.h>

static const char* HELP = R"(usage: interference COMMAND --out DIR [options]

commands
  pair         time a kernel alone and next to a colocated kernel, in alternating blocks
  latency      time single memory reads next to a colocated kernel
  confinement  check that a kernel does not use idle SMs outside its partition
  candidates   list the cuBLASLt kernels for a shape, for the whole GPU and for each partition

kernels
  prefill, prefill2, prefill-down, decode[:batch], decode2[:batch]   cuBLAS, Llama-3-8B shapes
  copy[:MB]                                                          measured kernel only
  gemv, stream, reader, spin, none                                   colocated kernel only

options (defaults in brackets)
  --sms N            SMs of the measured kernel, a multiple of 8; the other kernel gets the rest [40]
  --measured K       [prefill]
  --colocated K      [none]
  --blocks N         half of them alone, half colocated; for latency, the number of walks of each kind [16]
  --launches N       launches of the measured kernel per block [20]
  --weight-copies N  copies of the weights that the measured kernel cycles through [4]
  --active PCT       share of the time in which the colocated kernel runs; the reader alternates every 200 us [100]
  --pause CYCLES     reader: wait after every 2 KiB that a warp reads [0]
  --gemv-loads N     gemv: 16-byte loads in flight per thread, 4 or 8 [4]
  --gemv-blocks N    gemv: thread blocks per SM [2]
  --candidate N      run cuBLASLt candidate N as the colocated kernel [cuBLAS chooses]
  --keep B           keep a buffer in L2: activations, or unrelated as the control [none]
  --evict-first yes  evict the data of the colocated kernel from L2 first [no]
  --partition P      confinement: partition, or whole for a kernel that is not confined [partition]
)";

struct Run {
    Options opt;
    std::string dir;
    CUdevice device;
    Partitions gpu;
    Shared shared;
    RunInfo info;
};

static ColocatedOptions colocated_options(const Options& o) {
    ColocatedOptions c;
    c.kernel = o.text("colocated", "none");
    c.active_percent = o.number("active", 100);
    c.pause_cycles = o.number("pause", 0);
    c.candidate = o.number("candidate", -1);
    c.gemv_loads = o.number("gemv-loads", 4);
    c.gemv_blocks = o.number("gemv-blocks", 2);
    if (c.active_percent < 1 || c.active_percent > 100) die("--active must be between 1 and 100");
    if (c.pause_cycles < 0) die("--pause cannot be negative");
    return c;
}

// Reserves part of the L2 for `keep` and marks a buffer to stay there.
static void keep_in_l2(const Partition& p, const Gemm& gemm, const std::string& keep) {
    p.use();
    const size_t bytes = (size_t)gemm.shape.M * gemm.shape.K * 2;
    void* buffer = gemm.x;
    if (keep == "unrelated") CUDA(cudaMalloc(&buffer, bytes));   // same size, never used
    else if (keep != "activations") die("--keep takes activations or unrelated");
    int limit = 0;
    CUDA(cudaDeviceGetAttribute(&limit, cudaDevAttrMaxPersistingL2CacheSize, 0));
    if (bytes > (size_t)limit) die("the L2 of this GPU is too small for --keep");
    size_t granted = 0;
    CUDA(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, bytes));
    CUDA(cudaDeviceGetLimit(&granted, cudaLimitPersistingL2CacheSize));
    if (granted < bytes) die("the driver did not reserve enough L2");
    cudaStreamAttrValue v{};
    v.accessPolicyWindow.base_ptr = buffer;
    v.accessPolicyWindow.num_bytes = bytes;
    v.accessPolicyWindow.hitRatio = 1.f;
    v.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    v.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    CUDA(cudaStreamSetAttribute(p.stream(), cudaStreamAttributeAccessPolicyWindow, &v));
}

// The colocated kernel without the measured kernel, for 50 ms.
static void measure_colocated_alone(Run& run, ColocatedKernel& other) {
    if (!other.exists()) return;
    other.start();
    std::this_thread::sleep_for(std::chrono::milliseconds(50));
    const Activity a = other.stop();
    run.info.number("colocated_alone_gbps", a.gbps());
    if (other.is_gemm()) run.info.number("colocated_alone_launches_per_s", a.launches.size() / (double)(a.stop_ns - a.start_ns) * 1e9);
}

static void pair_experiment(Run& run) {
    const int blocks = run.opt.number("blocks", 16), launches = run.opt.number("launches", 20);
    if (blocks < 2 || blocks % 2 || launches < 1) die("--blocks must be even, --launches at least 1");
    MeasuredKernel measured(run.gpu.measured, run.shared, run.opt.text("measured", "prefill"), run.opt.number("weight-copies", 4));
    ColocatedKernel other(run.gpu.colocated, run.shared, colocated_options(run.opt));
    const std::string keep = run.opt.text("keep", "none");
    if (keep != "none") {
        if (measured.copies()) die("--keep needs a cuBLAS kernel");
        keep_in_l2(run.gpu.measured, measured.gemm, keep);
    }
    const std::string evict = run.opt.text("evict-first", "no");
    if (evict != "yes" && evict != "no") die("--evict-first takes yes or no");
    if (evict == "yes") {
        if (!other.exists()) die("--evict-first needs a colocated kernel");
        other.evict_first();
    }

    if (measured.copies()) run.info.number("measured_bytes_per_launch", (double)measured.copy_bytes);
    if (other.is_gemm()) run.info.number("colocated_bytes_per_launch", (double)other.gemm.bytes);
    measure_colocated_alone(run, other);
    measured.warm_up();

    // A spinning thread in the colocated partition reads the SM clock during each block.
    ClockReading* clock;
    run.gpu.colocated.use();
    CUDA(cudaMalloc(&clock, sizeof(ClockReading)));

    FILE* fl = open_output(run.dir + "/launches.csv");
    FILE* fb = open_output(run.dir + "/blocks.csv");
    fprintf(fl, "block,phase,launch,ms\n");
    fprintf(fb, "block,phase,launches,start_ns,stop_ns,clock_during_ghz,clock_after_ghz,colocated_start_ns,colocated_stop_ns,"
                "colocated_bytes,colocated_launches_in_block,colocated_busy\n");
    for (int i = 0; i < blocks; ++i) {
        const bool together = i % 2;
        run.shared.host->block_done = 0;
        if (together) other.start();
        run.gpu.colocated.use();
        read_clock<<<1, 1, 0, run.gpu.colocated.clock()>>>(&run.shared.device()->block_done, 2000000000ull, clock);
        CUDA(cudaGetLastError());

        const Block b = measured.run_block(launches);
        const Activity a = together ? other.stop() : Activity{};

        run.gpu.colocated.use();
        DRV(cuStreamSynchronize(run.gpu.colocated.clock_stream));
        ClockReading c;
        CUDA(cudaMemcpy(&c, clock, sizeof c, cudaMemcpyDeviceToHost));

        // No reading if the colocated kernel took every warp slot and the spinning thread started too late.
        const double during_ghz = c.ns0 < b.stop_ns ? (double)(c.cycles1 - c.cycles0) / (double)(c.ns1 - c.ns0) : NAN;

        const char* phase = together ? "colocated" : "alone";
        for (int l = 0; l < launches; ++l) fprintf(fl, "%d,%s,%d,%.6f\n", i, phase, l, b.launch_ms[l]);
        fprintf(fb, "%d,%s,%d,%llu,%llu,%.6f,%.6f,", i, phase, launches, b.start_ns, b.stop_ns, during_ghz, b.clock_after_ghz);
        if (together && other.exists()) {
            fprintf(fb, "%llu,%llu,%llu,", a.start_ns, a.stop_ns, a.bytes);
            if (other.is_gemm()) fprintf(fb, "%.4f,%.4f\n", a.launches_in(b.start_ns, b.stop_ns), a.busy(b.start_ns, b.stop_ns));
            else fprintf(fb, ",\n");
            if (a.start_ns > b.start_ns || a.stop_ns < b.stop_ns)
                printf("warning: block %d was not fully covered by the colocated kernel\n", i);
        } else fprintf(fb, ",,,,\n");
    }
    fclose(fl);
    fclose(fb);
}

static void latency_experiment(Run& run) {
    const int walks = run.opt.number("blocks", 16);
    const uint32_t reads = 20000;
    const size_t n = ((size_t)20 << 20) / 4;   // 20 MiB, which fits in the L2 of an H100

    const Partition& p = run.gpu.measured;
    p.use();
    // chain[i] is the index to read after i. All indices form one cycle in random order.
    std::vector<uint32_t> order(n), chain(n);
    for (size_t i = 0; i < n; ++i) order[i] = (uint32_t)i;
    std::shuffle(order.begin(), order.end(), std::mt19937(1));
    for (size_t i = 0; i < n; ++i) chain[order[i]] = order[(i + 1) % n];
    uint32_t *d_chain, *d_cycles, *d_sink;
    u64* d_duration;
    CUDA(cudaMalloc(&d_chain, n * 4)); CUDA(cudaMalloc(&d_cycles, reads * 4));
    CUDA(cudaMalloc(&d_sink, 4)); CUDA(cudaMalloc(&d_duration, sizeof(u64)));
    CUDA(cudaMemcpyAsync(d_chain, chain.data(), n * 4, cudaMemcpyHostToDevice, p.stream()));
    p.wait();

    ColocatedKernel other(run.gpu.colocated, run.shared, colocated_options(run.opt));
    measure_colocated_alone(run, other);

    FILE* fr = open_output(run.dir + "/reads.csv");
    FILE* fw = open_output(run.dir + "/walks.csv");
    fprintf(fr, "walk,phase,cycles\n");
    fprintf(fw, "walk,phase,duration_ns\n");
    for (int w = -1; w < 2 * walks; ++w) {   // walk -1 is a warm-up and is not written
        const bool together = w >= 0 && w % 2;
        p.use();
        warm_l2<<<4 * p.sms, 256, 0, p.stream()>>>(d_chain, n, d_sink);
        CUDA(cudaGetLastError());
        p.wait();
        if (together) other.start();
        p.use();
        latency_probe<<<1, 1, 0, p.stream()>>>(d_chain, reads, d_cycles, d_duration, d_sink);
        CUDA(cudaGetLastError());
        p.wait();
        if (together) other.stop();
        if (w < 0) continue;
        p.use();
        std::vector<uint32_t> cycles(reads);
        u64 duration;
        CUDA(cudaMemcpy(cycles.data(), d_cycles, reads * 4, cudaMemcpyDeviceToHost));
        CUDA(cudaMemcpy(&duration, d_duration, sizeof duration, cudaMemcpyDeviceToHost));
        const char* phase = together ? "colocated" : "alone";
        for (uint32_t c : cycles) fprintf(fr, "%d,%s,%u\n", w / 2, phase, c);
        fprintf(fw, "%d,%s,%llu\n", w / 2, phase, duration);
    }
    fclose(fr);
    fclose(fw);
}

// Times a kernel while the SMs of the other partition are idle and while they are held by a sleeping kernel.
// A confined kernel takes equally long in both cases.
static void confinement_experiment(Run& run) {
    const int blocks = run.opt.number("blocks", 16);
    if (blocks < 2 || blocks % 2) die("--blocks must be even");
    const std::string where = run.opt.text("partition", "partition");
    if (where != "partition" && where != "whole") die("--partition takes partition or whole");
    Shape shape;
    const auto name = split_name(run.opt.text("colocated", "prefill2"), 1);
    if (!shape_of(name.first, name.second, shape)) die("confinement needs a cuBLAS kernel as --colocated");
    Gemm gemm;
    gemm.create(where == "whole" ? run.gpu.whole : run.gpu.colocated, shape, GemmOptions{});

    const Partition& held = run.gpu.measured;
    held.use();
    int per_sm = 0;
    CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, hold_sms, 1024, 0));
    const uint32_t hold_blocks = per_sm * held.sms;
    uint32_t* flags;   // stop, started
    CUDA(cudaMalloc(&flags, 2 * sizeof(uint32_t)));

    std::vector<int> hold(blocks);
    for (int i = 0; i < blocks; ++i) hold[i] = i % 2;
    std::shuffle(hold.begin(), hold.end(), std::mt19937(std::random_device{}()));

    FILE* f = open_output(run.dir + "/blocks.csv");
    fprintf(f, "block,other_sms,ms\n");
    gemm.time_ms(20);
    for (int i = 0; i < blocks; ++i) {
        if (hold[i]) {
            held.use();
            CUDA(cudaMemsetAsync(flags, 0, 2 * sizeof(uint32_t), held.control()));
            DRV(cuStreamSynchronize(held.control_stream));
            hold_sms<<<hold_blocks, 1024, 0, held.stream()>>>(flags, flags + 1);
            CUDA(cudaGetLastError());
            uint32_t running = 0;
            const auto begin = std::chrono::steady_clock::now();
            while (running < hold_blocks) {
                CUDA(cudaMemcpyAsync(&running, flags + 1, sizeof running, cudaMemcpyDeviceToHost, held.control()));
                DRV(cuStreamSynchronize(held.control_stream));
                if (std::chrono::steady_clock::now() - begin > std::chrono::seconds(2)) die("could not occupy the other SMs");
            }
        }
        const double ms = gemm.time_ms(20);
        if (hold[i]) {
            held.use();
            CUDA(cudaMemsetAsync(flags, 1, sizeof(uint32_t), held.control()));
            held.wait();
        }
        fprintf(f, "%d,%s,%.6f\n", i, hold[i] ? "held" : "idle", ms);
    }
    fclose(f);
}

static void list_candidates(Run& run) {
    Shape shape;
    const auto name = split_name(run.opt.text("colocated", "prefill2"), 1);
    if (!shape_of(name.first, name.second, shape)) die("candidates needs a cuBLAS kernel as --colocated");
    FILE* f = open_output(run.dir + "/candidates.csv");
    fprintf(f, "sms,rank,algorithm,tile,split_k,waves\n");
    for (const Partition* p : {&run.gpu.whole, &run.gpu.colocated, &run.gpu.measured}) {
        p->use();
        LtGemm lt;
        lt.create(shape);
        const std::vector<Candidate> found = lt.candidates();
        for (size_t i = 0; i < found.size(); ++i)
            fprintf(f, "%u,%zu,%d,%u,%u,%.4f\n", p->sms, i, found[i].id, found[i].tile, found[i].split_k, found[i].waves);
    }
    fclose(f);
}

int main(int argc, char** argv) {
    const std::string command = argc > 1 ? argv[1] : "";
    if (command.empty() || command == "--help" || command == "-h") { printf("%s", HELP); return command.empty(); }
    static const char* names[] = {"out", "sms", "measured", "colocated", "blocks", "launches", "weight-copies", "active", "pause",
                                  "gemv-loads", "gemv-blocks", "candidate", "keep", "evict-first", "partition"};
    Run run;
    for (int i = 2; i < argc; i += 2) {
        const std::string a = argv[i];
        const bool known = a.compare(0, 2, "--") == 0 && std::find(std::begin(names), std::end(names), a.substr(2)) != std::end(names);
        if (!known || i + 1 >= argc) die("unknown option or missing value: " + a + " (see --help)");
        run.opt.values[a.substr(2)] = argv[i + 1];
    }
    if (command != "pair" && command != "latency" && command != "confinement" && command != "candidates")
        die("unknown command " + command + " (see --help)");
    run.dir = run.opt.text("out", "");
    if (run.dir.empty()) die("--out is required");
    if (mkdir(run.dir.c_str(), 0755) != 0) die("cannot create " + run.dir + " (it must not exist yet)");

    DRV(cuInit(0));
    DRV(cuDeviceGet(&run.device, 0));
    char gpu[256] = {0};
    DRV(cuDeviceGetName(gpu, sizeof gpu - 1, run.device));
    int driver = 0;
    DRV(cuDriverGetVersion(&driver));

    const int sms = run.opt.number("sms", 40);
    if (sms < 1) die("--sms must be positive");
    run.gpu = split_gpu(run.device, sms, command == "confinement" || command == "candidates");
    run.shared.allocate(run.gpu.measured);

    run.info.text("command", command);
    for (const auto& o : run.opt.values) if (o.first != "out") run.info.text(o.first, o.second);
    run.info.text("gpu", gpu);
    run.info.number("cuda_driver", driver);
    run.info.number("cublaslt", (double)cublasLtGetVersion());
    run.info.number("measured_sms", run.gpu.measured.sms);
    run.info.number("colocated_sms", run.gpu.colocated.sms);

    if (command == "pair") pair_experiment(run);
    else if (command == "latency") latency_experiment(run);
    else if (command == "confinement") confinement_experiment(run);
    else list_candidates(run);

    run.info.write(run.dir + "/run.json");   // written last: a run without it did not finish
    fflush(stdout);
    std::_Exit(0);   // skips the CUDA runtime's own clean-up, which does not know the green contexts
}
