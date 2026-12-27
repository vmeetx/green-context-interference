// The measured kernel: launched a fixed number of times per block, every launch timed.
#pragma once
#include "gemm.cuh"

struct Block {
    std::vector<double> launch_ms;
    u64 start_ns = 0, stop_ns = 0;   // GPU timer
    double clock_after_ghz = NAN;    // SM clock of this partition right after the block
};

// "decode:8" -> {"decode", 8}. Without a number the second value is `fallback`.
inline std::pair<std::string, int> split_name(const std::string& s, int fallback) {
    const size_t colon = s.find(':');
    if (colon == std::string::npos) return {s, fallback};
    const int n = atoi(s.c_str() + colon + 1);
    if (n < 1) die("bad number in '" + s + "'");
    return {s.substr(0, colon), n};
}

class MeasuredKernel {
    const Partition& part;
    const Shared& shared;
    bool is_copy = false;
    uint4 *from = nullptr, *to = nullptr;
    size_t elements = 0;
    unsigned copy_blocks = 0;
    ClockReading* clock = nullptr;
    std::vector<cudaEvent_t> events;

    double read_clock_ghz() {
        read_clock<<<1, 1, 0, part.stream()>>>(nullptr, 1000000ull, clock);
        CUDA(cudaGetLastError());
        part.wait();
        ClockReading c;
        CUDA(cudaMemcpy(&c, clock, sizeof c, cudaMemcpyDeviceToHost));
        return (double)(c.cycles1 - c.cycles0) / (double)(c.ns1 - c.ns0);
    }

public:
    Gemm gemm;
    size_t copy_bytes = 0;   // bytes read plus bytes written per launch of the copy kernel

    // kernel: prefill, prefill2, decode, decode2 or copy[:MB per array]
    MeasuredKernel(const Partition& p, const Shared& s, const std::string& kernel, int weight_copies) : part(p), shared(s) {
        p.use();
        CUDA(cudaMalloc(&clock, sizeof(ClockReading)));
        const std::string name = split_name(kernel, 0).first;
        Shape shape;
        if (name == "copy") {
            is_copy = true;
            const size_t bytes = (size_t)split_name(kernel, 64).second * 1000000;
            elements = bytes / 16;
            copy_bytes = 2 * bytes;
            CUDA(cudaMalloc((void**)&from, 2 * bytes));   // both arrays in one allocation
            to = from + elements;
            CUDA(cudaMemsetAsync(from, 0x5a, bytes, p.stream()));
            CUDA(cudaMemsetAsync(to, 0, bytes, p.stream()));
            int per_sm = 0;
            CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&per_sm, copy, 256, 0));
            copy_blocks = per_sm * p.sms;
        } else if (shape_of(name, split_name(kernel, 1).second, shape)) {
            GemmOptions o;
            o.weight_copies = weight_copies;
            gemm.create(p, shape, o);
        } else die("unknown measured kernel " + kernel);
        p.wait();
    }

    bool copies() const { return is_copy; }

    void launch() {
        if (!is_copy) { gemm.launch(); return; }
        copy<<<copy_blocks, 256, 0, part.stream()>>>(from, to, elements);
        CUDA(cudaGetLastError());
    }

    // Runs the kernel until three clock readings in a row agree within 0.5%, for at most 6 s.
    void warm_up() {
        part.use();
        std::vector<double> ghz;
        u64 ns = 0;
        while (ns < 6000000000ull) {
            cudaEvent_t a, b;
            CUDA(cudaEventCreate(&a)); CUDA(cudaEventCreate(&b));
            CUDA(cudaEventRecord(a, part.stream()));
            float ms = 0;
            while (ms < 200) {
                for (int i = 0; i < 20; ++i) launch();
                CUDA(cudaEventRecord(b, part.stream()));
                part.wait();
                CUDA(cudaEventElapsedTime(&ms, a, b));
            }
            CUDA(cudaEventDestroy(a)); CUDA(cudaEventDestroy(b));
            ns += (u64)(ms * 1e6);
            ghz.push_back(read_clock_ghz());
            const size_t n = ghz.size();
            if (n >= 3) {
                const auto r = std::minmax({ghz[n - 1], ghz[n - 2], ghz[n - 3]});
                if (r.second <= 1.005 * r.first) break;
            }
        }
    }

    Block run_block(int launches) {
        part.use();
        while ((int)events.size() < launches + 1) { events.emplace_back(); CUDA(cudaEventCreate(&events.back())); }
        SharedFlags* flags = shared.device();

        timestamp<<<1, 1, 0, part.stream()>>>(&flags->block_start_ns, nullptr);
        CUDA(cudaEventRecord(events[0], part.stream()));
        for (int i = 0; i < launches; ++i) {
            launch();
            CUDA(cudaEventRecord(events[i + 1], part.stream()));
        }
        timestamp<<<1, 1, 0, part.stream()>>>(&flags->block_stop_ns, &flags->block_done);
        CUDA(cudaGetLastError());

        Block b;
        b.clock_after_ghz = read_clock_ghz();   // also waits for the block
        for (int i = 0; i < launches; ++i) {
            float ms = 0;
            CUDA(cudaEventElapsedTime(&ms, events[i], events[i + 1]));
            b.launch_ms.push_back(ms);
        }
        b.start_ns = shared.host->block_start_ns;
        b.stop_ns = shared.host->block_stop_ns;
        return b;
    }
};
