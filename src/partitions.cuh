// Two CUDA green contexts that split the SMs of one GPU.
#pragma once
#include "common.cuh"
#include "kernels.cuh"
#include <set>

struct Partition {
    CUgreenCtx green = nullptr;
    CUcontext ctx = nullptr;
    CUstream main_stream = nullptr;      // kernels under test
    CUstream clock_stream = nullptr;     // SM clock readings during a block
    CUstream control_stream = nullptr;   // stop flags; separate, because a clock reading waits while all warp slots are taken
    unsigned sms = 0;

    cudaStream_t stream() const { return (cudaStream_t)main_stream; }
    cudaStream_t clock() const { return (cudaStream_t)clock_stream; }
    cudaStream_t control() const { return (cudaStream_t)control_stream; }
    void use() const { DRV(cuCtxSetCurrent(ctx)); }
    void wait() const { DRV(cuStreamSynchronize(main_stream)); }
};

struct Partitions {
    unsigned total_sms = 0;
    Partition measured;    // the SMs asked for with --sms
    Partition colocated;   // the remaining SMs
    Partition whole;       // all SMs; only for the confinement check and the list of GEMM kernels
};

inline Partition make_partition(CUdevice device, CUdevResource sms) {
    Partition p;
    CUdevResourceDesc desc;
    DRV(cuDevResourceGenerateDesc(&desc, &sms, 1));
    DRV(cuGreenCtxCreate(&p.green, desc, device, CU_GREEN_CTX_DEFAULT_STREAM));
    DRV(cuCtxFromGreenCtx(&p.ctx, p.green));
    DRV(cuGreenCtxStreamCreate(&p.main_stream, p.green, CU_STREAM_NON_BLOCKING, 0));
    DRV(cuGreenCtxStreamCreate(&p.clock_stream, p.green, CU_STREAM_NON_BLOCKING, 0));
    DRV(cuGreenCtxStreamCreate(&p.control_stream, p.green, CU_STREAM_NON_BLOCKING, 0));
    p.sms = sms.sm.smCount;
    return p;
}

// The SMs that kernels of this partition really run on.
inline std::set<unsigned> sms_in_use(const Partition& p, unsigned total_sms) {
    p.use();
    const int blocks = 4 * (int)total_sms;   // enough to cover every SM if the kernel were not confined
    unsigned* ids;
    CUDA(cudaMalloc(&ids, blocks * sizeof(unsigned)));
    record_sm<<<blocks, 128, 0, p.stream()>>>(ids, 1000000ull);
    CUDA(cudaGetLastError());
    p.wait();
    std::vector<unsigned> h(blocks);
    CUDA(cudaMemcpy(h.data(), ids, blocks * sizeof(unsigned), cudaMemcpyDeviceToHost));
    CUDA(cudaFree(ids));
    return std::set<unsigned>(h.begin(), h.end());
}

inline Partitions split_gpu(CUdevice device, unsigned measured_sms, bool with_whole) {
    Partitions p;
    CUdevResource all, group, rest;
    unsigned groups = 1;
    DRV(cuDeviceGetDevResource(device, &all, CU_DEV_RESOURCE_TYPE_SM));
    DRV(cuDevSmResourceSplitByCount(&group, &groups, &all, &rest, 0, measured_sms));
    p.total_sms = all.sm.smCount;
    p.measured = make_partition(device, group);
    p.colocated = make_partition(device, rest);
    if (with_whole) p.whole = make_partition(device, all);

    if (p.measured.sms != measured_sms)
        die("asked for " + std::to_string(measured_sms) + " SMs, got " + std::to_string(p.measured.sms));
    const std::set<unsigned> colocated = sms_in_use(p.colocated, p.total_sms);
    for (unsigned id : sms_in_use(p.measured, p.total_sms))
        if (colocated.count(id)) die("both partitions ran on SM " + std::to_string(id));
    return p;
}

// Memory that the host and both partitions can see.
struct SharedFlags {
    volatile uint32_t colocated_started;
    volatile uint32_t block_done;
    volatile u64 block_start_ns, block_stop_ns;   // GPU timer around a block of measured launches
};

struct Shared {
    SharedFlags* host = nullptr;

    void allocate(const Partition& p) {
        p.use();
        CUDA(cudaHostAlloc((void**)&host, sizeof(SharedFlags), cudaHostAllocPortable | cudaHostAllocMapped));
        *host = SharedFlags{};
    }
    // Device address in the context that is current now.
    SharedFlags* device() const {
        void* d = nullptr;
        CUDA(cudaHostGetDevicePointer(&d, (void*)host, 0));
        return (SharedFlags*)d;
    }
};
