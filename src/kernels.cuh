// GPU kernels other than the cuBLAS calls.
#pragma once
#include "common.cuh"
#include <cuda_bf16.h>

// ---- small helpers --------------------------------------------------------------------------

__device__ __forceinline__ u64 gpu_time_ns() {
    u64 t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) :: "memory");
    return t;
}

// Loads that skip L1, so that every read reaches the L2.
__device__ __forceinline__ uint32_t load_l2(const uint32_t* p) {
    uint32_t v;
    asm volatile("ld.global.cg.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}
__device__ __forceinline__ uint4 load_l2(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cg.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p) : "memory");
    return v;
}

// Reads the SM clock only after `value` has arrived: the clock read is predicated on it.
// value must not be 0xFFFFFFFF.
__device__ __forceinline__ uint64_t clock_after(uint32_t& value) {
    uint64_t t;
    asm volatile("{\n\t.reg .pred p;\n\tmov.u64 %0, 0;\n\tsetp.ne.u32 p, %1, 0xFFFFFFFF;\n\t"
                 "@p mov.u64 %0, %%clock64;\n\t}" : "=l"(t), "+r"(value) : : "memory");
    return t;
}

// ---- timing and clock -----------------------------------------------------------------------

// Writes the GPU time to *out, then sets *flag. Either may be null.
__global__ void timestamp(volatile u64* out, volatile uint32_t* flag) {
    if (out) *out = gpu_time_ns();
    __threadfence_system();
    if (flag) *flag = 1u;
    __threadfence_system();
}

struct ClockReading { u64 ns0, cycles0, ns1, cycles1; };

// One thread spins until *flag is set (or, without a flag, for limit_ns) and records the SM clock.
__global__ void read_clock(const volatile uint32_t* flag, u64 limit_ns, ClockReading* out) {
    const u64 ns0 = gpu_time_ns(), cycles0 = clock64();
    u64 ns1 = ns0, cycles1 = cycles0, polled = ns0;
    while (ns1 - ns0 < limit_ns) {
        ns1 = gpu_time_ns();
        cycles1 = clock64();
        if (flag && ns1 - polled >= 20000) { polled = ns1; if (*flag) break; }
    }
    if (out) *out = ClockReading{ns0, cycles0, ns1, cycles1};
}

// Every block spins for a while and records the SM it runs on.
__global__ void record_sm(unsigned* sm_of_block, u64 cycles) {
    const long long start = clock64();
    while ((u64)(clock64() - start) < cycles) { }
    if (threadIdx.x == 0) {
        unsigned id;
        asm("mov.u32 %0, %%smid;" : "=r"(id));
        sm_of_block[blockIdx.x] = id;
    }
}

// Occupies the warp slots of a partition without using it. The thread that waits sleeps 1 ms at a time.
__global__ void hold_sms(const volatile uint32_t* stop, uint32_t* started) {
    __shared__ volatile uint32_t stopped;
    if (threadIdx.x == 0) { stopped = 0u; atomicAdd(started, 1u); }
    __syncthreads();
    for (;;) {
        if (threadIdx.x == 0) { __nanosleep(1000000u); stopped = *stop; }
        __syncthreads();
        if (stopped) break;
        __syncthreads();
    }
}

// ---- copy kernel ----------------------------------------------------------------------------

__global__ void __launch_bounds__(256)
copy(const uint4* __restrict__ from, uint4* __restrict__ to, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        to[i] = from[i];
}

// ---- kernels that run until they are stopped: reader and spin -------------------------------

constexpr int READER_THREADS = 256;
constexpr int READER_LOADS = 4;                                  // 16-byte loads per thread before it uses them
constexpr size_t READER_TILE = 32 * READER_LOADS;                // 16-byte elements a warp reads at a time (2 KiB)
constexpr u64 STOP_POLL_NS = 20000;

struct ReaderResult { u64 bytes, start_ns, stop_ns; };

__device__ __forceinline__ void announce_start(ReaderResult* result, volatile uint32_t* started) {
    __syncthreads();
    if (threadIdx.x == 0) {
        atomicMin(&result->start_ns, gpu_time_ns());
        if (blockIdx.x == 0) { *started = 1u; __threadfence_system(); }
    }
}

// Reads a buffer over and over. Each warp reads one 2 KiB tile, then moves on by the number of warps.
//   paced:  pause_cycles > 0, every thread waits this long after each tile
//   bursty: active_ns < period_ns, reads only during the first active_ns of each period
__global__ void __launch_bounds__(READER_THREADS)
reader(const uint4* __restrict__ buffer, size_t tiles, uint32_t pause_cycles, u64 active_ns, u64 period_ns,
       const volatile uint32_t* stop, ReaderResult* result, volatile uint32_t* started, uint4* sink) {
    __shared__ volatile uint32_t stopped;
    if (threadIdx.x == 0) stopped = 0u;
    announce_start(result, started);

    const unsigned lane = threadIdx.x & 31u;
    const size_t warps = (size_t)gridDim.x * (blockDim.x / 32u);
    size_t tile = ((size_t)blockIdx.x * (blockDim.x / 32u) + threadIdx.x / 32u) % tiles;
    const size_t step = warps % tiles;
    u64 polled = 0, tiles_read = 0;
    uint4 sum = make_uint4(0u, 0u, 0u, 0u);

    auto poll = [&]() {
        const u64 now = gpu_time_ns();
        if (now - polled >= STOP_POLL_NS) { polled = now; if (*stop) stopped = 1u; }
    };
    for (;;) {
        if (threadIdx.x == 0) poll();
        if (stopped) break;
        if (active_ns < period_ns) {
            while (gpu_time_ns() % period_ns >= active_ns && !stopped) {
                __nanosleep(500);
                if (threadIdx.x == 0) poll();
            }
            if (stopped) break;
        }
        const uint4* p = buffer + tile * READER_TILE + lane;
#pragma unroll
        for (int i = 0; i < READER_LOADS; ++i) {
            const uint4 v = load_l2(p + i * 32);
            sum.x ^= v.x; sum.y ^= v.y; sum.z ^= v.z; sum.w ^= v.w;
        }
        ++tiles_read;
        tile += step;
        if (tile >= tiles) tile -= tiles;
        if (pause_cycles) {
            const long long start = clock64();
            while ((u64)(clock64() - start) < pause_cycles) { }
        }
    }
    atomicAdd(&result->bytes, tiles_read * READER_LOADS * 16);   // every thread counts its own reads
    atomicMax(&result->stop_ns, gpu_time_ns());
    if ((sum.x ^ sum.y ^ sum.z ^ sum.w) == 0xDEADBEEFu) *sink = sum;   // keeps the loads
}

// Keeps every warp slot busy and does not read memory, apart from one stop check per block every 20 us.
__global__ void __launch_bounds__(READER_THREADS)
spin(const volatile uint32_t* stop, ReaderResult* result, volatile uint32_t* started) {
    __shared__ volatile uint32_t stopped;
    if (threadIdx.x == 0) stopped = 0u;
    announce_start(result, started);
    u64 polled = 0;
    while (!stopped) {
        if (threadIdx.x == 0) {
            const u64 now = gpu_time_ns();
            if (now - polled >= STOP_POLL_NS) { polled = now; if (*stop) stopped = 1u; }
        }
    }
    if ((threadIdx.x & 31u) == 0) atomicMax(&result->stop_ns, gpu_time_ns());
}

// ---- synthetic GEMV -------------------------------------------------------------------------

// y = W x for a bf16 matrix with `rows` rows of `cols` elements. One warp computes one row.
// Each thread issues LOADS 16-byte loads before it uses them, so at most
// blocks x threads x LOADS x 16 bytes are requested at the same time.
template <int LOADS>
__global__ void __launch_bounds__(256)
synthetic_gemv(const __nv_bfloat16* __restrict__ W, const __nv_bfloat16* __restrict__ x, float* __restrict__ y, int rows, int cols) {
    extern __shared__ float xs[];
    for (int k = threadIdx.x; k < cols; k += blockDim.x) xs[k] = __bfloat162float(x[k]);
    __syncthreads();

    const int lane = threadIdx.x & 31;
    const long warp = ((long)blockIdx.x * blockDim.x + threadIdx.x) >> 5;
    const long warps = ((long)gridDim.x * blockDim.x) >> 5;
    const int steps = cols / (LOADS * 32 * 8);   // one load holds 8 elements
#pragma unroll 1
    for (long row = warp; row < rows; row += warps) {
        const uint4* w = (const uint4*)(W + (size_t)row * cols);
        float sum = 0.f;
#pragma unroll 1
        for (int s = 0; s < steps; ++s) {
            uint4 v[LOADS];
#pragma unroll
            for (int i = 0; i < LOADS; ++i) v[i] = load_l2(w + (s * LOADS + i) * 32 + lane);
#pragma unroll
            for (int i = 0; i < LOADS; ++i) {
                const float* xk = xs + ((s * LOADS + i) * 32 + lane) * 8;
                const uint32_t words[4] = {v[i].x, v[i].y, v[i].z, v[i].w};
#pragma unroll
                for (int j = 0; j < 4; ++j) {   // two bf16 values per word; a bf16 is the upper half of a float
                    sum = fmaf(__uint_as_float(words[j] << 16), xk[2 * j], sum);
                    sum = fmaf(__uint_as_float(words[j] & 0xFFFF0000u), xk[2 * j + 1], sum);
                }
            }
        }
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_down_sync(0xffffffffu, sum, o);
        if (lane == 0) y[row] = sum;
    }
}

// ---- latency probe --------------------------------------------------------------------------

// Loads the whole buffer once, so that it is in the L2 before the probe starts.
__global__ void warm_l2(const uint32_t* __restrict__ buffer, size_t n, uint32_t* sink) {
    uint32_t sum = 0;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n / 8; i += (size_t)gridDim.x * blockDim.x) {
        uint32_t v;
        asm volatile("ld.global.ca.u32 %0, [%1];" : "=r"(v) : "l"(buffer + i * 8) : "memory");
        sum ^= v;
    }
    if (sum == 0xDEADBEEFu) *sink = sum;
}

// One thread follows a chain of indices. The next read starts only when the previous one has arrived.
__global__ void latency_probe(const uint32_t* __restrict__ chain, uint32_t reads, uint32_t* __restrict__ cycles,
                              u64* __restrict__ duration_ns, uint32_t* sink) {
    uint32_t i = 0;
    const u64 start = gpu_time_ns();
    for (uint32_t r = 0; r < reads; ++r) {
        const uint64_t t0 = clock_after(i);
        i = load_l2(chain + i);
        const uint64_t t1 = clock_after(i);
        cycles[r] = (uint32_t)(t1 - t0);
    }
    *duration_ns = gpu_time_ns() - start;
    *sink = i;
}

// ---- matrix contents ------------------------------------------------------------------------

// Element i of a matrix: a multiple of 1/128 between -1 and 1, exact in bf16 and known to the host.
__host__ __device__ inline float matrix_value(size_t i, uint32_t seed) {
    uint32_t x = (uint32_t)i * 2654435761u ^ seed;
    x ^= x >> 15;
    return (float)((int)((x >> 7) & 0xffu) - 128) / 128.0f;
}
__global__ void fill_matrix(__nv_bfloat16* p, size_t n, uint32_t seed) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x)
        p[i] = __float2bfloat16(matrix_value(i, seed));
}
