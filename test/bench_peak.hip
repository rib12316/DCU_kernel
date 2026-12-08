// bench_peak.hip -- Phase 2 roofline microbenchmarks for gfx936 (BW1000).
//
//   1) v_mmac_f32_16x16x16bf16 issue rate: register-only loop, 16 independent
//      accumulator tiles per wave (4 a-fragments x 4 b-fragments), i.e. the same
//      dependency structure as the Group-GEMM mainloop. Reported TFLOPS is
//      time-based, so it does not rely on the nominal clock.
//   2) HBM read bandwidth: streaming 128-bit loads over a buffer >> L2.
//   3) L2  read bandwidth: same access pattern over a buffer that fits in L2.
//   4) HBM write bandwidth.
//
// No vendor library is involved anywhere. Build: cmake target `bench_peak`.
#include <cstdio>
#include <vector>
#include <cstdlib>
#include <cstdint>
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "common/mma_gfx936.hpp"

using namespace gfx936;

// ---------------------------------------------------------------------------
// 1) MFMA issue rate
// ---------------------------------------------------------------------------
template <int WGS_PER_CU>
__global__ void __launch_bounds__(256, WGS_PER_CU) mma_peak(int iters, float* __restrict__ out,
                                                             unsigned long long* __restrict__ cyc) {
    const unsigned long long c0 = clock64();          // shader-core cycle counter (s_memtime)
    f32x4 acc[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) acc[i] = (f32x4){0.f, 0.f, 0.f, 0.f};
    const uint32_t lane = lane_id();
    s16x4 a[4], b[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        // bf16 pattern 0x3f80 (1.0) in every slot, perturbed per lane/fragment
        uint32_t bits = 0x3f803f80u + lane * 0x00010001u + i * 0x01000100u;
        a[i] = *reinterpret_cast<const s16x4*>(&bits);
        b[i] = a[i];
    }
    for (int it = 0; it < iters; ++it) {
        #pragma unroll
        for (int p = 0; p < 4; ++p)
            #pragma unroll
            for (int q = 0; q < 4; ++q) acc[p * 4 + q] = mma_bf16_16x16x16(a[p], b[q], acc[p * 4 + q]);
    }
    float s = 0.f;
    #pragma unroll
    for (int i = 0; i < 16; ++i) s += acc[i].x + acc[i].y + acc[i].z + acc[i].w;
    if (s == 12345.678f) out[blockIdx.x * 256 + threadIdx.x] = s;   // never true; keeps the loop alive
    if (threadIdx.x == 0) cyc[blockIdx.x] = clock64() - c0;
}

// ---------------------------------------------------------------------------
// 2/3) read bandwidth. Each WG streams its own `ws_vec` vectors (16 B each) over
// and over; every thread issues UNROLL independent wave-coalesced loads per step.
// ws_bytes < 32 KiB -> L1-resident, < 8 MiB aggregate -> L2-resident, else HBM.
// ---------------------------------------------------------------------------
template <int UNROLL>
__global__ void __launch_bounds__(256) read_ws(const uint4* __restrict__ p, size_t ws_vec, int reps,
                                               uint32_t* __restrict__ out) {
    uint32_t acc = 0;
    const uint4* base = p + (size_t)blockIdx.x * ws_vec + threadIdx.x;
    for (int r = 0; r < reps; ++r) {
        for (size_t i0 = 0; i0 < ws_vec; i0 += 256 * UNROLL) {
            // `zero` is 0 at run time but opaque to the compiler: it keeps the loads inside
            // the repeat loop without a memory clobber (which would serialize them).
            uint32_t zero;
            asm volatile("v_mov_b32 %0, 0" : "=v"(zero));
            uint4 v[UNROLL];
            #pragma unroll
            for (int j = 0; j < UNROLL; ++j) v[j] = __ldg(base + i0 + j * 256 + zero);
            #pragma unroll
            for (int j = 0; j < UNROLL; ++j) acc ^= v[j].x ^ v[j].y ^ v[j].z ^ v[j].w;
        }
    }
    if (acc == 0xdeadbeefu) out[blockIdx.x * 256 + threadIdx.x] = acc;
}

template <int UNROLL>
__global__ void __launch_bounds__(256) write_bw(uint4* __restrict__ p, size_t n_vec, int repeats,
                                                const uint32_t* __restrict__ src) {
    const uint4 v = make_uint4(src[0], 1u, 2u, 3u);
    const size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t)gridDim.x * blockDim.x;
    for (int r = 0; r < repeats; ++r) {
        for (size_t base = tid; base < n_vec; base += stride * UNROLL) {
            #pragma unroll
            for (int j = 0; j < UNROLL; ++j) {
                size_t idx = base + (size_t)j * stride;
                if (idx < n_vec) p[idx] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
static float time_ms(hipEvent_t a, hipEvent_t b) {
    float ms = 0.f;
    GFX936_CUDA_CHECK(hipEventElapsedTime(&ms, a, b));
    return ms;
}

template <typename F>
static float bench(F&& launch, int warmup = 3, int iters = 10) {
    hipEvent_t t0, t1;
    GFX936_CUDA_CHECK(hipEventCreate(&t0));
    GFX936_CUDA_CHECK(hipEventCreate(&t1));
    for (int i = 0; i < warmup; ++i) launch();
    GFX936_CUDA_CHECK(hipDeviceSynchronize());
    float best = 1e30f;
    for (int i = 0; i < iters; ++i) {
        GFX936_CUDA_CHECK(hipEventRecord(t0));
        launch();
        GFX936_CUDA_CHECK(hipEventRecord(t1));
        GFX936_CUDA_CHECK(hipEventSynchronize(t1));
        best = best < time_ms(t0, t1) ? best : time_ms(t0, t1);
    }
    GFX936_CUDA_CHECK(hipEventDestroy(t0));
    GFX936_CUDA_CHECK(hipEventDestroy(t1));
    return best;
}

int main() {
    hipDeviceProp_t prop;
    GFX936_CUDA_CHECK(hipGetDeviceProperties(&prop, 0));
    const int CUs = prop.multiProcessorCount;
    printf("device=%s arch=%s CUs=%d wavefront=%d nominal_clock=%.3f GHz\n", prop.name, prop.gcnArchName,
           CUs, prop.warpSize, prop.clockRate * 1e-6);
    float* scratch;
    GFX936_CUDA_CHECK(hipMalloc(&scratch, 4 * 1024 * 1024));
    GFX936_CUDA_CHECK(hipMemset(scratch, 0, 4 * 1024 * 1024));

    // ---- 1) MFMA issue rate ------------------------------------------------
    const int iters = 20000;
    unsigned long long* d_cyc;
    GFX936_CUDA_CHECK(hipMalloc(&d_cyc, 4096 * sizeof(unsigned long long)));
    for (int wgs = 1; wgs <= 3; ++wgs) {
        const int grid = CUs * wgs;
        float ms = bench([&] {
            if (wgs == 1)      mma_peak<1><<<grid, 256>>>(iters, scratch, d_cyc);
            else if (wgs == 2) mma_peak<2><<<grid, 256>>>(iters, scratch, d_cyc);
            else               mma_peak<3><<<grid, 256>>>(iters, scratch, d_cyc);
        });
        GFX936_CUDA_CHECK(hipGetLastError());
        // In-kernel shader cycle counter: max over WGs, measured in the last timed launch.
        std::vector<unsigned long long> h(grid);
        GFX936_CUDA_CHECK(hipMemcpy(h.data(), d_cyc, grid * sizeof(unsigned long long), hipMemcpyDeviceToHost));
        unsigned long long cyc_max = 0;
        for (auto v : h) cyc_max = cyc_max > v ? cyc_max : v;
        const double mmac = (double)grid * 4 * iters * 16;         // waves * iters * 16 MMAC/wave
        const double flops = mmac * 16.0 * 16.0 * 16.0 * 2.0;
        const double tflops = flops / (ms * 1e-3);
        const double shader_ghz = (double)cyc_max / (ms * 1e-3) / 1e9;          // core clock, time-based
        const double cyc_per_mmac = (double)cyc_max / ((double)iters * 16);     // per wave
        printf("[mma_peak ] wgs/CU=%d waves/CU=%d (waves/SIMD=%d): %.4f ms  %.1f TFLOPS  shader_clock=%.3f GHz"
               "  %.2f cyc/MMAC/wave -> %.2f cyc/MMAC/SIMD\n",
               wgs, wgs * 4, wgs, ms, tflops / 1e12, shader_ghz, cyc_per_mmac, cyc_per_mmac / wgs);
    }

    // ---- 2/3/4) memory bandwidth -------------------------------------------
    const size_t hbm_bytes = (size_t)2 << 30;                        // 2 GiB
    uint4* buf;
    GFX936_CUDA_CHECK(hipMalloc(&buf, hbm_bytes));
    GFX936_CUDA_CHECK(hipMemset(buf, 1, hbm_bytes));
    // {label, WGs per CU, per-WG working set (B), unroll, bytes per repeat per WG}
    struct C { const char* name; int wgs; size_t ws; int u; } cases[] = {
        {"HBM  8 WGs/CU", CUs * 8, (size_t)256 * 8 * 16 * 5, 8},   // 160 KiB/WG x 640 WGs = 100 MiB >> L2
        {"L2   1 WG /CU", CUs * 1, (size_t)256 * 8 * 16 * 2, 8},   // 64 KiB/WG
        {"L2   2 WGs/CU", CUs * 2, (size_t)256 * 8 * 16,     8},   // 32 KiB/WG
        {"L2   4 WGs/CU", CUs * 4, (size_t)256 * 4 * 16,     4},   // 16 KiB/WG
        {"L2   8 WGs/CU", CUs * 8, (size_t)256 * 2 * 16,     2},   // 8 KiB/WG
        {"L1   1 WG /CU", CUs * 1, (size_t)256 * 4 * 16,     4},   // 16 KiB/WG (L1 = 32 KiB)
        {"L1   2 WGs/CU", CUs * 2, (size_t)256 * 2 * 16,     2},   // 8 KiB/WG
    };
    for (auto& c : cases) {
        const int reps = (int)((size_t)16 << 30 / (c.ws * c.wgs));  // ~16 GiB of traffic per launch
        auto launch = [&] {
            if (c.u == 2)      read_ws<2><<<c.wgs, 256>>>(buf, c.ws / 16, reps, (uint32_t*)scratch);
            else if (c.u == 4) read_ws<4><<<c.wgs, 256>>>(buf, c.ws / 16, reps, (uint32_t*)scratch);
            else               read_ws<8><<<c.wgs, 256>>>(buf, c.ws / 16, reps, (uint32_t*)scratch);
        };
        float ms = bench(launch);
        GFX936_CUDA_CHECK(hipGetLastError());
        const double gbs = (double)c.ws * c.wgs * reps / (ms * 1e-3) / 1e9;
        printf("[bw       ] %s: ws=%5zu KiB/WG unroll=%d : %.4f ms  %7.1f GB/s total  (%.1f GB/s per WG, %.1f GB/s per CU)\n",
               c.name, c.ws / 1024, c.u, ms, gbs, gbs / c.wgs, gbs / CUs);
    }
    {
        const size_t n_vec = hbm_bytes / 16;
        float ms = bench([&] { write_bw<8><<<CUs * 8, 256>>>(buf, n_vec, 4, (uint32_t*)scratch); });
        GFX936_CUDA_CHECK(hipGetLastError());
        printf("[bw       ] %-18s: %.4f ms  %.1f GB/s\n", "HBM write (2 GiB)", ms, (double)hbm_bytes * 4 / (ms * 1e-3) / 1e9);
    }
    GFX936_CUDA_CHECK(hipFree(buf));
    GFX936_CUDA_CHECK(hipFree(scratch));
    GFX936_CUDA_CHECK(hipFree(d_cyc));
    return 0;
}
