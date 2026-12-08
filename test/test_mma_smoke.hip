// test_mma_smoke.hip -- Phase 0: prove the v_mmac_f32_16x16x16_bf16 lane mapping
// on real gfx936 silicon. Two shapes, both checked against a CPU FP32 reference
// computed from the BF16-rounded inputs: 16x16x16 (1 wave) and 64x64x64 (4x4 waves).
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
#include <random>

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include "common/mma_gfx936.hpp"

using namespace gfx936;

__global__ void __launch_bounds__(64) mma_16x16x16(const __hip_bfloat16* __restrict__ A,
                                                   const __hip_bfloat16* __restrict__ B,
                                                   float* __restrict__ D) {
    const uint32_t r = a_row(), ka = a_k0(), cb = b_col(), kb = b_k0();
    // A [M=16,K=16] row-major: 4 contiguous bf16 along K.
    s16x4 a = ld_bf16x4(A + r * 16 + ka);
    // B given as [N,K] row-major (NT): col = l_lo, 4 contiguous bf16 along K.
    s16x4 b = ld_bf16x4(B + cb * 16 + kb);
    f32x4 d = mma_bf16_16x16x16(a, b, (f32x4){0.f, 0.f, 0.f, 0.f});
    const uint32_t c0 = d_col0();
    D[r * 16 + c0 + 0] = d.x; D[r * 16 + c0 + 4] = d.y;
    D[r * 16 + c0 + 8] = d.z; D[r * 16 + c0 + 12] = d.w;
}

// One wave per 16x16 output tile, K loop with 4 MMA steps.
__global__ void __launch_bounds__(256) mma_64x64x64(const __hip_bfloat16* __restrict__ A,
                                                   const __hip_bfloat16* __restrict__ B,
                                                   float* __restrict__ D) {
    const int wm = blockIdx.x;                // 0..3  (blockIdx.x)
    const int wn = (threadIdx.x >> 6) & 3;    // 0..3  (wave id in block)
    A += wm * 16 * 64; B += wn * 16 * 64; D += wm * 16 * 64 + wn * 16;
    f32x4 acc = (f32x4){0.f, 0.f, 0.f, 0.f};
    const uint32_t r = a_row(), cb = b_col(), rk = r * 64 + a_k0(), ck = cb * 64 + b_k0();
    for (int k0 = 0; k0 < 64; k0 += 16) {
        s16x4 a = *reinterpret_cast<const s16x4*>(A + rk + k0);
        s16x4 b = *reinterpret_cast<const s16x4*>(B + ck + k0);
        acc = mma_bf16_16x16x16(a, b, acc);
    }
    const uint32_t c0 = d_col0();
    float* out = D + r * 64 + c0;
    out[0] = acc.x; out[4] = acc.y; out[8] = acc.z; out[12] = acc.w;
}

static bool run_case(const char* name, int M, int N, int K, unsigned seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> nd(0.f, 1.f);
    const size_t nA = (size_t)M * K, nB = (size_t)N * K, nD = (size_t)M * N;
    std::vector<__hip_bfloat16> hA(nA), hB(nB);
    for (auto& x : hA) x = f32_to_bf16_rn(nd(rng));
    for (auto& x : hB) x = f32_to_bf16_rn(nd(rng));

    __hip_bfloat16 *dA, *dB; float* dD;
    GFX936_CUDA_CHECK(hipMalloc(&dA, nA * 2)); GFX936_CUDA_CHECK(hipMalloc(&dB, nB * 2));
    GFX936_CUDA_CHECK(hipMalloc(&dD, nD * 4));
    GFX936_CUDA_CHECK(hipMemcpy(dA, hA.data(), nA * 2, hipMemcpyHostToDevice));
    GFX936_CUDA_CHECK(hipMemcpy(dB, hB.data(), nB * 2, hipMemcpyHostToDevice));
    GFX936_CUDA_CHECK(hipMemset(dD, 0xCF, nD * 4));

    hipEvent_t t0, t1;
    GFX936_CUDA_CHECK(hipEventCreate(&t0)); GFX936_CUDA_CHECK(hipEventCreate(&t1));
    GFX936_CUDA_CHECK(hipEventRecord(t0));
    if (M == 16) mma_16x16x16<<<1, 64>>>(dA, dB, dD);
    else         mma_64x64x64<<<4, 256>>>(dA, dB, dD);  // 4 blocks x 4 waves = 16 tiles
    GFX936_CUDA_CHECK(hipEventRecord(t1));
    GFX936_CUDA_CHECK(hipGetLastError());
    GFX936_CUDA_CHECK(hipEventSynchronize(t1));
    float ms = 0.f; GFX936_CUDA_CHECK(hipEventElapsedTime(&ms, t0, t1));

    std::vector<float> hD(nD);
    GFX936_CUDA_CHECK(hipMemcpy(hD.data(), dD, nD * 4, hipMemcpyDeviceToHost));

    // CPU reference: FP32 dot products over the BF16-rounded inputs.
    double max_abs = 0.0, max_rel = 0.0, max_den = 1e-9;
    for (int i = 0; i < M; ++i) {
        for (int j = 0; j < N; ++j) {
            double ref = 0.0;
            for (int p = 0; p < K; ++p)
                ref += (double)__bfloat162float(hA[(size_t)i * K + p]) *
                       (double)__bfloat162float(hB[(size_t)j * K + p]);
            const double got = hD[(size_t)i * N + j];
            const double abs = std::fabs(got - ref);
            max_den = std::max(max_den, std::fabs(ref));
            max_abs = std::max(max_abs, abs);
            max_rel = std::max(max_rel, abs / std::max(std::fabs(ref), 1e-6));
        }
    }
    const bool ok = max_abs < 1e-2 && max_rel < 1e-3;
    printf("[%-5s] %dx%dx%d  max_abs_err=%.3e (<1e-2)  max_rel_err=%.3e (<1e-3)  kernel=%.4f ms  %s\n",
           name, M, N, K, max_abs, max_rel, ms, ok ? "PASS" : "FAIL");
    (void)!hipEventDestroy(t0); (void)!hipEventDestroy(t1);
    (void)!hipFree(dA); (void)!hipFree(dB); (void)!hipFree(dD);
    return ok;
}

int main() {
    hipDeviceProp_t p;
    GFX936_CUDA_CHECK(hipGetDeviceProperties(&p, 0));
    printf("device=%s gcnArchName=%s CUs=%d wavefront=%d LDS=%zuKB clock=%dkHz mem=%.1fGB\n",
           p.name, p.gcnArchName, p.multiProcessorCount, p.warpSize, p.sharedMemPerBlock / 1024,
           p.clockRate, p.totalGlobalMem / 1073741824.0);
    int major, minor;
    if (hipDriverGetVersion(&major) == hipSuccess) printf("HIP driver runtime version: %d\n", major);
    const bool a = run_case("bf16", 16, 16, 16, 1);
    const bool b = run_case("bf16", 64, 64, 64, 2);
    GFX936_CUDA_CHECK(hipDeviceSynchronize());
    printf("%s\n", (a && b) ? "ALL TESTS PASSED" : "SOME TESTS FAILED");
    return (a && b) ? 0 : 1;
}
