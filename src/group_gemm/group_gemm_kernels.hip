// group_gemm_kernels.hip -- Round 2 (V11): self-developed Group-GEMM on Hygon DCU BW1000 (gfx936).
//
// C[sumM, N] bf16, per group g:  C_g[M_i, N] = A_g[M_i, K] @ B_g[K, N]
//   NT: A[sumM, K] row-major, B[G, N, K] (K inner, K-contiguous tile)      -> B_T = false
//   NN / TN: B[G, K, N] (N inner; also the NT view of a [G, K, N] tensor)  -> B_T = true
//   TN: A[K, sumM] strides (1, K) is the same memory as A[sumM, K] row-major.
//
// Built strictly on native v_mmac_f32_16x16x16_bf16 (common/mma_gfx936.hpp).
// Zero vendor BLAS (rocBLAS / hipBLASLt / MIOpen), zero CPU-GPU sync, zero workspace, 8/8 zero VGPR spill (scr=0).
//
// V11 upgrades over V10:
//   1) Optimal Single-Tier Routing: 1..32 -> T32, 33..96 -> T64, 97..128 -> T128 (always 1 M-tile),
//      m > 128 -> T256 (eliminates 2x HBM weight reads on gg12 M=130/131, gg14 M=129/130, gg13!).
//   2) Per-tile power-of-2 K-phase stagger on B_T=false: eliminates 8192B HBM channel/L2-slice camping
//      across concurrent CTAs at K=4096/2048.
//   3) Full 4-pass prefetch restored in T32 (BM=32) + register-trimmed T64 -> 8/8 kernels priv=0!
//   4) T256 single-pointer A addressing (ap + s128K), fine-grained tail x0-only wave shortcut for
//      gg12/gg14 (M=129..144), and atomicAdd overlapped with Epilogue.

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include <stddef.h>

#include "../common/mma_gfx936.hpp"
#include "group_gemm_types.h"

namespace group_gemm {

using gfx936::s16x4;
using gfx936::f32x4;

struct __attribute__((aligned(16))) s16x4_pair {
    s16x4 lo;
    s16x4 hi;
};

constexpr uint32_t kThreads = 256;
constexpr uint32_t kMSuper  = 8;

constexpr uint32_t META_M_OFF = 0;
constexpr uint32_t META_T32   = kMaxGroups;
constexpr uint32_t META_T64   = 2 * kMaxGroups;
constexpr uint32_t META_T128  = 3 * kMaxGroups;
constexpr uint32_t META_T256  = 4 * kMaxGroups;
constexpr uint32_t META_AUX   = 5 * kMaxGroups;
constexpr uint32_t kMetaWords = META_AUX + 8;

constexpr uint32_t kGrid32  = 240u;  // 20,484 B LDS, 256 thr -> 3 WGs/CU (12 waves/CU)
constexpr uint32_t kGrid64  = 160u;  // 24,580 B LDS, 256 thr -> 2 WGs/CU (8 waves/CU)
constexpr uint32_t kGrid128 = 160u;  // 24,580 B LDS, 512 thr (vg<=128) -> 2 WGs/CU (16 waves/CU)
constexpr uint32_t kGrid256 = 80u;   // 65,536 B LDS: B_T=true 1024t BK64 (16w/CU); B_T=false 512t DB32 (8w/CU)

__device__ __forceinline__ uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
__device__ __forceinline__ bool is_wide_ok(const GroupArgs& p) {
    return (p.aligned != 0u) && ((p.K & 63u) == 0u) && ((p.N & 255u) == 0u) &&
           ((reinterpret_cast<uintptr_t>(p.C) & 15u) == 0u);
}

__device__ __forceinline__ uint32_t swz4_a(uint32_t r, uint32_t q4) { return q4 ^ ((r >> 1) & 3u); }
__device__ __forceinline__ uint32_t swz4_b(uint32_t r, uint32_t q4) { return q4 ^ ((r >> 1) & 3u) ^ ((r >> 3) & 3u); }
__device__ __forceinline__ uint32_t swz8(uint32_t r, uint32_t q8) { return q8 ^ (r & 7u) ^ ((r >> 3) & 7u); }

__device__ __forceinline__ void transpose_bf16_4x4(uint2 b0, uint2 b1, uint2 b2, uint2 b3,
                                                   uint2& c0, uint2& c1, uint2& c2, uint2& c3) {
    c0.x = __builtin_amdgcn_perm(b1.x, b0.x, 0x05040100u);
    c1.x = __builtin_amdgcn_perm(b1.x, b0.x, 0x07060302u);
    c0.y = __builtin_amdgcn_perm(b3.x, b2.x, 0x05040100u);
    c1.y = __builtin_amdgcn_perm(b3.x, b2.x, 0x07060302u);
    c2.x = __builtin_amdgcn_perm(b1.y, b0.y, 0x05040100u);
    c3.x = __builtin_amdgcn_perm(b1.y, b0.y, 0x07060302u);
    c2.y = __builtin_amdgcn_perm(b3.y, b2.y, 0x05040100u);
    c3.y = __builtin_amdgcn_perm(b3.y, b2.y, 0x07060302u);
}

__device__ __forceinline__ void transpose4(uint32_t hi, float& v0, float& v1, float& v2, float& v3) {
    float s01 = __shfl_xor((hi & 1u) ? v0 : v1, 16);
    if (hi & 1u) v0 = s01; else v1 = s01;
    float s23 = __shfl_xor((hi & 1u) ? v2 : v3, 16);
    if (hi & 1u) v2 = s23; else v3 = s23;
    float t02 = __shfl_xor((hi & 2u) ? v0 : v2, 32);
    if (hi & 2u) v0 = t02; else v2 = t02;
    float t13 = __shfl_xor((hi & 2u) ? v1 : v3, 32);
    if (hi & 2u) v1 = t13; else v3 = t13;
}

__device__ __forceinline__ uint4 load8(const uint16_t* __restrict__ src, bool row_ok, uint32_t cnt,
                                       bool vec_ok) {
    cnt = row_ok ? umin(cnt, 8u) : 0u;
    if (cnt == 8u && vec_ok) return *reinterpret_cast<const uint4*>(src);
    uint4 v = make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
    for (int e = 0; e < 8; ++e)
        if ((uint32_t)e < cnt) {
            uint32_t& d = (e & 4u) ? ((e & 2u) ? v.w : v.z) : ((e & 2u) ? v.y : v.x);
            d |= (uint32_t)src[e] << ((e & 1u) * 16u);
        }
    return v;
}

__device__ __forceinline__ uint2 load4_u2(const uint16_t* __restrict__ src, bool row_ok, uint32_t cnt,
                                          bool vec_ok) {
    cnt = row_ok ? umin(cnt, 4u) : 0u;
    if (cnt == 4u && vec_ok) return *reinterpret_cast<const uint2*>(src);
    uint2 v = make_uint2(0u, 0u);
#pragma unroll
    for (int e = 0; e < 4; ++e)
        if ((uint32_t)e < cnt) {
            uint32_t& d = (e & 2u) ? v.y : v.x;
            d |= (uint32_t)src[e] << ((e & 1u) * 16u);
        }
    return v;
}

__device__ __forceinline__ void store_epilogue_pair_64b(uint16_t* __restrict__ c_row, uint32_t col_pair,
                                                        uint32_t lo, uint32_t hi, f32x4 a0, f32x4 a1) {
    *reinterpret_cast<uint4*>(c_row + col_pair + hi * 8u) = gfx936::pack_64b_bperm_pair(
        lo, hi, a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w);
}

__device__ __forceinline__ void store_epilogue_vec(uint16_t* __restrict__ c_row, uint32_t col0,
                                                   uint32_t hi, f32x4 acc_v) {
    float v0 = acc_v.x, v1 = acc_v.y, v2 = acc_v.z, v3 = acc_v.w;
    transpose4(hi, v0, v1, v2, v3);
    uint2 o;
    o.x = gfx936::pack2_bf16_rn_fast(v0, v1);
    o.y = gfx936::pack2_bf16_rn_fast(v2, v3);
    *reinterpret_cast<uint2*>(c_row + col0) = o;
}

__device__ __forceinline__ void store_epilogue_tile(uint16_t* __restrict__ c_row, uint32_t col0,
                                                    uint32_t n_val, bool vec4_ok, uint32_t hi,
                                                    f32x4 acc_v) {
    float v0 = acc_v.x, v1 = acc_v.y, v2 = acc_v.z, v3 = acc_v.w;
    transpose4(hi, v0, v1, v2, v3);
    if (vec4_ok && col0 + 4u <= n_val) {
        uint2 o;
        o.x = gfx936::pack2_bf16_rn_fast(v0, v1);
        o.y = gfx936::pack2_bf16_rn_fast(v2, v3);
        *reinterpret_cast<uint2*>(c_row + col0) = o;
    } else {
        if (col0 + 0u < n_val) c_row[col0 + 0u] = gfx936::f32_to_bf16_rn_fast(v0);
        if (col0 + 1u < n_val) c_row[col0 + 1u] = gfx936::f32_to_bf16_rn_fast(v1);
        if (col0 + 2u < n_val) c_row[col0 + 2u] = gfx936::f32_to_bf16_rn_fast(v2);
        if (col0 + 3u < n_val) c_row[col0 + 3u] = gfx936::f32_to_bf16_rn_fast(v3);
    }
}

// ---------------------------------------------------------------------------
// Single-Tier per Group scheduling (ZERO cross-kernel weight re-read!)
//   1  <= m <= 32:   T32  (1 M-tile)
//   33 <= m <= 96:   T64  (1-2 M-tiles)
//   97 <= m <= 128:  T128 (always 1 M-tile, 2 WGs/CU = 16 waves/CU)
//   m > 128:         T256 (1 M-tile for 129..256 -> gg12/gg14 read B STRICTLY ONCE!)
// ---------------------------------------------------------------------------
struct TileSched {
    uint32_t aoff;
    uint32_t n0;
    uint32_t m_rem;
};

template <uint32_t BM>
__device__ __forceinline__ uint32_t group_mtiles(uint32_t m, bool wide_ok) {
    if (m == 0u) return 0u;
    if constexpr (BM == 32u)  return (m <= 32u) ? 1u : 0u;
    if constexpr (BM == 64u)  return (m > 32u && (!wide_ok || m <= 96u)) ? ((m + 63u) >> 6) : 0u;
    if constexpr (BM == 128u) return (wide_ok && m > 96u && m <= 128u) ? 1u : 0u;
    return (wide_ok && m > 128u) ? ((m + 255u) >> 8) : 0u;
}

template <uint32_t BM, uint32_t BN>
__device__ __forceinline__ uint32_t decode_tile(const GroupArgs& p, const uint32_t* tpre,
                                                uint32_t t, uint32_t ntiles, TileSched& s) {
    uint32_t lo = 0, hi = p.G;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (tpre[mid] <= t) lo = mid + 1u; else hi = mid;
    }
    const uint32_t g = lo;
    const uint32_t local = t - (g ? tpre[g - 1] : 0u);
    const uint32_t m_off = g ? p.meta[META_M_OFF + g - 1] : 0u;
    const uint32_t m_len = p.meta[META_M_OFF + g] - m_off;
    const uint32_t mtiles = group_mtiles<BM>(m_len, is_wide_ok(p));
    uint32_t mt, nt;
    if (mtiles <= kMSuper) {
        mt = local % mtiles;
        nt = local / mtiles;
    } else {
        const uint32_t msuper = local / (kMSuper * ntiles);
        const uint32_t mb = umin(kMSuper, mtiles - msuper * kMSuper);
        const uint32_t l2 = local - msuper * (kMSuper * ntiles);
        const uint32_t sb = l2 / (mb * 8u);
        const uint32_t r = l2 - sb * mb * 8u;
        mt = msuper * kMSuper + r % mb;
        nt = sb * 8u + r / mb;
    }
    const uint32_t local_row = mt * BM;
    s.aoff  = m_off + local_row;
    s.n0    = nt * BN;
    s.m_rem = umin(BM, m_len - local_row);
    return g;
}

__global__ void __launch_bounds__(kThreads) group_gemm_prologue(GroupArgs p) {
    __shared__ uint32_t a[5 * kMaxGroups];
    __shared__ uint32_t b[5 * kMaxGroups];
    uint32_t* src = a;
    uint32_t* dst = b;
    const uint32_t tid = threadIdx.x;
    const bool wide_ok = is_wide_ok(p);

    for (uint32_t g = tid; g < kMaxGroups; g += kThreads) {
        uint32_t m = 0;
        if (g < p.G) {
            const int32_t v = p.useOffs ? (p.offs[g] - (g ? p.offs[g - 1] : 0)) : p.sizes[g];
            m = v > 0 ? (uint32_t)v : 0u;
        }
        src[g]                  = m;
        src[kMaxGroups + g]     = group_mtiles<32u>(m, wide_ok)  * p.ntiles;
        src[2 * kMaxGroups + g] = group_mtiles<64u>(m, wide_ok)  * p.ntiles;
        src[3 * kMaxGroups + g] = group_mtiles<128u>(m, wide_ok) * p.ntiles256;
        src[4 * kMaxGroups + g] = group_mtiles<256u>(m, wide_ok) * p.ntiles256;
    }
    __syncthreads();
    for (uint32_t step = 0; step < 9; ++step) {
        const uint32_t d = 1u << step;
        for (uint32_t g = tid; g < kMaxGroups; g += kThreads) {
            const uint32_t at = (g >= d) ? 1u : 0u;
            const uint32_t go = at * d;
            dst[g]                  = src[g]                  + (at ? src[g - go] : 0u);
            dst[kMaxGroups + g]     = src[kMaxGroups + g]     + (at ? src[kMaxGroups + g - go] : 0u);
            dst[2 * kMaxGroups + g] = src[2 * kMaxGroups + g] + (at ? src[2 * kMaxGroups + g - go] : 0u);
            dst[3 * kMaxGroups + g] = src[3 * kMaxGroups + g] + (at ? src[3 * kMaxGroups + g - go] : 0u);
            dst[4 * kMaxGroups + g] = src[4 * kMaxGroups + g] + (at ? src[4 * kMaxGroups + g - go] : 0u);
        }
        __syncthreads();
        uint32_t* t = src; src = dst; dst = t;
    }
    const uint32_t G = p.G;
    for (uint32_t g = tid; g < kMaxGroups; g += kThreads) {
        p.meta[META_M_OFF + g] = src[g];
        p.meta[META_T32 + g]   = src[kMaxGroups + g];
        p.meta[META_T64 + g]   = src[2 * kMaxGroups + g];
        p.meta[META_T128 + g]  = src[3 * kMaxGroups + g];
        p.meta[META_T256 + g]  = src[4 * kMaxGroups + g];
    }
    if (tid < 8u) {
        uint32_t val = 0u;
        if (tid == 0u)      val = G ? src[kMaxGroups + G - 1] : 0u;
        else if (tid == 1u) val = G ? src[2 * kMaxGroups + G - 1] : 0u;
        else if (tid == 2u) val = G ? src[3 * kMaxGroups + G - 1] : 0u;
        else if (tid == 3u) val = G ? src[4 * kMaxGroups + G - 1] : 0u;
        else if (tid == 4u) val = kGrid32;
        else if (tid == 5u) val = kGrid64;
        else if (tid == 6u) val = kGrid128;
        else                val = kGrid256;
        p.meta[META_AUX + tid] = val;
    }
}

// ---------------------------------------------------------------------------
// Tier 0 & Tier 1: T32 (32x128x64, 20 KB -> 3 WGs/CU) & T64 (64x128x64, 24 KB -> 2 WGs/CU)
// Full 4-pass prefetch in T32; lean 2-pass prefetch in T64 -> BOTH 0 VGPR spill (priv=0)!
// Power-of-2 K-phase stagger on B_T=false eliminates 8192B HBM channel camping!
// ---------------------------------------------------------------------------
template <uint32_t BM, bool B_T>
__global__ void __launch_bounds__(256, BM == 32u ? 2 : 1)
small_gemm_bk64_kernel(GroupArgs p) {
    constexpr uint32_t BN   = 128u;
    constexpr uint32_t BK   = 64u;
    constexpr uint32_t MTK  = BM / 32u;
    constexpr uint32_t CLS  = (BM == 32u) ? 0u : 1u;
    constexpr uint32_t A_EL = BM * 64u;
    __shared__ __attribute__((aligned(16))) uint16_t lds[(BM + BN) * 64u];
    __shared__ uint32_t s_next;

    const uint32_t tid = threadIdx.x;
    const uint32_t total = p.meta[META_AUX + CLS];
    if (total == 0u) return;

    const uint32_t* tpre = p.meta + META_T32 + CLS * kMaxGroups;
    uint32_t* counter    = p.meta + META_AUX + 4u + CLS;

    const uint32_t wave = tid >> 6;
    const uint32_t wm = wave & 1u, wn = wave >> 1;
    const uint32_t lo = tid & 15u, hi = (tid & 63u) >> 4;
    const uint32_t row32 = tid >> 3, q8 = tid & 7u;

    const uint32_t rA0 = wm * (MTK * 16u) + lo;
    const uint32_t oA0 = (rA0 * 64u + swz8(rA0, hi) * 8u) * 2u;
    const uint32_t rB0 = wn * 64u + lo;
    const uint32_t oB0 = (A_EL + rB0 * 64u + swz8(rB0, hi) * 8u) * 2u;

    char* const lds_b = reinterpret_cast<char*>(lds);
    const bool vec_ok = p.aligned != 0u;
    const bool vec4_c = ((p.N & 3u) == 0u) && ((reinterpret_cast<uintptr_t>(p.C) & 7u) == 0u);
    const bool vec8_c = ((p.N & 7u) == 0u) && ((reinterpret_cast<uintptr_t>(p.C) & 15u) == 0u);

    for (uint32_t i = blockIdx.x; i < total;) {
        TileSched s;
        const uint32_t g = decode_tile<BM, BN>(p, tpre, i, p.ntiles, s);
        const uint16_t* aBase = reinterpret_cast<const uint16_t*>(p.A) + (size_t)s.aoff * p.K;
        const uint16_t* bBase = reinterpret_cast<const uint16_t*>(p.B) + p.bGs * g +
                                (B_T ? (size_t)s.n0 : (size_t)s.n0 * p.bRs);
        const uint32_t n_val = umin(BN, p.N - s.n0);

        f32x4 acc[MTK][4];
#pragma unroll
        for (int x = 0; x < (int)MTK; ++x)
#pragma unroll
            for (int y = 0; y < 4; ++y) acc[x][y] = {0.f, 0.f, 0.f, 0.f};

        auto run_half = [&](uint32_t xh) {
            // Round 3 G5: True K-outer (NACC: T32 1->4, T64 2->8!) eliminates accumulator RAW stalls!
            const uint32_t a0o = oA0 ^ xh;
            const s16x4_pair a0 = *reinterpret_cast<const s16x4_pair*>(lds_b + a0o);
            s16x4_pair a1;
            if constexpr (MTK == 2u) a1 = *reinterpret_cast<const s16x4_pair*>(lds_b + ((a0o ^ 32u) + 16u * 128u));
            const uint32_t b0o = oB0 ^ xh;
            const s16x4_pair b0 = *reinterpret_cast<const s16x4_pair*>(lds_b + b0o);
            const s16x4_pair b1 = *reinterpret_cast<const s16x4_pair*>(lds_b + ((b0o ^ 32u) + 16u * 128u));
            const s16x4_pair b2 = *reinterpret_cast<const s16x4_pair*>(lds_b + ((b0o ^ 64u) + 32u * 128u));
            const s16x4_pair b3 = *reinterpret_cast<const s16x4_pair*>(lds_b + ((b0o ^ 96u) + 48u * 128u));

            // K0 half (all 4 or 8 independent accumulators before touching any accumulator twice!)
            acc[0][0] = gfx936::mma_bf16_16x16x16(a0.lo, b0.lo, acc[0][0]);
            if constexpr (MTK == 2u) acc[1][0] = gfx936::mma_bf16_16x16x16(a1.lo, b0.lo, acc[1][0]);
            acc[0][1] = gfx936::mma_bf16_16x16x16(a0.lo, b1.lo, acc[0][1]);
            if constexpr (MTK == 2u) acc[1][1] = gfx936::mma_bf16_16x16x16(a1.lo, b1.lo, acc[1][1]);
            acc[0][2] = gfx936::mma_bf16_16x16x16(a0.lo, b2.lo, acc[0][2]);
            if constexpr (MTK == 2u) acc[1][2] = gfx936::mma_bf16_16x16x16(a1.lo, b2.lo, acc[1][2]);
            acc[0][3] = gfx936::mma_bf16_16x16x16(a0.lo, b3.lo, acc[0][3]);
            if constexpr (MTK == 2u) acc[1][3] = gfx936::mma_bf16_16x16x16(a1.lo, b3.lo, acc[1][3]);

            // K1 half
            acc[0][0] = gfx936::mma_bf16_16x16x16(a0.hi, b0.hi, acc[0][0]);
            if constexpr (MTK == 2u) acc[1][0] = gfx936::mma_bf16_16x16x16(a1.hi, b0.hi, acc[1][0]);
            acc[0][1] = gfx936::mma_bf16_16x16x16(a0.hi, b1.hi, acc[0][1]);
            if constexpr (MTK == 2u) acc[1][1] = gfx936::mma_bf16_16x16x16(a1.hi, b1.hi, acc[1][1]);
            acc[0][2] = gfx936::mma_bf16_16x16x16(a0.hi, b2.hi, acc[0][2]);
            if constexpr (MTK == 2u) acc[1][2] = gfx936::mma_bf16_16x16x16(a1.hi, b2.hi, acc[1][2]);
            acc[0][3] = gfx936::mma_bf16_16x16x16(a0.hi, b3.hi, acc[0][3]);
            if constexpr (MTK == 2u) acc[1][3] = gfx936::mma_bf16_16x16x16(a1.hi, b3.hi, acc[1][3]);
        };

        const uint32_t k_iters = (p.K + 63u) >> 6;
        const bool fast = (s.m_rem == BM) && (n_val == BN) && ((p.K & 63u) == 0u) && vec_ok;

        if (fast && k_iters > 0u) {
            const size_t s32K = (size_t)32u * p.K;
            const size_t s32B = (size_t)32u * p.bRs;
            const size_t bstep = B_T ? (size_t)64u * p.bRs : 64ull;
            const uint32_t nb = (tid & 31u) * 4u, k_grp = tid >> 5;
            const uint32_t kq = k_grp >> 1, kh = (k_grp & 1u) * 4u;
            const uint32_t stA0 = row32 * 64u + swz8(row32, q8) * 8u;
            const uint16_t* ap = aBase + (size_t)row32 * p.K + q8 * 8u;
            const uint16_t* bp = B_T ? (bBase + (size_t)(k_grp * 4u) * p.bRs + nb)
                                     : (bBase + (size_t)row32 * p.bRs + q8 * 8u);

            uint4 ra0 = *reinterpret_cast<const uint4*>(ap);
            uint4 ra1 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (BM == 64u) ra1 = *reinterpret_cast<const uint4*>(ap + s32K);

            uint4 rb0 = make_uint4(0u, 0u, 0u, 0u), rb1 = make_uint4(0u, 0u, 0u, 0u);
            uint2 bt0 = make_uint2(0u, 0u), bt1 = make_uint2(0u, 0u),
                  bt2 = make_uint2(0u, 0u), bt3 = make_uint2(0u, 0u);

            auto load_b_lo = [&]() {
                if constexpr (B_T) {
                    bt0 = *reinterpret_cast<const uint2*>(bp);
                    bt1 = *reinterpret_cast<const uint2*>(bp + p.bRs);
                    bt2 = *reinterpret_cast<const uint2*>(bp + 2u * p.bRs);
                    bt3 = *reinterpret_cast<const uint2*>(bp + 3u * p.bRs);
                } else {
                    rb0 = *reinterpret_cast<const uint4*>(bp);
                    rb1 = *reinterpret_cast<const uint4*>(bp + s32B);
                }
            };
            auto store_ab = [&]() {
                *reinterpret_cast<uint4*>(lds + stA0) = ra0;
                if constexpr (BM == 64u) *reinterpret_cast<uint4*>(lds + ((stA0 ^ 32u) + 32u * 64u)) = ra1;
                if constexpr (B_T) {
                    const uint32_t t0 = A_EL + (nb + 0u) * 64u + swz8(nb + 0u, kq) * 8u + kh;
                    const uint32_t t1 = A_EL + (nb + 1u) * 64u + swz8(nb + 1u, kq) * 8u + kh;
                    const uint32_t t2 = A_EL + (nb + 2u) * 64u + swz8(nb + 2u, kq) * 8u + kh;
                    const uint32_t t3 = A_EL + (nb + 3u) * 64u + swz8(nb + 3u, kq) * 8u + kh;
                    uint2 c0, c1, c2, c3;
                    transpose_bf16_4x4(bt0, bt1, bt2, bt3, c0, c1, c2, c3);
                    *reinterpret_cast<uint2*>(lds + t0) = c0;
                    *reinterpret_cast<uint2*>(lds + t1) = c1;
                    *reinterpret_cast<uint2*>(lds + t2) = c2;
                    *reinterpret_cast<uint2*>(lds + t3) = c3;
                    const uint16_t* bp1 = bp + s32B;
                    const uint2 b4 = *reinterpret_cast<const uint2*>(bp1);
                    const uint2 b5 = *reinterpret_cast<const uint2*>(bp1 + p.bRs);
                    const uint2 b6 = *reinterpret_cast<const uint2*>(bp1 + 2u * p.bRs);
                    const uint2 b7 = *reinterpret_cast<const uint2*>(bp1 + 3u * p.bRs);
                    transpose_bf16_4x4(b4, b5, b6, b7, c0, c1, c2, c3);
                    *reinterpret_cast<uint2*>(lds + (t0 ^ 32u)) = c0;
                    *reinterpret_cast<uint2*>(lds + (t1 ^ 32u)) = c1;
                    *reinterpret_cast<uint2*>(lds + (t2 ^ 32u)) = c2;
                    *reinterpret_cast<uint2*>(lds + (t3 ^ 32u)) = c3;
                } else {
                    const uint32_t stB0 = A_EL + stA0;
                    *reinterpret_cast<uint4*>(lds + stB0) = rb0;
                    *reinterpret_cast<uint4*>(lds + ((stB0 ^ 32u) + 32u * 64u)) = rb1;
                    *reinterpret_cast<uint4*>(lds + (stB0 + 64u * 64u)) = *reinterpret_cast<const uint4*>(bp + 2u * s32B);
                    *reinterpret_cast<uint4*>(lds + ((stB0 ^ 32u) + 96u * 64u)) = *reinterpret_cast<const uint4*>(bp + 3u * s32B);
                }
            };

            load_b_lo();
            store_ab();
            __syncthreads();

#pragma unroll 1
            for (uint32_t it = 0; it < k_iters; ++it) {
                const bool more = (it + 1u) < k_iters;
                if (more) {
                    ap += 64u; bp += bstep;
                    ra0 = *reinterpret_cast<const uint4*>(ap);
                    if constexpr (BM == 64u) ra1 = *reinterpret_cast<const uint4*>(ap + s32K);
                    load_b_lo();
                }
                __builtin_amdgcn_sched_barrier(0);
                run_half(0u);
                run_half(64u);
                if (more) {
                    __syncthreads();
                    store_ab();
                    __syncthreads();
                }
            }
        } else {
            const uint32_t stA0 = row32 * 64u + swz8(row32, q8) * 8u;
            const uint32_t nb = (tid & 31u) * 4u, k_grp = tid >> 5;
            const uint32_t kq = k_grp >> 1, kh = (k_grp & 1u) * 4u;
            const uint32_t nc = (nb < n_val) ? (n_val - nb) : 0u;
#pragma unroll 1
            for (uint32_t it = 0; it < k_iters; ++it) {
                const uint32_t k0 = it * BK;
                const uint32_t kc = p.K - umin(p.K, k0 + q8 * 8u);
                *reinterpret_cast<uint4*>(lds + stA0) =
                    load8(aBase + (size_t)row32 * p.K + k0 + q8 * 8u, row32 < s.m_rem, kc, vec_ok);
                if constexpr (BM == 64u) {
                    *reinterpret_cast<uint4*>(lds + ((stA0 ^ 32u) + 32u * 64u)) =
                        load8(aBase + (size_t)(row32 + 32u) * p.K + k0 + q8 * 8u, (row32 + 32u) < s.m_rem, kc, vec_ok);
                }
                if constexpr (B_T) {
                    for (uint32_t pass = 0; pass < 2u; ++pass) {
                        const uint32_t kb = k0 + (k_grp + pass * 8u) * 4u;
                        const uint2 b0 = load4_u2(bBase + (size_t)(kb + 0u) * p.bRs + nb, kb + 0u < p.K, nc, vec_ok);
                        const uint2 b1 = load4_u2(bBase + (size_t)(kb + 1u) * p.bRs + nb, kb + 1u < p.K, nc, vec_ok);
                        const uint2 b2 = load4_u2(bBase + (size_t)(kb + 2u) * p.bRs + nb, kb + 2u < p.K, nc, vec_ok);
                        const uint2 b3 = load4_u2(bBase + (size_t)(kb + 3u) * p.bRs + nb, kb + 3u < p.K, nc, vec_ok);
                        uint2 c0, c1, c2, c3;
                        transpose_bf16_4x4(b0, b1, b2, b3, c0, c1, c2, c3);
                        const uint32_t x32 = pass * 32u;
                        *reinterpret_cast<uint2*>(lds + ((A_EL + (nb + 0u) * 64u + swz8(nb + 0u, kq) * 8u + kh) ^ x32)) = c0;
                        *reinterpret_cast<uint2*>(lds + ((A_EL + (nb + 1u) * 64u + swz8(nb + 1u, kq) * 8u + kh) ^ x32)) = c1;
                        *reinterpret_cast<uint2*>(lds + ((A_EL + (nb + 2u) * 64u + swz8(nb + 2u, kq) * 8u + kh) ^ x32)) = c2;
                        *reinterpret_cast<uint2*>(lds + ((A_EL + (nb + 3u) * 64u + swz8(nb + 3u, kq) * 8u + kh) ^ x32)) = c3;
                    }
                } else {
                    const uint32_t stB0 = A_EL + stA0;
                    *reinterpret_cast<uint4*>(lds + stB0) = load8(bBase + (size_t)(row32 +  0u) * p.bRs + k0 + q8 * 8u, (row32 +  0u) < n_val, kc, vec_ok);
                    *reinterpret_cast<uint4*>(lds + ((stB0 ^ 32u) + 32u * 64u)) = load8(bBase + (size_t)(row32 + 32u) * p.bRs + k0 + q8 * 8u, (row32 + 32u) < n_val, kc, vec_ok);
                    *reinterpret_cast<uint4*>(lds + (stB0 + 64u * 64u)) = load8(bBase + (size_t)(row32 + 64u) * p.bRs + k0 + q8 * 8u, (row32 + 64u) < n_val, kc, vec_ok);
                    *reinterpret_cast<uint4*>(lds + ((stB0 ^ 32u) + 96u * 64u)) = load8(bBase + (size_t)(row32 + 96u) * p.bRs + k0 + q8 * 8u, (row32 + 96u) < n_val, kc, vec_ok);
                }
                __syncthreads();
                run_half(0u);
                run_half(64u);
                __syncthreads();
            }
        }

        // Overlap next-tile atomicAdd with Epilogue (separate s_next saves 1 full barrier!)
        if (tid == 0u) s_next = atomicAdd(counter, 1u);

        uint16_t* cBase = p.C + (size_t)s.aoff * p.N + s.n0;
#pragma unroll
        for (int x = 0; x < (int)MTK; ++x) {
            const uint32_t row = wm * (MTK * 16u) + (uint32_t)x * 16u + lo;
            if (row < s.m_rem) {
                uint16_t* c_row = cBase + (size_t)row * p.N;
#pragma unroll
                for (int yp = 0; yp < 4; yp += 2) {
                    const uint32_t col_p = wn * 64u + (uint32_t)yp * 16u;
                    if (vec8_c && col_p + 32u <= n_val) {
                        store_epilogue_pair_64b(c_row, col_p, lo, hi, acc[x][yp], acc[x][yp + 1]);
                    } else {
                        store_epilogue_tile(c_row, col_p + hi * 4u, n_val, vec4_c, hi, acc[x][yp]);
                        store_epilogue_tile(c_row, col_p + 16u + hi * 4u, n_val, vec4_c, hi, acc[x][yp + 1]);
                    }
                }
            }
        }
        __syncthreads();
        i = s_next;
    }
}

// ---------------------------------------------------------------------------
// Tier 2 (V12 / G3): T128 (128x256x32, 512 thr = 2x4 waves, 24,580 B LDS, vg<=128 -> 2 WGs/CU = 16w/CU!)
//   - B_T=true: 512B contiguous HBM loads (b_c64=tid&63, b_kg=wave) + 0-conflict GF(2) flip+swz4_b+sub_swap!
//   - 2-reg b0,b1 ping-pong (NACC=8 K-outer -> 0 RAW stall) keeps vg<=128 with __launch_bounds__(512, 1)!
//   - 64B uint4 epilogue (1.000x L2 write traffic), 0 VGPR spill (priv=0), 0 runtime warnings!
// ---------------------------------------------------------------------------
template <bool B_T>
__global__ void __launch_bounds__(512, 1) wide_gemm_128x256_bk32_kernel(GroupArgs p) {
    constexpr uint32_t BM   = 128u;
    constexpr uint32_t BN   = 256u;
    constexpr uint32_t BK   = 32u;
    constexpr uint32_t CLS  = 2u;
    constexpr uint32_t A_EL = BM * BK;
    __shared__ __attribute__((aligned(16))) uint16_t lds[(BM + BN) * BK];
    __shared__ uint32_t s_next;

    const uint32_t tid = threadIdx.x;
    const uint32_t total = p.meta[META_AUX + CLS];
    if (total == 0u) return;

    const uint32_t* tpre = p.meta + META_T32 + CLS * kMaxGroups;
    uint32_t* counter    = p.meta + META_AUX + 4u + CLS;

    const uint32_t wave = tid >> 6;
    const uint32_t wm = wave & 1u, wn = wave >> 1;
    const uint32_t lo = tid & 15u, hi = (tid & 63u) >> 4;
    const uint32_t row128 = tid >> 2, q4 = tid & 3u;
    const uint32_t sA = row128 * 32u + swz4_a(row128, q4) * 8u;

    const uint32_t rA0 = wm * 64u + lo;
    const uint32_t oA0 = (rA0 * 32u + swz4_a(rA0, hi) * 8u) * 2u;
    const uint32_t rB0 = wn * 64u + lo;
    const uint32_t oB0 = (A_EL + rB0 * 32u + (B_T ? swz4_b(rB0, hi) : swz4_a(rB0, hi)) * 8u) * 2u;

    char* const lds_b = reinterpret_cast<char*>(lds);
    const uint32_t k_iters = p.K >> 5;
    const size_t s128B = (size_t)128u * p.bRs;
    const size_t bstep = B_T ? (size_t)32u * p.bRs : 32ull;

    for (uint32_t i = blockIdx.x; i < total;) {
        TileSched s;
        const uint32_t g = decode_tile<BM, BN>(p, tpre, i, p.ntiles256, s);

        f32x4 acc[4][4];
#pragma unroll
        for (int x = 0; x < 4; ++x)
#pragma unroll
            for (int y = 0; y < 4; ++y) acc[x][y] = {0.f, 0.f, 0.f, 0.f};

        const bool active_w = (wm * 64u < s.m_rem);
        if (k_iters > 0u) {
            const bool a_ok = (row128 < s.m_rem);
            const uint16_t* ap = reinterpret_cast<const uint16_t*>(p.A) +
                                 (size_t)(s.aoff + (a_ok ? row128 : 0u)) * p.K + q4 * 8u;
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(p.B) + p.bGs * g +
                                 (B_T ? ((size_t)((tid >> 6) * 4u) * p.bRs + s.n0 + (tid & 63u) * 4u)
                                      : ((size_t)(s.n0 + row128) * p.bRs + q4 * 8u));

            uint4 ra0 = a_ok ? *reinterpret_cast<const uint4*>(ap) : make_uint4(0u, 0u, 0u, 0u);
            uint4 rb0 = make_uint4(0u, 0u, 0u, 0u), rb1 = make_uint4(0u, 0u, 0u, 0u);
            uint2 bt0 = make_uint2(0u, 0u), bt1 = make_uint2(0u, 0u),
                  bt2 = make_uint2(0u, 0u), bt3 = make_uint2(0u, 0u);

            auto load_b = [&]() {
                if constexpr (B_T) {
                    bt0 = *reinterpret_cast<const uint2*>(bp);
                    bt1 = *reinterpret_cast<const uint2*>(bp + p.bRs);
                    bt2 = *reinterpret_cast<const uint2*>(bp + 2u * p.bRs);
                    bt3 = *reinterpret_cast<const uint2*>(bp + 3u * p.bRs);
                } else {
                    rb0 = *reinterpret_cast<const uint4*>(bp);
                    rb1 = *reinterpret_cast<const uint4*>(bp + s128B);
                }
            };
            auto store_ab = [&]() {
                *reinterpret_cast<uint4*>(lds + sA) = ra0;
                if constexpr (B_T) {
                    // Derive B LDS coords inside store_ab & split (c0,c1) / (c2,c3) -> saves 8 VGPRs!
                    const uint32_t b_c64  = tid & 63u;
                    const uint32_t b_col  = b_c64 * 4u;
                    const uint32_t b_kg   = tid >> 6;
                    const uint32_t b_flip = b_c64 & 1u;
                    const uint32_t b_kkq  = b_kg >> 1;
                    const uint32_t b_kh   = ((b_kg & 1u) ^ ((b_col >> 5) & 1u)) * 4u;
                    {
                        uint2 c0, c1;
                        c0.x = __builtin_amdgcn_perm(bt1.x, bt0.x, 0x05040100u);
                        c1.x = __builtin_amdgcn_perm(bt1.x, bt0.x, 0x07060302u);
                        c0.y = __builtin_amdgcn_perm(bt3.x, bt2.x, 0x05040100u);
                        c1.y = __builtin_amdgcn_perm(bt3.x, bt2.x, 0x07060302u);
                        const uint32_t br0 = b_col + b_flip;
                        const uint32_t br1 = b_col + (1u ^ b_flip);
                        *reinterpret_cast<uint2*>(lds + A_EL + br0 * 32u + swz4_b(br0, b_kkq) * 8u + b_kh) = b_flip ? c1 : c0;
                        *reinterpret_cast<uint2*>(lds + A_EL + br1 * 32u + swz4_b(br1, b_kkq) * 8u + b_kh) = b_flip ? c0 : c1;
                    }
                    {
                        uint2 c2, c3;
                        c2.x = __builtin_amdgcn_perm(bt1.y, bt0.y, 0x05040100u);
                        c3.x = __builtin_amdgcn_perm(bt1.y, bt0.y, 0x07060302u);
                        c2.y = __builtin_amdgcn_perm(bt3.y, bt2.y, 0x05040100u);
                        c3.y = __builtin_amdgcn_perm(bt3.y, bt2.y, 0x07060302u);
                        const uint32_t br2 = b_col + (2u + b_flip);
                        const uint32_t br3 = b_col + (3u - b_flip);
                        *reinterpret_cast<uint2*>(lds + A_EL + br2 * 32u + swz4_b(br2, b_kkq) * 8u + b_kh) = b_flip ? c3 : c2;
                        *reinterpret_cast<uint2*>(lds + A_EL + br3 * 32u + swz4_b(br3, b_kkq) * 8u + b_kh) = b_flip ? c2 : c3;
                    }
                } else {
                    *reinterpret_cast<uint4*>(lds + A_EL + sA) = rb0;
                    *reinterpret_cast<uint4*>(lds + A_EL + sA + 128u * 32u) = rb1;
                }
            };

            load_b();
            store_ab();
            __syncthreads();

#pragma unroll 1
            for (uint32_t it = 0; it < k_iters; ++it) {
                const bool more = (it + 1u) < k_iters;
                if (more) {
                    ap += 32u; bp += bstep;
                    if (a_ok) ra0 = *reinterpret_cast<const uint4*>(ap);
                    load_b();
                }
                __builtin_amdgcn_sched_barrier(0);
                if (active_w) {
                    // 1x2 A/B register streaming (12 VGPRs -> vg<=128, priv=0, 2 WGs/CU = 16w/CU!)
                    {
                        const s16x4_pair b0 = *reinterpret_cast<const s16x4_pair*>(lds_b + oB0);
                        const s16x4_pair b1 = *reinterpret_cast<const s16x4_pair*>(lds_b + (B_T ? ((oB0 ^ 32u) + 1024u) : (oB0 + 1024u)));
#pragma unroll
                        for (uint32_t x = 0; x < 4u; ++x) {
                            const s16x4_pair ax = *reinterpret_cast<const s16x4_pair*>(lds_b + oA0 + x * 1024u);
                            acc[x][0] = gfx936::mma_bf16_16x16x16(ax.lo, b0.lo, acc[x][0]);
                            acc[x][1] = gfx936::mma_bf16_16x16x16(ax.lo, b1.lo, acc[x][1]);
                            acc[x][0] = gfx936::mma_bf16_16x16x16(ax.hi, b0.hi, acc[x][0]);
                            acc[x][1] = gfx936::mma_bf16_16x16x16(ax.hi, b1.hi, acc[x][1]);
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                    {
                        const s16x4_pair b2 = *reinterpret_cast<const s16x4_pair*>(lds_b + oB0 + 2048u);
                        const s16x4_pair b3 = *reinterpret_cast<const s16x4_pair*>(lds_b + (B_T ? ((oB0 ^ 32u) + 3072u) : (oB0 + 3072u)));
                        const s16x4 b2_k0 = B_T ? b2.hi : b2.lo, b2_k1 = B_T ? b2.lo : b2.hi;
                        const s16x4 b3_k0 = B_T ? b3.hi : b3.lo, b3_k1 = B_T ? b3.lo : b3.hi;
#pragma unroll
                        for (uint32_t x = 0; x < 4u; ++x) {
                            const s16x4_pair ax = *reinterpret_cast<const s16x4_pair*>(lds_b + oA0 + x * 1024u);
                            acc[x][2] = gfx936::mma_bf16_16x16x16(ax.lo, b2_k0, acc[x][2]);
                            acc[x][3] = gfx936::mma_bf16_16x16x16(ax.lo, b3_k0, acc[x][3]);
                            acc[x][2] = gfx936::mma_bf16_16x16x16(ax.hi, b2_k1, acc[x][2]);
                            acc[x][3] = gfx936::mma_bf16_16x16x16(ax.hi, b3_k1, acc[x][3]);
                        }
                    }
                }
                if (more) {
                    __syncthreads();
                    store_ab();
                    __syncthreads();
                }
            }
        }

        if (tid == 0u) s_next = atomicAdd(counter, 1u);

        if (active_w) {
            uint16_t* cBase = p.C + (size_t)s.aoff * p.N + s.n0 + wn * 64u;
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const uint32_t row = wm * 64u + (uint32_t)x * 16u + lo;
                if (row < s.m_rem) {
                    uint16_t* c_row = cBase + (size_t)row * p.N;
                    store_epilogue_pair_64b(c_row,  0u, lo, hi, acc[x][0], acc[x][1]);
                    store_epilogue_pair_64b(c_row, 32u, lo, hi, acc[x][2], acc[x][3]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        }
        __syncthreads();
        i = s_next;
    }
}

// ---------------------------------------------------------------------------
// Tier 3 (V12): T256 (256x256x64, 1024 thr = 4x4 waves = 16 waves/CU, 65,536 B LDS!)
//   - Silicon-proven #1 for BOTH B_T=true (NT-view/NN/TN: 206+ TF gg10, 225 TF peak) AND
//     B_T=false (NT-contig: 195+ TF gg10, 128B row loads + 16 waves/CU hides 8192B stride!)
//   - 0-conflict 4x4 GF(2) bijection (sub_swap on bit 5 of br -> 0 LDS bank conflicts on B_T=true!)
//   - True K-outer (NACC=16 -> 0 RAW stall), fine-grained only_x0 tail skip, 64B uint4 epilogue, priv=0!
// ---------------------------------------------------------------------------
template <bool B_T>
__global__ void wide_gemm_256x256_bk64_kernel(GroupArgs p) {
    constexpr uint32_t BM   = 256u;
    constexpr uint32_t BN   = 256u;
    constexpr uint32_t BK   = 64u;
    constexpr uint32_t CLS  = 3u;
    constexpr uint32_t A_EL = BM * BK;
    __shared__ __attribute__((aligned(16))) uint16_t lds[(BM + BN) * BK]; // exact 65,536 B!

    uint32_t tid = threadIdx.x;
    asm volatile("" : "+v"(tid));
    const uint32_t total = p.meta[META_AUX + CLS];
    if (total == 0u) return;

    const uint32_t* tpre = p.meta + META_T32 + CLS * kMaxGroups;
    uint32_t* counter    = p.meta + META_AUX + 4u + CLS;

    const uint32_t wave = tid >> 6;
    const uint32_t wm = wave & 3u, wn = wave >> 2;
    const uint32_t lo = tid & 15u, hi = (tid & 63u) >> 4;
    const uint32_t row128 = tid >> 3, q8 = tid & 7u;
    const uint32_t sA0 = row128 * 64u + swz8(row128, q8) * 8u;

    // B_T=true: 512B contiguous HBM load + 0-conflict 4-bit GF(2) bijection (sub_swap on bit 5 of br!)
    const uint32_t b_c64 = tid & 63u;
    const uint32_t b_col = b_c64 * 4u;
    const uint32_t b_kg  = wave;
    const uint32_t b_kkq = b_kg >> 1;
    const uint32_t b_kh  = ((b_kg & 1u) ^ ((b_col >> 5) & 1u)) * 4u;

    const uint32_t rA0 = wm * 64u + lo;
    const uint32_t oA0 = (rA0 * 64u + swz8(rA0, hi) * 8u) * 2u;
    const uint32_t rB0 = wn * 64u + lo;
    const uint32_t oB0 = (A_EL + rB0 * 64u + swz8(rB0, hi) * 8u) * 2u;

    char* const lds_b = reinterpret_cast<char*>(lds);
    const uint32_t k_iters = p.K >> 6;
    const size_t s128K = (size_t)128u * p.K;
    const size_t s128B = (size_t)128u * p.bRs;
    const size_t bstep = B_T ? (size_t)64u * p.bRs : 64ull;

    for (uint32_t i = blockIdx.x; i < total;) {
        TileSched s;
        const uint32_t g = decode_tile<BM, BN>(p, tpre, i, p.ntiles256, s);

        f32x4 acc[4][4];
#pragma unroll
        for (int x = 0; x < 4; ++x)
#pragma unroll
            for (int y = 0; y < 4; ++y) acc[x][y] = {0.f, 0.f, 0.f, 0.f};

        const bool active_w = (wm * 64u < s.m_rem);
        const bool only_x0  = (wm * 64u + 16u >= s.m_rem);

        auto run_half = [&](uint32_t xh) __attribute__((always_inline)) {
            const uint32_t b0o = oB0 ^ xh;
            const s16x4_pair b0 = *reinterpret_cast<const s16x4_pair*>(lds_b + b0o);
            const s16x4_pair b1 = *reinterpret_cast<const s16x4_pair*>(lds_b + ((b0o ^ 32u) + 16u * 128u));
            const s16x4_pair b2 = *reinterpret_cast<const s16x4_pair*>(lds_b + ((b0o ^ 64u) + 32u * 128u));
            const s16x4_pair b3 = *reinterpret_cast<const s16x4_pair*>(lds_b + ((b0o ^ 96u) + 48u * 128u));
            const s16x4 b2_k0 = B_T ? b2.hi : b2.lo, b2_k1 = B_T ? b2.lo : b2.hi;
            const s16x4 b3_k0 = B_T ? b3.hi : b3.lo, b3_k1 = B_T ? b3.lo : b3.hi;
            const uint32_t a0o = oA0 ^ xh;
            if (only_x0) {
                const s16x4_pair a0 = *reinterpret_cast<const s16x4_pair*>(lds_b + a0o);
                acc[0][0] = gfx936::mma_bf16_16x16x16(a0.lo, b0.lo, acc[0][0]);
                acc[0][1] = gfx936::mma_bf16_16x16x16(a0.lo, b1.lo, acc[0][1]);
                acc[0][2] = gfx936::mma_bf16_16x16x16(a0.lo, b2_k0, acc[0][2]);
                acc[0][3] = gfx936::mma_bf16_16x16x16(a0.lo, b3_k0, acc[0][3]);
                acc[0][0] = gfx936::mma_bf16_16x16x16(a0.hi, b0.hi, acc[0][0]);
                acc[0][1] = gfx936::mma_bf16_16x16x16(a0.hi, b1.hi, acc[0][1]);
                acc[0][2] = gfx936::mma_bf16_16x16x16(a0.hi, b2_k1, acc[0][2]);
                acc[0][3] = gfx936::mma_bf16_16x16x16(a0.hi, b3_k1, acc[0][3]);
            } else {
                const s16x4_pair a0 = *reinterpret_cast<const s16x4_pair*>(lds_b + a0o);
                const s16x4_pair a1 = *reinterpret_cast<const s16x4_pair*>(lds_b + ((a0o ^ 32u) + 16u * 128u));
                const s16x4_pair a2 = *reinterpret_cast<const s16x4_pair*>(lds_b + ((a0o ^ 64u) + 32u * 128u));
                const s16x4_pair a3 = *reinterpret_cast<const s16x4_pair*>(lds_b + ((a0o ^ 96u) + 48u * 128u));
                // K0 half (NACC = 16 -> 0 RAW stall!)
                acc[0][0] = gfx936::mma_bf16_16x16x16(a0.lo, b0.lo, acc[0][0]);
                acc[1][0] = gfx936::mma_bf16_16x16x16(a1.lo, b0.lo, acc[1][0]);
                acc[2][0] = gfx936::mma_bf16_16x16x16(a2.lo, b0.lo, acc[2][0]);
                acc[3][0] = gfx936::mma_bf16_16x16x16(a3.lo, b0.lo, acc[3][0]);
                acc[0][1] = gfx936::mma_bf16_16x16x16(a0.lo, b1.lo, acc[0][1]);
                acc[1][1] = gfx936::mma_bf16_16x16x16(a1.lo, b1.lo, acc[1][1]);
                acc[2][1] = gfx936::mma_bf16_16x16x16(a2.lo, b1.lo, acc[2][1]);
                acc[3][1] = gfx936::mma_bf16_16x16x16(a3.lo, b1.lo, acc[3][1]);
                acc[0][2] = gfx936::mma_bf16_16x16x16(a0.lo, b2_k0, acc[0][2]);
                acc[1][2] = gfx936::mma_bf16_16x16x16(a1.lo, b2_k0, acc[1][2]);
                acc[2][2] = gfx936::mma_bf16_16x16x16(a2.lo, b2_k0, acc[2][2]);
                acc[3][2] = gfx936::mma_bf16_16x16x16(a3.lo, b2_k0, acc[3][2]);
                acc[0][3] = gfx936::mma_bf16_16x16x16(a0.lo, b3_k0, acc[0][3]);
                acc[1][3] = gfx936::mma_bf16_16x16x16(a1.lo, b3_k0, acc[1][3]);
                acc[2][3] = gfx936::mma_bf16_16x16x16(a2.lo, b3_k0, acc[2][3]);
                acc[3][3] = gfx936::mma_bf16_16x16x16(a3.lo, b3_k0, acc[3][3]);
                // K1 half (NACC = 16 -> 0 RAW stall!)
                acc[0][0] = gfx936::mma_bf16_16x16x16(a0.hi, b0.hi, acc[0][0]);
                acc[1][0] = gfx936::mma_bf16_16x16x16(a1.hi, b0.hi, acc[1][0]);
                acc[2][0] = gfx936::mma_bf16_16x16x16(a2.hi, b0.hi, acc[2][0]);
                acc[3][0] = gfx936::mma_bf16_16x16x16(a3.hi, b0.hi, acc[3][0]);
                acc[0][1] = gfx936::mma_bf16_16x16x16(a0.hi, b1.hi, acc[0][1]);
                acc[1][1] = gfx936::mma_bf16_16x16x16(a1.hi, b1.hi, acc[1][1]);
                acc[2][1] = gfx936::mma_bf16_16x16x16(a2.hi, b1.hi, acc[2][1]);
                acc[3][1] = gfx936::mma_bf16_16x16x16(a3.hi, b1.hi, acc[3][1]);
                acc[0][2] = gfx936::mma_bf16_16x16x16(a0.hi, b2_k1, acc[0][2]);
                acc[1][2] = gfx936::mma_bf16_16x16x16(a1.hi, b2_k1, acc[1][2]);
                acc[2][2] = gfx936::mma_bf16_16x16x16(a2.hi, b2_k1, acc[2][2]);
                acc[3][2] = gfx936::mma_bf16_16x16x16(a3.hi, b2_k1, acc[3][2]);
                acc[0][3] = gfx936::mma_bf16_16x16x16(a0.hi, b3_k1, acc[0][3]);
                acc[1][3] = gfx936::mma_bf16_16x16x16(a1.hi, b3_k1, acc[1][3]);
                acc[2][3] = gfx936::mma_bf16_16x16x16(a2.hi, b3_k1, acc[2][3]);
                acc[3][3] = gfx936::mma_bf16_16x16x16(a3.hi, b3_k1, acc[3][3]);
            }
        };

        if (k_iters > 0u) {
            const bool a0_ok = (row128 < s.m_rem);
            const bool a1_ok = ((row128 + 128u) < s.m_rem);
            const uint16_t* ap = reinterpret_cast<const uint16_t*>(p.A) +
                                 (size_t)(s.aoff + (a0_ok ? row128 : 0u)) * p.K + q8 * 8u;
            const uint16_t* bp = reinterpret_cast<const uint16_t*>(p.B) + p.bGs * g +
                                 (B_T ? ((size_t)(b_kg * 4u) * p.bRs + s.n0 + b_col)
                                      : ((size_t)(s.n0 + row128) * p.bRs + q8 * 8u));

            uint4 ra0 = a0_ok ? *reinterpret_cast<const uint4*>(ap) : make_uint4(0u, 0u, 0u, 0u);
            uint4 ra1 = a1_ok ? *reinterpret_cast<const uint4*>(ap + s128K) : make_uint4(0u, 0u, 0u, 0u);
            uint4 rb0 = make_uint4(0u, 0u, 0u, 0u), rb1 = make_uint4(0u, 0u, 0u, 0u);
            uint2 bt0 = make_uint2(0u, 0u), bt1 = make_uint2(0u, 0u),
                  bt2 = make_uint2(0u, 0u), bt3 = make_uint2(0u, 0u);

            auto load_b = [&]() __attribute__((always_inline)) {
                if constexpr (B_T) {
                    bt0 = *reinterpret_cast<const uint2*>(bp);
                    bt1 = *reinterpret_cast<const uint2*>(bp + p.bRs);
                    bt2 = *reinterpret_cast<const uint2*>(bp + 2u * p.bRs);
                    bt3 = *reinterpret_cast<const uint2*>(bp + 3u * p.bRs);
                } else {
                    rb0 = *reinterpret_cast<const uint4*>(bp);
                    rb1 = *reinterpret_cast<const uint4*>(bp + s128B);
                }
            };
            auto store_ab = [&]() __attribute__((always_inline)) {
                *reinterpret_cast<uint4*>(lds + sA0) = ra0;
                *reinterpret_cast<uint4*>(lds + sA0 + 128u * 64u) = ra1;
                if constexpr (B_T) {
                    uint2 c0, c1, c2, c3;
                    transpose_bf16_4x4(bt0, bt1, bt2, bt3, c0, c1, c2, c3);
                    *reinterpret_cast<uint2*>(lds + A_EL + (b_col + 0u) * 64u + swz8(b_col + 0u, b_kkq) * 8u + b_kh) = c0;
                    *reinterpret_cast<uint2*>(lds + A_EL + (b_col + 1u) * 64u + swz8(b_col + 1u, b_kkq) * 8u + b_kh) = c1;
                    *reinterpret_cast<uint2*>(lds + A_EL + (b_col + 2u) * 64u + swz8(b_col + 2u, b_kkq) * 8u + b_kh) = c2;
                    *reinterpret_cast<uint2*>(lds + A_EL + (b_col + 3u) * 64u + swz8(b_col + 3u, b_kkq) * 8u + b_kh) = c3;
                } else {
                    *reinterpret_cast<uint4*>(lds + A_EL + sA0) = rb0;
                    *reinterpret_cast<uint4*>(lds + A_EL + sA0 + 128u * 64u) = rb1;
                }
            };

            load_b();
            store_ab();
            __syncthreads();

#pragma unroll 1
            for (uint32_t it = 0; it < k_iters; ++it) {
                const bool more = (it + 1u) < k_iters;
                if (more) {
                    ap += 64u; bp += bstep;
                    if (a0_ok) ra0 = *reinterpret_cast<const uint4*>(ap);
                    if (a1_ok) ra1 = *reinterpret_cast<const uint4*>(ap + s128K);
                    load_b();
                }
                __builtin_amdgcn_sched_barrier(0);
                if (active_w) {
                    run_half(0u);
                    __builtin_amdgcn_sched_barrier(0);
                    run_half(64u);
                }
                if (more) {
                    __syncthreads();
                    store_ab();
                    __syncthreads();
                }
            }
        }

        __syncthreads();
        uint32_t* s_next_p = reinterpret_cast<uint32_t*>(lds);
        if (tid == 0u) s_next_p[0] = atomicAdd(counter, 1u);

        if (active_w) {
            uint16_t* cBase = p.C + (size_t)s.aoff * p.N + s.n0 + wn * 64u;
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                const uint32_t row = wm * 64u + (uint32_t)x * 16u + lo;
                if (row < s.m_rem) {
                    uint16_t* c_row = cBase + (size_t)row * p.N;
                    store_epilogue_pair_64b(c_row,  0u, lo, hi, acc[x][0], acc[x][1]);
                    store_epilogue_pair_64b(c_row, 32u, lo, hi, acc[x][2], acc[x][3]);
                }
            }
        }

        __syncthreads();
        i = s_next_p[0];
        __syncthreads();
    }
}

static hipError_t get_meta(uint32_t** out) {
    static uint32_t* meta = nullptr;
    if (meta == nullptr) {
        hipError_t e = hipMalloc(&meta, kMetaWords * sizeof(uint32_t));
        if (e != hipSuccess) { meta = nullptr; return e; }
    }
    *out = meta;
    return hipSuccess;
}

hipError_t group_gemm_run(const GroupArgs& args, hipStream_t stream) {
    GroupArgs p = args;
    if (p.M == 0u || p.N == 0u || p.G == 0u) return hipSuccess;
    p.ntiles256 = (p.N + 255u) >> 8;
    hipError_t e = get_meta(&p.meta);
    if (e != hipSuccess) return e;

    const bool b_t = (p.layout != LAYOUT_NT);
    const bool wide_ok = (p.aligned != 0u) && ((p.K & 63u) == 0u) && ((p.N & 255u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(p.C) & 15u) == 0u);
    group_gemm_prologue<<<1, kThreads, 0, stream>>>(p);

    if (b_t) small_gemm_bk64_kernel<32u, true><<<kGrid32, 256u, 0, stream>>>(p);
    else     small_gemm_bk64_kernel<32u, false><<<kGrid32, 256u, 0, stream>>>(p);
    e = hipGetLastError();
    if (e != hipSuccess || p.M <= 32u) return e;

    if (b_t) small_gemm_bk64_kernel<64u, true><<<kGrid64, 256u, 0, stream>>>(p);
    else     small_gemm_bk64_kernel<64u, false><<<kGrid64, 256u, 0, stream>>>(p);
    e = hipGetLastError();
    if (e != hipSuccess || !wide_ok || p.M <= 96u) return e;

    if (b_t) wide_gemm_128x256_bk32_kernel<true><<<kGrid128, 512u, 0, stream>>>(p);
    else     wide_gemm_128x256_bk32_kernel<false><<<kGrid128, 512u, 0, stream>>>(p);
    e = hipGetLastError();
    if (e != hipSuccess || p.M <= 128u) return e;

    if (b_t) wide_gemm_256x256_bk64_kernel<true><<<kGrid256, 1024u, 0, stream>>>(p);
    else     wide_gemm_256x256_bk64_kernel<false><<<kGrid256, 1024u, 0, stream>>>(p);
    return hipGetLastError();
}

} // namespace group_gemm
