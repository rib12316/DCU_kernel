// group_gemm_kernels.hip -- Phase 2 (V9): self-developed Group-GEMM on Hygon DCU BW1000 (gfx936).
//
// C[sumM, N] bf16, per group g:  C_g[M_i, N] = A_g[M_i, K] @ B_g[K, N]
//   NT: A[sumM, K] row-major, B[G, N, K] (K inner, K-contiguous tile)      -> B_T = false
//   NN / TN: B[G, K, N] (N inner; also the NT view of a [G, K, N] tensor)  -> B_T = true
//   TN: A[K, sumM] strides (1, K) is the same memory as A[sumM, K] row-major.
//
// Everything is built on the native v_mmac_f32_16x16x16_bf16 (common/mma_gfx936.hpp).
// Zero vendor BLAS (rocBLAS / hipBLASLt / MIOpen), zero CPU-GPU sync, zero workspace.
//
// Five kernels per call (all on caller's HIP stream, unused classes exit in ~2 us):
//   1) group_gemm_prologue (1 block, 256 thr): builds device prefix tables + atomic counters.
//   2) Kernel_32x128x32   (0 < M_i <= 32):   256 thr (2x2 waves), BK=32, 23 KB LDS, 3 WGs/CU.
//   3) Kernel_64x128x32   (32 < M_i <= 96):  256 thr (2x2 waves), BK=32, 27 KB LDS, 2 WGs/CU.
//   4) Kernel_128x256x64  (96 < M_i <= 192): 512 thr (2x4 waves), BK=64 (128 B/row coalesced),
//      XOR-swizzled 49 KB LDS, K-interleaved ds_read_b128 (both kk halves in 1 instruction), scr=0.
//   5) Kernel_256x256x64  (M_i > 192):       512 thr (4x2 waves, 4x8 MMAC = 128 acc VGPRs),
//      BK=64 (128 B/row eliminates power-of-2 K L1 set thrashing), XOR-swizzled 65,536 B LDS,
//      K-interleaved ds_read_b128 + B ping-pong, scr=0, 165-176+ TFLOPS.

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

constexpr uint32_t kSmallM  = 32;    // 0 < M_i <= 32    -> T32  (32x128x32)
constexpr uint32_t kMidM    = 96;    // 32 < M_i <= 96   -> T64  (64x128x32)
constexpr uint32_t kWideM   = 192;   // 96 < M_i <= 192  -> T128 (128x256x64); M_i > 192 -> T256 (256x256x64)
constexpr uint32_t kThreads = 256;
constexpr uint32_t kMSuper  = 8;     // M-tiles per 8-wide N super-block (L2 reuse)

// Fixed device scratch (kMetaWords uint32_t) written by the prologue.
constexpr uint32_t META_M_OFF = 0;                // inclusive prefix of M_i
constexpr uint32_t META_T32   = kMaxGroups;       // inclusive prefix of T32 tile ids
constexpr uint32_t META_T64   = 2 * kMaxGroups;   // inclusive prefix of T64 tile ids
constexpr uint32_t META_T128  = 3 * kMaxGroups;   // inclusive prefix of T128 tile ids
constexpr uint32_t META_T256  = 4 * kMaxGroups;   // inclusive prefix of T256 tile ids
constexpr uint32_t META_AUX   = 5 * kMaxGroups;   // total[0..3], counter[4..7]
constexpr uint32_t kMetaWords = META_AUX + 8;

// Persistent grid sizes on 80-CU BW1000.
constexpr uint32_t kGrid32  = 240u;  // 3 WGs/CU
constexpr uint32_t kGrid64  = 160u;  // 2 WGs/CU
constexpr uint32_t kGrid128 = 80u;   // 1 WG/CU (512 thr = 2 waves/SIMD)
constexpr uint32_t kGrid256 = 80u;   // 1 WG/CU (512 thr = 2 waves/SIMD)

// ---------------------------------------------------------------------------
// Small/mid tiles: 32x128x32 and 64x128x32 (256 threads = 2x2 waves, BK=32)
// ---------------------------------------------------------------------------
template <int BM_, int MINB_, bool B_T_>
struct SmallTile {
    static constexpr uint32_t BN   = 128;
    static constexpr uint32_t BM   = BM_;
    static constexpr int MTK       = BM_ / 32;
    static constexpr int MINB      = MINB_;
    static constexpr bool B_T      = B_T_;
    static constexpr uint32_t GRID = (BM_ == 32) ? kGrid32 : kGrid64;
    static constexpr uint32_t CLS  = (BM_ == 32) ? 0u : 1u;
    template <bool B> using Type   = SmallTile<BM_, MINB_, B>;
    static constexpr uint32_t NT   = 256;
    static constexpr uint32_t NTN  = 4;
    static constexpr uint32_t AP   = 36;
    static constexpr uint32_t BP   = B_T ? 136u : 36u;
    static constexpr uint32_t A_STAGE = BM * AP;
    static constexpr uint32_t B_STAGE = (B_T ? 32u : 128u) * BP;
    static constexpr uint32_t STAGE   = A_STAGE + B_STAGE;
    static constexpr uint32_t LDS_BYTES = 2u * STAGE * 2u;

    static_assert(MTK * 16 * 2 == BM_, "waves along M must tile BM");
    static_assert(LDS_BYTES * MINB <= 65536, "LDS budget exceeded");
    static_assert((STAGE * 2u) % 16u == 0u && (A_STAGE * 2u) % 16u == 0u, "16B aligned stages");
};
using T32  = SmallTile<32, 2, false>;
using T32T = SmallTile<32, 2, true>;
using T64  = SmallTile<64, 2, false>;
using T64T = SmallTile<64, 2, true>;

// ---------------------------------------------------------------------------
// Wide BK=64 tiles: 128x256x64 and 256x256x64 (512 threads, single-buffered XOR-swizzled LDS)
// ---------------------------------------------------------------------------
template <uint32_t BM_, uint32_t WM_CNT_, uint32_t WN_CNT_, bool B_T_>
struct WideTile64 {
    static constexpr uint32_t BM     = BM_;
    static constexpr uint32_t BN     = 256;
    static constexpr uint32_t BK     = 64;
    static constexpr uint32_t WM_CNT = WM_CNT_;
    static constexpr uint32_t WN_CNT = WN_CNT_;
    static constexpr uint32_t MTK    = BM_ / (WM_CNT_ * 16u);   // 4 for both T128 and T256
    static constexpr uint32_t NTN    = BN  / (WN_CNT_ * 16u);   // 4 for T128, 8 for T256
    static constexpr uint32_t NA     = BM_ / 64u;               // 2 for T128, 4 for T256
    static constexpr uint32_t NB     = 4u;                      // 256/64 = 4 (or 64/16 = 4 for B_T)
    static constexpr bool B_T        = B_T_;
    static constexpr uint32_t NT     = 512;
    static constexpr uint32_t GRID   = (BM_ == 128u) ? kGrid128 : kGrid256;
    static constexpr uint32_t CLS    = (BM_ == 128u) ? 2u : 3u;
    template <bool B> using Type     = WideTile64<BM_, WM_CNT_, WN_CNT_, B>;
    static constexpr uint32_t A_ST   = BM_ * 64u;               // 8192 or 16384 bf16
    static constexpr uint32_t B_ST   = BN  * 64u;               // 16384 bf16 (32,768 B)
    static constexpr uint32_t LDS_EL = A_ST + B_ST;             // 49,152 B or 65,536 B!

    static_assert(WM_CNT_ * WN_CNT_ == 8u, "512 threads = 8 waves");
    static_assert(MTK == 4u, "MTK must be 4");
    static_assert(LDS_EL * 2u <= 65536u, "LDS <= 64 KB");
};
using T128  = WideTile64<128, 2, 4, false>;
using T128T = WideTile64<128, 2, 4, true>;
using T256  = WideTile64<256, 4, 2, false>;
using T256T = WideTile64<256, 4, 2, true>;

__device__ __forceinline__ uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
__device__ __forceinline__ uint32_t swz8(uint32_t r, uint32_t q8)   { return q8 ^ (r & 7u); }
__device__ __forceinline__ uint32_t swz32(uint32_t k, uint32_t q32) { return q32 ^ (k & 31u); }

// Safe 8-bf16 global load with arbitrary row/col/alignment bounds, zero stack array.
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

// ---------------------------------------------------------------------------
// Tile scheduling (shared across all 4 kernel classes)
// ---------------------------------------------------------------------------
struct TileSched {
    uint32_t aoff;
    uint32_t n0;
    uint32_t m_rem;
};

// Exact binary-remainder M-tile decomposition of any group size `m >= 0`:
//   [0, n256*256)          -> T256 (full 256-row fast tiles, LAYOUT_NT only)
//   [off128, +n128*128)    -> T128 (full 128-row fast tiles)
//   [off64,  +n64*64)      -> T64  (33..64, 65..96[first 64], 97..127[2 tiles])
//   [off32,  +n32*32)      -> T32  (1..32 or 65..96[tail 1..32])
// Eliminates almost-empty 1..2 row wide tiles on skewed groups (gg12/gg13/gg14/zipf)!
struct MDecomp {
    uint32_t n256, n128, n64, n32;
    uint32_t off256, off128, off64, off32;
};

__device__ __forceinline__ MDecomp decomp_m(uint32_t m, bool use256) {
    MDecomp d{};
    d.n256 = use256 ? (m >> 8) : 0u;
    uint32_t r = m - d.n256 * 256u;
    d.n128 = r >> 7;
    r -= d.n128 * 128u;   // 0..127
    if (r == 0u) {
        d.n64 = 0u; d.n32 = 0u;
    } else if (r <= 32u) {
        d.n64 = 0u; d.n32 = 1u;
    } else if (r <= 64u) {
        d.n64 = 1u; d.n32 = 0u;
    } else if (r <= 96u) {
        d.n64 = 1u; d.n32 = 1u;
    } else {
        d.n64 = 2u; d.n32 = 0u;
    }
    d.off256 = 0u;
    d.off128 = d.n256 * 256u;
    d.off64  = d.off128 + d.n128 * 128u;
    d.off32  = d.off64  + d.n64  * 64u;
    return d;
}

template <uint32_t BM>
__device__ __forceinline__ uint32_t group_mtiles(uint32_t m, bool use256) {
    const MDecomp d = decomp_m(m, use256);
    if constexpr (BM == 32u)  return d.n32;
    if constexpr (BM == 64u)  return d.n64;
    if constexpr (BM == 128u) return d.n128;
    return d.n256;
}

template <uint32_t BM>
__device__ __forceinline__ uint32_t group_moff_local(const MDecomp& d) {
    if constexpr (BM == 32u)  return d.off32;
    if constexpr (BM == 64u)  return d.off64;
    if constexpr (BM == 128u) return d.off128;
    return d.off256;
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
    const MDecomp d = decomp_m(m_len, p.layout == LAYOUT_NT);
    const uint32_t mtiles = (BM == 32u) ? d.n32 : ((BM == 64u) ? d.n64 : ((BM == 128u) ? d.n128 : d.n256));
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
    const uint32_t local_row = group_moff_local<BM>(d) + mt * BM;
    s.aoff  = m_off + local_row;
    s.n0    = nt * BN;
    s.m_rem = umin(BM, m_len - local_row);
    return g;
}

// ---------------------------------------------------------------------------
// Prologue: 1 block builds 5 inclusive prefix tables (M_off, T32, T64, T128, T256)
// and initializes total[0..3] + counter[0..3] in p.meta.
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads) group_gemm_prologue(GroupArgs p) {
    __shared__ uint32_t a[5 * kMaxGroups];
    __shared__ uint32_t b[5 * kMaxGroups];
    uint32_t* src = a;
    uint32_t* dst = b;
    const uint32_t tid = threadIdx.x;

    for (uint32_t g = tid; g < kMaxGroups; g += kThreads) {
        uint32_t m = 0;
        if (g < p.G) {
            const int32_t v = p.useOffs ? (p.offs[g] - (g ? p.offs[g - 1] : 0)) : p.sizes[g];
            m = v > 0 ? (uint32_t)v : 0u;
        }
        const bool use256 = (p.layout == LAYOUT_NT);
        src[g]                  = m;
        src[kMaxGroups + g]     = group_mtiles<32u>(m, use256)  * p.ntiles;
        src[2 * kMaxGroups + g] = group_mtiles<64u>(m, use256)  * p.ntiles;
        src[3 * kMaxGroups + g] = group_mtiles<128u>(m, use256) * p.ntiles256;
        src[4 * kMaxGroups + g] = group_mtiles<256u>(m, use256) * p.ntiles256;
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
// Small/mid persistent kernel (T32 / T64, 256 threads, BK=32, scr=0)
// ---------------------------------------------------------------------------
template <typename TY>
__device__ __forceinline__ void small_load_edge(const GroupArgs& p,
                                                const __hip_bfloat16* __restrict__ aBase,
                                                const __hip_bfloat16* __restrict__ bBase,
                                                uint32_t n0, uint32_t m_rem, uint32_t n_val,
                                                uint32_t k0, uint16_t* __restrict__ stage) {
    const uint32_t tid = threadIdx.x, q = tid & 3u, c8 = q * 2u;
    const bool vec_ok = p.aligned != 0u;
    const uint16_t* a = reinterpret_cast<const uint16_t*>(aBase);
    const uint32_t row = tid >> 2;
    if (row < TY::BM) {
        const uint4 v = load8(a + row * (size_t)p.K + k0 + q * 8u, row < m_rem,
                              p.K - umin(p.K, k0 + q * 8u), vec_ok);
        uint2* s = reinterpret_cast<uint2*>(stage + row * TY::AP);
        s[c8] = make_uint2(v.x, v.y);
        s[c8 + 1u] = make_uint2(v.z, v.w);
    }
    const uint16_t* b = reinterpret_cast<const uint16_t*>(bBase);
#pragma unroll 1
    for (int r = 0; r < 2; ++r) {
        if constexpr (TY::B_T) {
            const uint32_t idx = tid + r * 256u;
            const uint32_t k = idx >> 4, n = (idx & 15u) * 8u;
            const uint4 v = load8(b + (size_t)(k0 + k) * p.bRs + n, k0 + k < p.K,
                                  p.N - umin(p.N, n0 + n), vec_ok);
            *reinterpret_cast<uint4*>(stage + TY::A_STAGE + k * TY::BP + n) = v;
        } else {
            const uint32_t brow = row + r * 64u, k = k0 + q * 8u;
            const uint4 v = load8(b + brow * (size_t)p.bRs + k, brow < n_val,
                                  p.K - umin(p.K, k), vec_ok);
            uint2* d = reinterpret_cast<uint2*>(stage + TY::A_STAGE + brow * TY::BP);
            d[c8] = make_uint2(v.x, v.y);
            d[c8 + 1u] = make_uint2(v.z, v.w);
        }
    }
}

template <typename TY>
__device__ __forceinline__ void small_store_stage(uint16_t* __restrict__ stage, const uint4& ra0,
                                                  const uint4& rb0, const uint4& rb1) {
    const uint32_t tid = threadIdx.x, q = tid & 3u, c8 = q * 2u, row = tid >> 2;
    if (row < TY::BM) {
        uint2* s = reinterpret_cast<uint2*>(stage + row * TY::AP);
        s[c8] = make_uint2(ra0.x, ra0.y);
        s[c8 + 1u] = make_uint2(ra0.z, ra0.w);
    }
    if constexpr (TY::B_T) {
        const uint32_t k = tid >> 4, col = (tid & 15u) * 8u;
        *reinterpret_cast<uint4*>(stage + TY::A_STAGE + k * TY::BP + col) = rb0;
        *reinterpret_cast<uint4*>(stage + TY::A_STAGE + (k + 16u) * TY::BP + col) = rb1;
    } else {
        uint2* d0 = reinterpret_cast<uint2*>(stage + TY::A_STAGE + row * TY::BP);
        d0[c8] = make_uint2(rb0.x, rb0.y);
        d0[c8 + 1u] = make_uint2(rb0.z, rb0.w);
        uint2* d1 = reinterpret_cast<uint2*>(stage + TY::A_STAGE + (row + 64u) * TY::BP);
        d1[c8] = make_uint2(rb1.x, rb1.y);
        d1[c8 + 1u] = make_uint2(rb1.z, rb1.w);
    }
}

template <typename TY>
__global__ void __launch_bounds__(TY::NT, TY::MINB) small_gemm_kernel(GroupArgs p) {
    constexpr bool B_T = TY::B_T;
    __shared__ __attribute__((aligned(16))) uint16_t lds[2 * TY::STAGE];

    const uint32_t tid = threadIdx.x, wave = tid >> 6;
    const uint32_t wm = wave & 1u, wn = wave >> 1;
    const uint32_t l_lo = tid & 15u, l_hi = (tid & 63u) >> 4;

    const uint32_t total = p.meta[META_AUX + TY::CLS];
    if (total == 0u) return;
    const uint32_t* tpre = p.meta + META_T32 + TY::CLS * kMaxGroups;
    uint32_t* counter = p.meta + META_AUX + 4u + TY::CLS;

    for (uint32_t i = blockIdx.x; i < total;) {
        TileSched s;
        const uint32_t g = decode_tile<TY::BM, TY::BN>(p, tpre, i, p.ntiles, s);
        const __hip_bfloat16* aBase = p.A + (size_t)s.aoff * p.K;
        const __hip_bfloat16* bBase = p.B + p.bGs * g + (B_T ? s.n0 : (size_t)s.n0 * p.bRs);
        const uint32_t n_val = umin(TY::BN, p.N - s.n0);
        uint16_t* cBase = p.C + (size_t)s.aoff * p.N + s.n0;

        f32x4 acc[TY::MTK][4];
#pragma unroll
        for (int x = 0; x < TY::MTK; ++x)
#pragma unroll
            for (int y = 0; y < 4; ++y) acc[x][y] = {0.f, 0.f, 0.f, 0.f};

        const bool fast = s.m_rem == TY::BM && n_val == TY::BN && (p.K & 31u) == 0u && p.aligned != 0u;
        const uint32_t k_iters = (p.K + 31u) >> 5;
        auto run_kk = [&](const uint16_t* sa, const uint16_t* sb, uint32_t kk) {
            s16x4 a[TY::MTK], b[4];
#pragma unroll
            for (int x = 0; x < TY::MTK; ++x)
                a[x] = *reinterpret_cast<const s16x4*>(
                    sa + (wm * TY::MTK * 16u + x * 16u + l_lo) * TY::AP + kk * 16u + l_hi * 4u);
#pragma unroll
            for (int y = 0; y < 4; ++y) {
                const uint32_t col = wn * 64u + y * 16u + l_lo;
                if constexpr (B_T) {
                    const uint16_t* q = sb + (kk * 16u + l_hi * 4u) * TY::BP + col;
                    b[y] = (s16x4){(int16_t)q[0], (int16_t)q[TY::BP],
                                   (int16_t)q[2 * TY::BP], (int16_t)q[3 * TY::BP]};
                } else {
                    b[y] = *reinterpret_cast<const s16x4*>(sb + col * TY::BP + kk * 16u + l_hi * 4u);
                }
            }
#pragma unroll
            for (int y = 0; y < 4; ++y)
#pragma unroll
                for (int x = 0; x < TY::MTK; ++x)
                    acc[x][y] = gfx936::mma_bf16_16x16x16(a[x], b[y], acc[x][y]);
        };

        if (fast) {
            const size_t bstep = B_T ? 32ull * (size_t)p.bRs : 32ull;
            const __hip_bfloat16* ap  = aBase + ((tid >> 2) & (TY::BM - 1u)) * (size_t)p.K + (tid & 3u) * 8u;
            const __hip_bfloat16* bp0 = bBase + (B_T ? ((tid >> 4) * (size_t)p.bRs + (tid & 15u) * 8u)
                                                     : ((tid >> 2) * (size_t)p.bRs + (tid & 3u) * 8u));
            const __hip_bfloat16* bp1 = bp0 + (B_T ? 16u : 64u) * (size_t)p.bRs;

            uint4 ra0 = *reinterpret_cast<const uint4*>(ap);
            uint4 rb0 = *reinterpret_cast<const uint4*>(bp0);
            uint4 rb1 = *reinterpret_cast<const uint4*>(bp1);
            small_store_stage<TY>(lds, ra0, rb0, rb1);
            __syncthreads();

            for (uint32_t it = 0; it < k_iters; ++it) {
                const uint32_t buf = it & 1u;
                const bool more = (it + 1u) < k_iters;
                if (more) {
                    ap += 32u; bp0 += bstep; bp1 += bstep;
                    ra0 = *reinterpret_cast<const uint4*>(ap);
                    rb0 = *reinterpret_cast<const uint4*>(bp0);
                    rb1 = *reinterpret_cast<const uint4*>(bp1);
                }
                const uint16_t* sa = lds + buf * TY::STAGE;
                const uint16_t* sb = sa + TY::A_STAGE;
                run_kk(sa, sb, 0u);
                run_kk(sa, sb, 1u);
                if (more) small_store_stage<TY>(lds + (buf ^ 1u) * TY::STAGE, ra0, rb0, rb1);
                __syncthreads();
            }
        } else {
            small_load_edge<TY>(p, aBase, bBase, s.n0, s.m_rem, n_val, 0u, lds);
            __syncthreads();
            for (uint32_t it = 0; it < k_iters; ++it) {
                const uint32_t buf = it & 1u;
                if ((it + 1u) < k_iters)
                    small_load_edge<TY>(p, aBase, bBase, s.n0, s.m_rem, n_val, (it + 1u) * 32u,
                                        lds + (buf ^ 1u) * TY::STAGE);
                const uint16_t* sa = lds + buf * TY::STAGE;
                const uint16_t* sb = sa + TY::A_STAGE;
                run_kk(sa, sb, 0u);
                run_kk(sa, sb, 1u);
                __syncthreads();
            }
        }

#pragma unroll
        for (int x = 0; x < TY::MTK; ++x) {
            const uint32_t row = wm * TY::MTK * 16u + x * 16u + l_lo;
            if (row < s.m_rem) {
                uint16_t* c = cBase + (size_t)row * p.N;
#pragma unroll
                for (int y = 0; y < 4; ++y) {
                    const uint32_t col0 = wn * 64u + y * 16u + l_hi;
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        if (col0 + e * 4u < p.N - s.n0)
                            c[col0 + e * 4u] = gfx936::f32_to_bf16_rn(acc[x][y][e]);
                }
            }
        }
        __syncthreads();
        uint32_t* s_next = reinterpret_cast<uint32_t*>(lds);
        if (tid == 0u) s_next[0] = atomicAdd(counter, 1u);
        __syncthreads();
        i = s_next[0];
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Wide BK=64 persistent kernel (T128 = 128x256x64, T256 = 256x256x64, 512 thr, scr=0)
//
// No __launch_bounds__ + opaque `tid` asm barrier lets LLVM allocate up to 256 VGPRs/wave
// across 512 threads (2 waves/SIMD on BW1000's expanded VGPR file) with zero VGPR spills
// and zero private scratch memory (private_segment_fixed_size = 0).
// ---------------------------------------------------------------------------
template <typename TY>
__device__ __forceinline__ void wide_load_edge(const GroupArgs& p,
                                               const __hip_bfloat16* __restrict__ aBase,
                                               const __hip_bfloat16* __restrict__ bBase,
                                               uint32_t tid, uint32_t n0, uint32_t m_rem,
                                               uint32_t n_val, uint32_t k0,
                                               uint16_t* __restrict__ lds) {
    const bool vec_ok = p.aligned != 0u;
    const uint32_t row64 = tid >> 3, q8 = tid & 7u;
    const uint16_t* a = reinterpret_cast<const uint16_t*>(aBase);
#pragma unroll
    for (uint32_t pr = 0; pr < TY::NA; ++pr) {
        const uint32_t r = row64 + pr * 64u;
        const uint4 v = load8(a + (size_t)r * p.K + k0 + q8 * 8u, r < m_rem,
                              p.K - umin(p.K, k0 + q8 * 8u), vec_ok);
        *reinterpret_cast<uint4*>(lds + r * 64u + swz8(r, q8) * 8u) = v;
    }
    const uint16_t* b = reinterpret_cast<const uint16_t*>(bBase);
    if constexpr (TY::B_T) {
        const uint32_t row16 = tid >> 5, q32 = tid & 31u;
#pragma unroll
        for (uint32_t pr = 0; pr < 4u; ++pr) {
            const uint32_t k = row16 + pr * 16u;
            const uint4 v = load8(b + (size_t)(k0 + k) * p.bRs + q32 * 8u, k0 + k < p.K,
                                  p.N - umin(p.N, n0 + q32 * 8u), vec_ok);
            *reinterpret_cast<uint4*>(lds + TY::A_ST + k * 256u + swz32(k, q32) * 8u) = v;
        }
    } else {
#pragma unroll
        for (uint32_t pr = 0; pr < 4u; ++pr) {
            const uint32_t r = row64 + pr * 64u;
            const uint4 v = load8(b + (size_t)r * p.bRs + k0 + q8 * 8u, r < n_val,
                                  p.K - umin(p.K, k0 + q8 * 8u), vec_ok);
            *reinterpret_cast<uint4*>(lds + TY::A_ST + r * 64u + swz8(r, q8) * 8u) = v;
        }
    }
}

template <typename TY>
__global__ void wide_gemm_bk64_kernel(GroupArgs p) {
    constexpr bool B_T = TY::B_T;
    constexpr uint32_t NTN = TY::NTN;
    constexpr uint32_t A_ST = TY::A_ST;
    constexpr uint32_t half_n = NTN * 16u;
    __shared__ __attribute__((aligned(16))) uint16_t lds[TY::LDS_EL];

    uint32_t tid = threadIdx.x;
    asm volatile("" : "+v"(tid));   // prevent LLVM default-256 launch-bounds folding on 512 thr

    const uint32_t wave = tid >> 6;
    const uint32_t wm = wave & (TY::WM_CNT - 1u);
    const uint32_t wn = wave / TY::WM_CNT;
    const uint32_t l_lo = tid & 15u, l_hi = (tid & 63u) >> 4;
    const uint32_t row64 = tid >> 3, q8 = tid & 7u;
    const uint32_t row16 = tid >> 5, q32 = tid & 31u;

    const uint32_t total = p.meta[META_AUX + TY::CLS];
    if (total == 0u) return;
    const uint32_t* tpre = p.meta + META_T32 + TY::CLS * kMaxGroups;
    uint32_t* counter = p.meta + META_AUX + 4u + TY::CLS;

    // Precompute invariant LDS store offsets (scalar vars -> zero stack arrays!)
    const uint32_t stA0 = (row64 +   0u) * 64u + swz8(row64 +   0u, q8) * 8u;
    const uint32_t stA1 = (row64 +  64u) * 64u + swz8(row64 +  64u, q8) * 8u;
    const uint32_t stA2 = (row64 + 128u) * 64u + swz8(row64 + 128u, q8) * 8u;
    const uint32_t stA3 = (row64 + 192u) * 64u + swz8(row64 + 192u, q8) * 8u;

    const uint32_t stB0 = B_T ? (A_ST + (row16 +  0u) * 256u + swz32(row16 +  0u, q32) * 8u) : (A_ST + stA0);
    const uint32_t stB1 = B_T ? (A_ST + (row16 + 16u) * 256u + swz32(row16 + 16u, q32) * 8u) : (A_ST + stA1);
    const uint32_t stB2 = B_T ? (A_ST + (row16 + 32u) * 256u + swz32(row16 + 32u, q32) * 8u) : (A_ST + stA2);
    const uint32_t stB3 = B_T ? (A_ST + (row16 + 48u) * 256u + swz32(row16 + 48u, q32) * 8u) : (A_ST + stA3);

    // Precompute invariant LDS read offsets for A (always 4 rows per wave)
    const uint32_t rA0 = wm * 64u + l_lo;
    const uint32_t oA0 = (rA0 +  0u) * 64u + swz8(rA0 +  0u, l_hi) * 8u;
    const uint32_t oA1 = (rA0 + 16u) * 64u + swz8(rA0 + 16u, l_hi) * 8u;
    const uint32_t oA2 = (rA0 + 32u) * 64u + swz8(rA0 + 32u, l_hi) * 8u;
    const uint32_t oA3 = (rA0 + 48u) * 64u + swz8(rA0 + 48u, l_hi) * 8u;

    // Precompute B read offsets (NT: ds_read_b128 offsets; B_T: column base for swz32 read)
    const uint32_t rB0 = wn * half_n + l_lo;
    const uint32_t oB0 = A_ST + (rB0 +   0u) * 64u + swz8(rB0 +   0u, l_hi) * 8u;
    const uint32_t oB1 = A_ST + (rB0 +  16u) * 64u + swz8(rB0 +  16u, l_hi) * 8u;
    const uint32_t oB2 = A_ST + (rB0 +  32u) * 64u + swz8(rB0 +  32u, l_hi) * 8u;
    const uint32_t oB3 = A_ST + (rB0 +  48u) * 64u + swz8(rB0 +  48u, l_hi) * 8u;
    const uint32_t oB4 = A_ST + (rB0 +  64u) * 64u + swz8(rB0 +  64u, l_hi) * 8u;
    const uint32_t oB5 = A_ST + (rB0 +  80u) * 64u + swz8(rB0 +  80u, l_hi) * 8u;
    const uint32_t oB6 = A_ST + (rB0 +  96u) * 64u + swz8(rB0 +  96u, l_hi) * 8u;
    const uint32_t oB7 = A_ST + (rB0 + 112u) * 64u + swz8(rB0 + 112u, l_hi) * 8u;

    for (uint32_t i = blockIdx.x; i < total;) {
        TileSched s;
        const uint32_t g = decode_tile<TY::BM, TY::BN>(p, tpre, i, p.ntiles256, s);
        const __hip_bfloat16* aBase = p.A + (size_t)s.aoff * p.K;
        const __hip_bfloat16* bBase = p.B + p.bGs * g + (B_T ? s.n0 : (size_t)s.n0 * p.bRs);
        const uint32_t n_val = umin(TY::BN, p.N - s.n0);
        uint16_t* cBase = p.C + (size_t)s.aoff * p.N + s.n0;

        f32x4 acc[4][NTN];
#pragma unroll
        for (int x = 0; x < 4; ++x)
#pragma unroll
            for (uint32_t y = 0; y < NTN; ++y) acc[x][y] = {0.f, 0.f, 0.f, 0.f};

        auto run_half = [&](uint32_t half) {
            const uint32_t xh = half * 32u;
            const s16x4_pair a0 = *reinterpret_cast<const s16x4_pair*>(lds + (oA0 ^ xh));
            const s16x4_pair a1 = *reinterpret_cast<const s16x4_pair*>(lds + (oA1 ^ xh));
            const s16x4_pair a2 = *reinterpret_cast<const s16x4_pair*>(lds + (oA2 ^ xh));
            const s16x4_pair a3 = *reinterpret_cast<const s16x4_pair*>(lds + (oA3 ^ xh));

            if constexpr (!B_T) {
                const uint32_t bo[8] = {oB0 ^ xh, oB1 ^ xh, oB2 ^ xh, oB3 ^ xh,
                                        oB4 ^ xh, oB5 ^ xh, oB6 ^ xh, oB7 ^ xh};
                s16x4_pair b0 = *reinterpret_cast<const s16x4_pair*>(lds + bo[0]);
                s16x4_pair b1 = *reinterpret_cast<const s16x4_pair*>(lds + bo[1]);
#pragma unroll
                for (uint32_t y = 0; y < NTN; ++y) {
                    const s16x4_pair bv = (y & 1u) ? b1 : b0;
                    if (y + 2u < NTN) {
                        const s16x4_pair bnxt = *reinterpret_cast<const s16x4_pair*>(lds + bo[y + 2u]);
                        if (y & 1u) b1 = bnxt; else b0 = bnxt;
                    }
                    acc[0][y] = gfx936::mma_bf16_16x16x16(a0.lo, bv.lo, acc[0][y]);
                    acc[1][y] = gfx936::mma_bf16_16x16x16(a1.lo, bv.lo, acc[1][y]);
                    acc[2][y] = gfx936::mma_bf16_16x16x16(a2.lo, bv.lo, acc[2][y]);
                    acc[3][y] = gfx936::mma_bf16_16x16x16(a3.lo, bv.lo, acc[3][y]);
                    acc[0][y] = gfx936::mma_bf16_16x16x16(a0.hi, bv.hi, acc[0][y]);
                    acc[1][y] = gfx936::mma_bf16_16x16x16(a1.hi, bv.hi, acc[1][y]);
                    acc[2][y] = gfx936::mma_bf16_16x16x16(a2.hi, bv.hi, acc[2][y]);
                    acc[3][y] = gfx936::mma_bf16_16x16x16(a3.hi, bv.hi, acc[3][y]);
                }
            } else {
                const uint32_t kb = half * 32u + l_hi * 8u;
                const uint16_t* sb = lds + A_ST;
#pragma unroll
                for (uint32_t y = 0; y < NTN; ++y) {
                    const uint32_t col = rB0 + y * 16u;
                    const uint32_t cq = col >> 3, cr = col & 7u;
                    const s16x4 blo = {
                        (int16_t)sb[(kb + 0u) * 256u + swz32(kb + 0u, cq) * 8u + cr],
                        (int16_t)sb[(kb + 1u) * 256u + swz32(kb + 1u, cq) * 8u + cr],
                        (int16_t)sb[(kb + 2u) * 256u + swz32(kb + 2u, cq) * 8u + cr],
                        (int16_t)sb[(kb + 3u) * 256u + swz32(kb + 3u, cq) * 8u + cr]
                    };
                    const s16x4 bhi = {
                        (int16_t)sb[(kb + 4u) * 256u + swz32(kb + 4u, cq) * 8u + cr],
                        (int16_t)sb[(kb + 5u) * 256u + swz32(kb + 5u, cq) * 8u + cr],
                        (int16_t)sb[(kb + 6u) * 256u + swz32(kb + 6u, cq) * 8u + cr],
                        (int16_t)sb[(kb + 7u) * 256u + swz32(kb + 7u, cq) * 8u + cr]
                    };
                    acc[0][y] = gfx936::mma_bf16_16x16x16(a0.lo, blo, acc[0][y]);
                    acc[1][y] = gfx936::mma_bf16_16x16x16(a1.lo, blo, acc[1][y]);
                    acc[2][y] = gfx936::mma_bf16_16x16x16(a2.lo, blo, acc[2][y]);
                    acc[3][y] = gfx936::mma_bf16_16x16x16(a3.lo, blo, acc[3][y]);
                    acc[0][y] = gfx936::mma_bf16_16x16x16(a0.hi, bhi, acc[0][y]);
                    acc[1][y] = gfx936::mma_bf16_16x16x16(a1.hi, bhi, acc[1][y]);
                    acc[2][y] = gfx936::mma_bf16_16x16x16(a2.hi, bhi, acc[2][y]);
                    acc[3][y] = gfx936::mma_bf16_16x16x16(a3.hi, bhi, acc[3][y]);
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        };

        const bool fast = s.m_rem == TY::BM && n_val == TY::BN && (p.K & 63u) == 0u && p.aligned != 0u;
        const uint32_t k_iters = (p.K + 63u) >> 6;

        if (fast) {
            const size_t s64A = (size_t)64u * p.K;
            const size_t sB   = B_T ? (size_t)16u * p.bRs : (size_t)64u * p.bRs;
            const size_t bstep = B_T ? (size_t)64u * p.bRs : 64ull;
            const __hip_bfloat16* ap = aBase + (size_t)row64 * p.K + q8 * 8u;
            const __hip_bfloat16* bp = bBase + (B_T ? ((size_t)row16 * p.bRs + q32 * 8u)
                                                    : ((size_t)row64 * p.bRs + q8 * 8u));

            // Explicit scalar uint4 registers (NEVER arrays -> private_segment_fixed_size = 0!)
            uint4 ra0 = *reinterpret_cast<const uint4*>(ap);
            uint4 ra1 = *reinterpret_cast<const uint4*>(ap + s64A);
            uint4 ra2 = make_uint4(0u, 0u, 0u, 0u), ra3 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (TY::NA == 4u) {
                ra2 = *reinterpret_cast<const uint4*>(ap + 2u * s64A);
                ra3 = *reinterpret_cast<const uint4*>(ap + 3u * s64A);
            }
            uint4 rb0 = *reinterpret_cast<const uint4*>(bp);
            uint4 rb1 = *reinterpret_cast<const uint4*>(bp + sB);
            uint4 rb2 = *reinterpret_cast<const uint4*>(bp + 2u * sB);
            uint4 rb3 = *reinterpret_cast<const uint4*>(bp + 3u * sB);

            *reinterpret_cast<uint4*>(lds + stA0) = ra0;
            *reinterpret_cast<uint4*>(lds + stA1) = ra1;
            if constexpr (TY::NA == 4u) {
                *reinterpret_cast<uint4*>(lds + stA2) = ra2;
                *reinterpret_cast<uint4*>(lds + stA3) = ra3;
            }
            *reinterpret_cast<uint4*>(lds + stB0) = rb0;
            *reinterpret_cast<uint4*>(lds + stB1) = rb1;
            *reinterpret_cast<uint4*>(lds + stB2) = rb2;
            *reinterpret_cast<uint4*>(lds + stB3) = rb3;
            __syncthreads();

            for (uint32_t it = 0; it < k_iters; ++it) {
                const bool more = (it + 1u) < k_iters;
                if (more) {
                    ap += 64u; bp += bstep;
                    ra0 = *reinterpret_cast<const uint4*>(ap);
                    ra1 = *reinterpret_cast<const uint4*>(ap + s64A);
                    if constexpr (TY::NA == 4u) {
                        ra2 = *reinterpret_cast<const uint4*>(ap + 2u * s64A);
                        ra3 = *reinterpret_cast<const uint4*>(ap + 3u * s64A);
                    }
                    rb0 = *reinterpret_cast<const uint4*>(bp);
                    rb1 = *reinterpret_cast<const uint4*>(bp + sB);
                    rb2 = *reinterpret_cast<const uint4*>(bp + 2u * sB);
                    rb3 = *reinterpret_cast<const uint4*>(bp + 3u * sB);
                }
                run_half(0u);
                run_half(1u);
                if (more) {
                    __syncthreads();
                    *reinterpret_cast<uint4*>(lds + stA0) = ra0;
                    *reinterpret_cast<uint4*>(lds + stA1) = ra1;
                    if constexpr (TY::NA == 4u) {
                        *reinterpret_cast<uint4*>(lds + stA2) = ra2;
                        *reinterpret_cast<uint4*>(lds + stA3) = ra3;
                    }
                    *reinterpret_cast<uint4*>(lds + stB0) = rb0;
                    *reinterpret_cast<uint4*>(lds + stB1) = rb1;
                    *reinterpret_cast<uint4*>(lds + stB2) = rb2;
                    *reinterpret_cast<uint4*>(lds + stB3) = rb3;
                    __syncthreads();
                }
            }
        } else {
            for (uint32_t it = 0; it < k_iters; ++it) {
                wide_load_edge<TY>(p, aBase, bBase, tid, s.n0, s.m_rem, n_val, it * 64u, lds);
                __syncthreads();
                run_half(0u);
                run_half(1u);
                __syncthreads();
            }
        }

        // Epilogue: C[row, col] = bf16(acc)
#pragma unroll
        for (int x = 0; x < 4; ++x) {
            uint32_t xr = (uint32_t)x;
            asm volatile("" : "+v"(xr));
            const uint32_t row = wm * 64u + xr * 16u + l_lo;
            if (row < s.m_rem) {
                uint16_t* c = cBase + (size_t)row * p.N;
#pragma unroll
                for (uint32_t y = 0; y < NTN; ++y) {
                    uint32_t yr = y;
                    asm volatile("" : "+v"(yr));
                    const uint32_t col0 = wn * half_n + yr * 16u + l_hi;
#pragma unroll
                    for (int e = 0; e < 4; ++e)
                        if (col0 + e * 4u < p.N - s.n0)
                            c[col0 + e * 4u] = gfx936::f32_to_bf16_rn(acc[x][y][e]);
                }
            }
        }
        __syncthreads();
        uint32_t* s_next = reinterpret_cast<uint32_t*>(lds);
        if (tid == 0u) s_next[0] = atomicAdd(counter, 1u);
        __syncthreads();
        i = s_next[0];
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Host-side launcher (zero CPU-GPU sync, runs on caller's HIP stream)
// ---------------------------------------------------------------------------
template <typename TY>
static inline hipError_t dispatch_small(const GroupArgs& p, hipStream_t stream) {
    using T_N = typename TY::template Type<false>;
    using T_T = typename TY::template Type<true>;
    if (p.layout != LAYOUT_NT) small_gemm_kernel<T_T><<<TY::GRID, TY::NT, 0, stream>>>(p);
    else                       small_gemm_kernel<T_N><<<TY::GRID, TY::NT, 0, stream>>>(p);
    return hipGetLastError();
}

template <typename TY>
static inline hipError_t dispatch_wide(const GroupArgs& p, hipStream_t stream) {
    using T_N = typename TY::template Type<false>;
    using T_T = typename TY::template Type<true>;
    if (p.layout != LAYOUT_NT) wide_gemm_bk64_kernel<T_T><<<TY::GRID, TY::NT, 0, stream>>>(p);
    else                       wide_gemm_bk64_kernel<T_N><<<TY::GRID, TY::NT, 0, stream>>>(p);
    return hipGetLastError();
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
    group_gemm_prologue<<<1, kThreads, 0, stream>>>(p);
    e = dispatch_small<T32>(p, stream);
    if (e != hipSuccess) return e;
    if (p.M <= 32u) return hipSuccess;
    e = dispatch_small<T64>(p, stream);
    if (e != hipSuccess) return e;
    if (p.M < 128u) return hipSuccess;
    e = dispatch_wide<T128>(p, stream);
    if (e != hipSuccess) return e;
    if (p.layout != LAYOUT_NT || p.M < 256u) return hipSuccess;
    wide_gemm_bk64_kernel<T256><<<T256::GRID, T256::NT, 0, stream>>>(p);
    return hipGetLastError();
}

} // namespace group_gemm
