// moe_kernels.hip -- Phase 3 (V2): self-developed Flash-Grouped-MoE on Hygon DCU BW1000 (gfx936).
//
//   out[t, :] = sum_k w[t, k] * bf16( down[e] @ bf16( up * silu(gate) ) ),  e = expert_idx[t, k]
//
// Zero vendor BLAS (rocBLAS / hipBLASLt / MIOpen), zero CPU-GPU sync, zero extra weight copies.
// Built on native v_mmac_f32_16x16x16_bf16 (common/mma_gfx936.hpp).
//
// V2 Architecture Upgrades over V1:
//   - Binary-remainder 4-tier M-tile decomposition per expert (T16 / T64 / W128 / W256):
//     every wide tile is 100% full (zero wasted 1..2 row wide tiles under Zipfian skew!).
//   - Small/Mid tiers (T16, T64, 256 thr, BK=32): hoisted branch-free `if (fast)` loop outside
//     K-loop + scalar uint4 registers (eliminates V1's vmcnt(0) stall inside ld_vec!).
//   - Wide tiers (W128 = 128x{128act/256down}x64, W256 = 256x{128act/256down}x64, 512 thr, BK=64):
//     128 B/row coalesced loads (eliminates power-of-2 H=4096 L1 set thrashing), XOR-swizzled
//     49/64 KB LDS, K-interleaved ds_read_b128 (both kk halves in 1 instruction), L2 kMSuper=8
//     super-blocking, opaque tid + scalar prefetch -> scr=0, private_segment_fixed_size=0!

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>
#include <stddef.h>

#include "../common/mma_gfx936.hpp"
#include "moe_types.h"

namespace moe {

using gfx936::s16x4;
using gfx936::f32x4;

struct __attribute__((aligned(16))) s16x4_pair {
    s16x4 lo;
    s16x4 hi;
};

constexpr uint32_t kMSuper = 8u;

__device__ __forceinline__ uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }
__device__ __forceinline__ uint32_t swz8(uint32_t r, uint32_t q8) { return q8 ^ (r & 7u); }

// Exact binary-remainder M-tile decomposition of any expert count `m >= 0`:
//   [0, n256*256)          -> W256 (full 256-row fast tiles)
//   [off128, +n128*128)    -> W128 (full 128-row fast tiles)
//   [off64,  +n64*64)      -> T64  (17..64, 65..80[first 64], 81..127[2 tiles])
//   [off16,  +n16*16)      -> T16  (1..16 or 65..80[tail 1..16])
struct MDecomp {
    uint32_t n256, n128, n64, n16;
    uint32_t off256, off128, off64, off16;
};

__device__ __forceinline__ MDecomp decomp_m(uint32_t m) {
    MDecomp d{};
    d.n256 = m >> 8;
    uint32_t r = m - d.n256 * 256u;
    d.n128 = r >> 7;
    r -= d.n128 * 128u;   // 0..127
    if (r == 0u) {
        d.n64 = 0u; d.n16 = 0u;
    } else if (r <= 16u) {
        d.n64 = 0u; d.n16 = 1u;
    } else if (r <= 64u) {
        d.n64 = 1u; d.n16 = 0u;
    } else if (r <= 80u) {
        d.n64 = 1u; d.n16 = 1u;
    } else {
        d.n64 = 2u; d.n16 = 0u;
    }
    d.off256 = 0u;
    d.off128 = d.n256 * 256u;
    d.off64  = d.off128 + d.n128 * 128u;
    d.off16  = d.off64  + d.n64  * 64u;
    return d;
}

// ---------------------------------------------------------------------------
// 1a) Histogram: counts[e] = #tokens routed to expert e
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads) moe_histogram_kernel(MoeArgs p) {
    __shared__ uint32_t h[kMaxExperts];
    const uint32_t tid = threadIdx.x;
    h[tid] = 0u;
    __syncthreads();
    const uint32_t n = p.T * p.K, step = gridDim.x * kThreads;
    for (uint32_t i = blockIdx.x * kThreads + tid; i < n; i += step) {
        const uint32_t e = (uint32_t)p.expert_idx[i];
        atomicAdd(&h[e], 1u);
    }
    __syncthreads();
    atomicAdd(&p.meta[META_COUNTS + tid], h[tid]);
}

// ---------------------------------------------------------------------------
// 1b) Scan / meta (1 block x 256 threads). Thread e owns expert e.
//   offs[e] = exclusive prefix of counts, offs[256] = total
//   TP1[tier*256 + e] / TP2[tier*256 + e] = inclusive prefix of tile counts (tiers 0..3)
//   AUX[0..3] = G1 totals, AUX[4..7] = G2 totals, AUX[8..15] = persistent counters
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads) moe_scan_meta_kernel(MoeArgs p) {
    __shared__ uint32_t a[9 * kMaxExperts];
    const uint32_t e = threadIdx.x;
    const uint32_t c = (e < p.E) ? p.meta[META_COUNTS + e] : 0u;
    const MDecomp d = decomp_m(c);
    a[e]                   = c;
    a[1 * kMaxExperts + e] = d.n16  * p.nt1;
    a[2 * kMaxExperts + e] = d.n64  * p.nt1;
    a[3 * kMaxExperts + e] = d.n128 * p.nt1_wide;
    a[4 * kMaxExperts + e] = d.n256 * p.nt1_wide;
    a[5 * kMaxExperts + e] = d.n16  * p.nt2;
    a[6 * kMaxExperts + e] = d.n64  * p.nt2;
    a[7 * kMaxExperts + e] = d.n128 * p.nt2_wide;
    a[8 * kMaxExperts + e] = d.n256 * p.nt2_wide;
    __syncthreads();
#pragma unroll
    for (uint32_t off = 1u; off < kMaxExperts; off <<= 1u) {
        uint32_t v[9];
        const bool ok = e >= off;
#pragma unroll
        for (int t = 0; t < 9; ++t) v[t] = ok ? a[t * kMaxExperts + e - off] : 0u;
        __syncthreads();
#pragma unroll
        for (int t = 0; t < 9; ++t) a[t * kMaxExperts + e] += v[t];
        __syncthreads();
    }
    p.meta[META_OFFS + e]  = e ? a[e - 1u] : 0u;
    p.meta[META_WRITE + e] = e ? a[e - 1u] : 0u;
    if (e == kMaxExperts - 1u) p.meta[META_OFFS + kMaxExperts] = a[e];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        p.meta[META_TP1 + (uint32_t)t * kMaxExperts + e] = a[(t + 1) * kMaxExperts + e];
        p.meta[META_TP2 + (uint32_t)t * kMaxExperts + e] = a[(t + 5) * kMaxExperts + e];
    }
    if (e < 8u) {
        p.meta[META_AUX + e] = a[(e + 1) * kMaxExperts + kMaxExperts - 1u];
        const uint32_t ti = e & 3u;
        p.meta[META_AUX + 8u + e] = (ti == 0u) ? kGridT16
                                  : (ti == 1u) ? kGridT64
                                  : (ti == 2u) ? kGridW128 : kGridW256;
    }
}

// ---------------------------------------------------------------------------
// 1c) Scatter: bucket (token, weight) pairs into expert order
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads) moe_scatter_meta_kernel(MoeArgs p) {
    const uint32_t n = p.T * p.K, step = gridDim.x * kThreads;
    for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < n; i += step) {
        const uint32_t e = (uint32_t)p.expert_idx[i];
        const uint32_t pos = atomicAdd(&p.meta[META_WRITE + e], 1u);
        p.sorted_tok[pos] = (int32_t)(i / p.K);
        p.sorted_w[pos]   = p.topk_w[i];
    }
}

// ---------------------------------------------------------------------------
// 1d) Gather: permuted_x[pos, :] = x[sorted_tok[pos], :]  (one block per row, uint4)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads) moe_gather_x_kernel(MoeArgs p) {
    const uint32_t pos = blockIdx.x, tid = threadIdx.x;
    const __hip_bfloat16* src = p.x + (size_t)p.sorted_tok[pos] * p.H;
    __hip_bfloat16* dst = p.permuted_x + (size_t)pos * p.H;
    if (p.aligned) {
        const uint32_t n8 = p.H >> 3;
        for (uint32_t c = tid; c < n8; c += kThreads)
            reinterpret_cast<uint4*>(dst)[c] = reinterpret_cast<const uint4*>(src)[c];
    } else {
        for (uint32_t c = tid; c < p.H; c += kThreads) dst[c] = src[c];
    }
}

// Safe 8-bf16 global load with arbitrary row/col bounds, zero stack array.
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

struct Sched {
    uint32_t g, aoff, m_rem, n0, n_val;
};

template <uint32_t BM, uint32_t BN_OUT>
__device__ __forceinline__ void decode_tile(const MoeArgs& p, const uint32_t* tpre,
                                            uint32_t t, uint32_t ntiles, Sched& s) {
    uint32_t lo = 0u, hi = p.E;
    while (lo < hi) {
        const uint32_t mid = (lo + hi) >> 1;
        if (tpre[mid] <= t) lo = mid + 1u; else hi = mid;
    }
    s.g = lo;
    const uint32_t local = t - (lo ? tpre[lo - 1u] : 0u);
    const uint32_t* offs = p.meta + META_OFFS;
    const uint32_t m_off = offs[lo];
    const uint32_t m_e   = offs[lo + 1u] - m_off;
    const MDecomp d = decomp_m(m_e);
    const uint32_t mtiles = (BM == 16u) ? d.n16 : ((BM == 64u) ? d.n64 : ((BM == 128u) ? d.n128 : d.n256));
    const uint32_t base_m = (BM == 16u) ? d.off16 : ((BM == 64u) ? d.off64 : ((BM == 128u) ? d.off128 : d.off256));
    uint32_t mt, nt;
    if (mtiles <= kMSuper) {
        mt = local % mtiles;
        nt = local / mtiles;
    } else {
        const uint32_t msuper = local / (kMSuper * ntiles);
        const uint32_t mb = umin(kMSuper, mtiles - msuper * kMSuper);
        const uint32_t l2 = local - msuper * (kMSuper * ntiles);
        const uint32_t sb = l2 / (mb * 8u);
        const uint32_t r  = l2 - sb * mb * 8u;
        mt = msuper * kMSuper + (r % mb);
        nt = sb * 8u + (r / mb);
    }
    const uint32_t local_row = base_m + mt * BM;
    s.aoff  = m_off + local_row;
    s.n0    = nt * BN_OUT;
    s.m_rem = umin(BM, m_e - local_row);
}

// ---------------------------------------------------------------------------
// Small/Mid tiers (T16 / T64, 256 threads = 4 waves, BK=32, double-buffered LDS, scr=0)
//   Hoisted branch-free `if (fast)` loop outside K-loop -> full HBM/MMAC overlap!
// ---------------------------------------------------------------------------
template <uint32_t BM_, uint32_t WM_, uint32_t NTN_, int MINB_, bool G1_>
struct SmallTile {
    static constexpr uint32_t BM   = BM_;
    static constexpr uint32_t WM   = WM_;
    static constexpr uint32_t WN   = 4u / WM_;
    static constexpr uint32_t MTK  = BM_ / (16u * WM_);
    static constexpr uint32_t NTN  = NTN_;
    static constexpr uint32_t NA   = G1_ ? 2u : 1u;
    static constexpr uint32_t BN_OUT = WN * NTN_ * 16u;    // 64 for G1, 128 for G2
    static constexpr int MINB      = MINB_;
    static constexpr bool G1       = G1_;
    static constexpr uint32_t TIER = (BM_ == 16u) ? 0u : 1u;
    static constexpr uint32_t AP   = 36u;                   // 20,736 B LDS on T16 -> 3 WGs/CU!
    static constexpr uint32_t BP   = 36u;
    static constexpr uint32_t A_STAGE = BM_ * AP;
    static constexpr uint32_t STAGE   = A_STAGE + 128u * BP;
    static constexpr uint32_t LDS_BYTES = 2u * 2u * STAGE;

    static_assert(MTK * 16u * WM_ == BM_, "waves along M must tile BM");
    static_assert(BN_OUT * NA == 128u, "waves cover 128 B rows");
    static_assert(LDS_BYTES * MINB <= 65536u, "LDS budget exceeded");
};
using G1T16 = SmallTile<16, 1, 1, 3, true>;   // 20,736 B LDS (3 WGs/CU!), scr=0
using G1T64 = SmallTile<64, 2, 2, 2, true>;   // 27,648 B LDS (2 WGs/CU),  scr=0
using G2T16 = SmallTile<16, 1, 2, 3, false>;  // 20,736 B LDS (3 WGs/CU!), scr=0
using G2T64 = SmallTile<64, 2, 4, 2, false>;  // 27,648 B LDS (2 WGs/CU),  scr=0

__device__ __forceinline__ void st_u4_p36(uint16_t* __restrict__ row_ptr, uint32_t q, const uint4& v) {
    uint2* p2 = reinterpret_cast<uint2*>(row_ptr);
    p2[q * 2u]      = make_uint2(v.x, v.y);
    p2[q * 2u + 1u] = make_uint2(v.z, v.w);
}

template <typename TY>
__device__ __forceinline__ void small_load_edge(const __hip_bfloat16* __restrict__ aBase,
                                                const __hip_bfloat16* __restrict__ bGate,
                                                const __hip_bfloat16* __restrict__ bUp,
                                                uint32_t Kd, uint32_t m_rem, uint32_t n_val,
                                                uint32_t k0, bool vec_ok, uint16_t* __restrict__ stage) {
    const uint32_t tid = threadIdx.x, row = tid >> 2, q = tid & 3u, k = k0 + q * 8u;
    const uint32_t krem = Kd - umin(Kd, k);
    const uint16_t* a = reinterpret_cast<const uint16_t*>(aBase);
    if (row < TY::BM) {
        const uint4 v = load8(a + (size_t)row * Kd + k, row < m_rem, krem, vec_ok);
        st_u4_p36(stage + row * TY::AP, q, v);
    }
    const uint16_t* bg = reinterpret_cast<const uint16_t*>(bGate);
    const uint16_t* bu = reinterpret_cast<const uint16_t*>(bUp);
    const bool r0_ok = row < n_val;
    const bool r1_ok = TY::G1 ? (row < n_val) : ((row + 64u) < n_val);
    const uint4 vb0 = load8(bg + (size_t)row * Kd + k, r0_ok, krem, vec_ok);
    const uint4 vb1 = load8(bu + (size_t)row * Kd + k, r1_ok, krem, vec_ok);
    st_u4_p36(stage + TY::A_STAGE + row * TY::BP, q, vb0);
    st_u4_p36(stage + TY::A_STAGE + (row + 64u) * TY::BP, q, vb1);
}

template <typename TY>
__global__ void __launch_bounds__(kThreads, TY::MINB) moe_small_gemm_kernel(MoeArgs p) {
    constexpr bool G1 = TY::G1;
    constexpr uint32_t META_TP = G1 ? META_TP1 : META_TP2;
    constexpr uint32_t AIDX = G1 ? 0u : 4u;
    __shared__ __attribute__((aligned(16))) uint16_t lds[2 * TY::STAGE];

    const uint32_t tid = threadIdx.x, wave = tid >> 6;
    const uint32_t wm = wave & (TY::WM - 1u), wn = wave / TY::WM;
    const uint32_t l_lo = tid & 15u, l_hi = (tid & 63u) >> 4;
    const uint32_t row = tid >> 2, q = tid & 3u;

    const uint32_t total = p.meta[META_AUX + AIDX + TY::TIER];
    if (total == 0u) return;
    const uint32_t* tpre = p.meta + META_TP + TY::TIER * kMaxExperts;
    uint32_t* counter = p.meta + META_AUX + 8u + AIDX + TY::TIER;
    const uint32_t Kd = G1 ? p.H : p.I;
    const uint32_t N  = G1 ? p.I : p.H;
    const uint32_t ntiles = G1 ? p.nt1 : p.nt2;

    for (uint32_t i = blockIdx.x; i < total;) {
        Sched s;
        decode_tile<TY::BM, TY::BN_OUT>(p, tpre, i, ntiles, s);
        s.n_val = umin(TY::BN_OUT, N - s.n0);

        const __hip_bfloat16* aBase = G1 ? (p.permuted_x + (size_t)s.aoff * p.H)
                                         : (p.act + (size_t)s.aoff * p.I);
        const __hip_bfloat16* bGate = G1 ? (p.gate_up + (size_t)s.g * (2u * (size_t)p.I) * p.H + (size_t)s.n0 * p.H)
                                         : (p.down + (size_t)s.g * p.H * p.I + (size_t)s.n0 * p.I);
        const __hip_bfloat16* bUp   = G1 ? (bGate + (size_t)p.I * p.H)
                                         : (bGate + 64u * (size_t)p.I);

        f32x4 acc[TY::NA][TY::MTK][TY::NTN];
#pragma unroll
        for (uint32_t n = 0; n < TY::NA; ++n)
#pragma unroll
            for (uint32_t x = 0; x < TY::MTK; ++x)
#pragma unroll
                for (uint32_t y = 0; y < TY::NTN; ++y) acc[n][x][y] = {0.f, 0.f, 0.f, 0.f};

        auto run_kk = [&](const uint16_t* sa, const uint16_t* sb, uint32_t kk) {
            s16x4 a[TY::MTK];
            s16x4 b[TY::NA][TY::NTN];
#pragma unroll
            for (uint32_t x = 0; x < TY::MTK; ++x)
                a[x] = *reinterpret_cast<const s16x4*>(
                    sa + (wm * TY::MTK * 16u + x * 16u + l_lo) * TY::AP + kk * 16u + l_hi * 4u);
#pragma unroll
            for (uint32_t n = 0; n < TY::NA; ++n)
#pragma unroll
                for (uint32_t y = 0; y < TY::NTN; ++y) {
                    const uint32_t col = wn * TY::NTN * 16u + y * 16u + l_lo;
                    b[n][y] = *reinterpret_cast<const s16x4*>(sb + (n * 64u + col) * TY::BP + kk * 16u + l_hi * 4u);
                }
#pragma unroll
            for (uint32_t n = 0; n < TY::NA; ++n)
#pragma unroll
                for (uint32_t x = 0; x < TY::MTK; ++x)
#pragma unroll
                    for (uint32_t y = 0; y < TY::NTN; ++y)
                        acc[n][x][y] = gfx936::mma_bf16_16x16x16(a[x], b[n][y], acc[n][x][y]);
        };

        const bool fast = s.m_rem == TY::BM && s.n_val == TY::BN_OUT && (Kd & 31u) == 0u && p.aligned != 0u;
        const uint32_t k_iters = (Kd + 31u) >> 5;

        if (fast) {
            const __hip_bfloat16* ap  = aBase + (size_t)(row & (TY::BM - 1u)) * Kd + q * 8u;
            const __hip_bfloat16* bp0 = bGate + (size_t)row * Kd + q * 8u;
            const __hip_bfloat16* bp1 = bUp   + (size_t)row * Kd + q * 8u;
            uint4 ra0 = *reinterpret_cast<const uint4*>(ap);
            uint4 rb0 = *reinterpret_cast<const uint4*>(bp0);
            uint4 rb1 = *reinterpret_cast<const uint4*>(bp1);
            if (row < TY::BM) st_u4_p36(lds + row * TY::AP, q, ra0);
            st_u4_p36(lds + TY::A_STAGE + row * TY::BP, q, rb0);
            st_u4_p36(lds + TY::A_STAGE + (row + 64u) * TY::BP, q, rb1);
            __syncthreads();

            for (uint32_t it = 0; it < k_iters; ++it) {
                const uint32_t buf = it & 1u;
                const bool more = (it + 1u) < k_iters;
                if (more) {
                    ap += 32u; bp0 += 32u; bp1 += 32u;
                    ra0 = *reinterpret_cast<const uint4*>(ap);
                    rb0 = *reinterpret_cast<const uint4*>(bp0);
                    rb1 = *reinterpret_cast<const uint4*>(bp1);
                }
                const uint16_t* sa = lds + buf * TY::STAGE;
                const uint16_t* sb = sa + TY::A_STAGE;
                run_kk(sa, sb, 0u);
                run_kk(sa, sb, 1u);
                if (more) {
                    uint16_t* dst = lds + (buf ^ 1u) * TY::STAGE;
                    if (row < TY::BM) st_u4_p36(dst + row * TY::AP, q, ra0);
                    st_u4_p36(dst + TY::A_STAGE + row * TY::BP, q, rb0);
                    st_u4_p36(dst + TY::A_STAGE + (row + 64u) * TY::BP, q, rb1);
                }
                __syncthreads();
            }
        } else {
            const bool vec_ok = p.aligned != 0u;
            small_load_edge<TY>(aBase, bGate, bUp, Kd, s.m_rem, s.n_val, 0u, vec_ok, lds);
            __syncthreads();
            for (uint32_t it = 0; it < k_iters; ++it) {
                const uint32_t buf = it & 1u;
                if ((it + 1u) < k_iters)
                    small_load_edge<TY>(aBase, bGate, bUp, Kd, s.m_rem, s.n_val, (it + 1u) * 32u,
                                        vec_ok, lds + (buf ^ 1u) * TY::STAGE);
                const uint16_t* sa = lds + buf * TY::STAGE;
                const uint16_t* sb = sa + TY::A_STAGE;
                run_kk(sa, sb, 0u);
                run_kk(sa, sb, 1u);
                __syncthreads();
            }
        }

        if constexpr (G1) {
#pragma unroll
            for (uint32_t x = 0; x < TY::MTK; ++x) {
                const uint32_t r = wm * TY::MTK * 16u + x * 16u + l_lo;
                if (r < s.m_rem) {
                    uint16_t* c = reinterpret_cast<uint16_t*>(p.act) + (size_t)(s.aoff + r) * p.I + s.n0;
#pragma unroll
                    for (uint32_t y = 0; y < TY::NTN; ++y) {
                        const uint32_t col0 = wn * TY::NTN * 16u + y * 16u + l_hi;
#pragma unroll
                        for (uint32_t e = 0; e < 4u; ++e) {
                            const uint32_t col = col0 + e * 4u;
                            if (col < s.n_val) {
                                const float g = gfx936::bf16_to_f32(gfx936::f32_to_bf16_rn(acc[0][x][y][e]));
                                const float u = gfx936::bf16_to_f32(gfx936::f32_to_bf16_rn(acc[1][x][y][e]));
                                c[col] = gfx936::f32_to_bf16_rn(u * (g / (1.0f + expf(-g))));
                            }
                        }
                    }
                }
            }
        } else {
            uint32_t* s_tok = reinterpret_cast<uint32_t*>(lds);
            float* s_w = reinterpret_cast<float*>(s_tok + TY::BM);
            if (tid < TY::BM) {
                const bool ok = tid < s.m_rem;
                s_tok[tid] = ok ? (uint32_t)p.sorted_tok[s.aoff + tid] : 0u;
                s_w[tid]   = ok ? p.sorted_w[s.aoff + tid] : 0.f;
            }
            __syncthreads();
#pragma unroll
            for (uint32_t x = 0; x < TY::MTK; ++x) {
                const uint32_t r = wm * TY::MTK * 16u + x * 16u + l_lo;
                if (r < s.m_rem) {
                    const uint32_t tok = s_tok[r];
                    const float w = s_w[r];
                    float* o = p.out_f32 + (size_t)tok * p.H + s.n0;
#pragma unroll
                    for (uint32_t y = 0; y < TY::NTN; ++y) {
                        const uint32_t col0 = wn * TY::NTN * 16u + y * 16u + l_hi;
#pragma unroll
                        for (uint32_t e = 0; e < 4u; ++e) {
                            const uint32_t col = col0 + e * 4u;
                            if (col < s.n_val) {
                                const uint16_t b = gfx936::f32_to_bf16_rn(acc[0][x][y][e] * w);
                                atomicAdd(&o[col], gfx936::bf16_to_f32(b));
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        uint32_t* s_next = reinterpret_cast<uint32_t*>(lds);
        if (tid == 0u) *s_next = atomicAdd(counter, 1u);
        __syncthreads();
        i = *s_next;
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Wide BK=64 tiers (W128 / W256, 512 thr, XOR-swizzled 49/64 KB LDS, ds_read_b128, scr=0)
//   G1: BN_OUT = 128 act cols (128 gate rows + 128 up rows = 256 B rows in LDS)
//   G2: BN_OUT = 256 down cols (256 B rows in LDS)
// ---------------------------------------------------------------------------
template <uint32_t BM_, uint32_t WM_CNT_, uint32_t WN_CNT_, bool G1_>
struct WideTile64 {
    static constexpr uint32_t BM     = BM_;
    static constexpr uint32_t BN_B   = 256u;                 // total B rows in LDS (always 256!)
    static constexpr uint32_t BN_OUT = G1_ ? 128u : 256u;    // logical output N columns per tile
    static constexpr uint32_t WM_CNT = WM_CNT_;
    static constexpr uint32_t WN_CNT = WN_CNT_;
    static constexpr uint32_t MTK    = BM_ / (WM_CNT_ * 16u);   // always 4
    static constexpr uint32_t NTN    = BN_B / (WN_CNT_ * 16u);  // 4 for W128, 8 for W256
    static constexpr uint32_t NA     = BM_ / 64u;               // 2 for W128, 4 for W256
    static constexpr bool G1         = G1_;
    static constexpr uint32_t TIER   = (BM_ == 128u) ? 2u : 3u;
    static constexpr uint32_t GRID   = (BM_ == 128u) ? kGridW128 : kGridW256;
    static constexpr uint32_t A_ST   = BM_ * 64u;
    static constexpr uint32_t B_ST   = BN_B * 64u;              // 16384 bf16 = 32,768 B
    static constexpr uint32_t LDS_EL = A_ST + B_ST;             // 49,152 B or 65,536 B

    static_assert(WM_CNT_ * WN_CNT_ == 8u, "512 thr = 8 waves");
    static_assert(MTK == 4u, "MTK == 4");
    static_assert(LDS_EL * 2u <= 65536u, "LDS <= 64 KB");
};
using G1W128 = WideTile64<128, 2, 4, true>;
using G1W256 = WideTile64<256, 4, 2, true>;
using G2W128 = WideTile64<128, 2, 4, false>;
using G2W256 = WideTile64<256, 4, 2, false>;

template <typename TY>
__device__ __forceinline__ void wide_load_edge(const __hip_bfloat16* __restrict__ aBase,
                                               const __hip_bfloat16* __restrict__ bGate,
                                               const __hip_bfloat16* __restrict__ bUp,
                                               uint32_t tid, uint32_t Kd, uint32_t m_rem,
                                               uint32_t n_val, uint32_t k0, bool vec_ok,
                                               uint16_t* __restrict__ lds) {
    const uint32_t row64 = tid >> 3, q8 = tid & 7u, k = k0 + q8 * 8u;
    const uint32_t krem = Kd - umin(Kd, k);
    const uint16_t* a = reinterpret_cast<const uint16_t*>(aBase);
#pragma unroll
    for (uint32_t pr = 0; pr < TY::NA; ++pr) {
        const uint32_t r = row64 + pr * 64u;
        const uint4 v = load8(a + (size_t)r * Kd + k, r < m_rem, krem, vec_ok);
        *reinterpret_cast<uint4*>(lds + r * 64u + swz8(r, q8) * 8u) = v;
    }
    const uint16_t* bg = reinterpret_cast<const uint16_t*>(bGate);
    const uint16_t* bu = reinterpret_cast<const uint16_t*>(bUp);
    if constexpr (TY::G1) {
#pragma unroll
        for (uint32_t pr = 0; pr < 2u; ++pr) {
            const uint32_t r = row64 + pr * 64u;
            const uint4 vg = load8(bg + (size_t)r * Kd + k, r < n_val, krem, vec_ok);
            const uint4 vu = load8(bu + (size_t)r * Kd + k, r < n_val, krem, vec_ok);
            *reinterpret_cast<uint4*>(lds + TY::A_ST + r * 64u + swz8(r, q8) * 8u) = vg;
            *reinterpret_cast<uint4*>(lds + TY::A_ST + (r + 128u) * 64u + swz8(r + 128u, q8) * 8u) = vu;
        }
    } else {
#pragma unroll
        for (uint32_t pr = 0; pr < 4u; ++pr) {
            const uint32_t r = row64 + pr * 64u;
            const uint4 v = load8(bg + (size_t)r * Kd + k, r < n_val, krem, vec_ok);
            *reinterpret_cast<uint4*>(lds + TY::A_ST + r * 64u + swz8(r, q8) * 8u) = v;
        }
    }
}

template <typename TY>
__global__ void moe_wide_gemm_bk64_kernel(MoeArgs p) {
    constexpr bool G1 = TY::G1;
    constexpr uint32_t NTN = TY::NTN;
    constexpr uint32_t HALF_NTN = NTN >> 1;
    constexpr uint32_t A_ST = TY::A_ST;
    constexpr uint32_t META_TP = G1 ? META_TP1 : META_TP2;
    constexpr uint32_t AIDX = G1 ? 0u : 4u;
    __shared__ __attribute__((aligned(16))) uint16_t lds[TY::LDS_EL];

    uint32_t tid = threadIdx.x;
    asm volatile("" : "+v"(tid));   // prevent LLVM default-256 launch-bounds folding on 512 thr

    const uint32_t wave = tid >> 6;
    const uint32_t wm = wave & (TY::WM_CNT - 1u);
    const uint32_t wn = wave / TY::WM_CNT;
    const uint32_t l_lo = tid & 15u, l_hi = (tid & 63u) >> 4;
    const uint32_t row64 = tid >> 3, q8 = tid & 7u;

    const uint32_t total = p.meta[META_AUX + AIDX + TY::TIER];
    if (total == 0u) return;
    const uint32_t* tpre = p.meta + META_TP + TY::TIER * kMaxExperts;
    uint32_t* counter = p.meta + META_AUX + 8u + AIDX + TY::TIER;
    const uint32_t Kd = G1 ? p.H : p.I;
    const uint32_t N  = G1 ? p.I : p.H;
    const uint32_t ntiles = G1 ? p.nt1_wide : p.nt2_wide;

    // Invariant LDS store offsets (scalar -> zero stack arrays!)
    const uint32_t stA0 = (row64 +   0u) * 64u + swz8(row64 +   0u, q8) * 8u;
    const uint32_t stA1 = (row64 +  64u) * 64u + swz8(row64 +  64u, q8) * 8u;
    const uint32_t stA2 = (row64 + 128u) * 64u + swz8(row64 + 128u, q8) * 8u;
    const uint32_t stA3 = (row64 + 192u) * 64u + swz8(row64 + 192u, q8) * 8u;
    const uint32_t stB0 = A_ST + stA0;
    const uint32_t stB1 = A_ST + stA1;
    const uint32_t stB2 = A_ST + stA2;
    const uint32_t stB3 = A_ST + stA3;

    // Invariant LDS read offsets for A (4 rows/wave, sequential-K k = kk*16 + l_hi*4 + 0..3):
    //   q8(kk) = (kk<<1) | (l_hi>>1), sub4 = (l_hi&1)*4 -> swz8(r, q8(kk))*8 == (swz8(r, l_hi>>1)*8) ^ (kk*16u)!
    //   Exact sequential K-order matches v_mmac golden bit-for-bit with ZERO bank conflicts!
    const uint32_t q_rd = l_hi >> 1, sub_rd = (l_hi & 1u) * 4u;
    const uint32_t rA0 = wm * 64u + l_lo;
    const uint32_t oA0 = (rA0 +  0u) * 64u + swz8(rA0 +  0u, q_rd) * 8u + sub_rd;
    const uint32_t oA1 = (rA0 + 16u) * 64u + swz8(rA0 + 16u, q_rd) * 8u + sub_rd;
    const uint32_t oA2 = (rA0 + 32u) * 64u + swz8(rA0 + 32u, q_rd) * 8u + sub_rd;
    const uint32_t oA3 = (rA0 + 48u) * 64u + swz8(rA0 + 48u, q_rd) * 8u + sub_rd;

    // Invariant LDS read offsets for B:
    //   G1: first HALF_NTN from gate rows [0..127], second HALF_NTN from up rows [128..255]
    //       at the EXACT same act column wn * (HALF_NTN*16) + sub_y * 16 + l_lo!
    //   G2: all NTN from down rows [0..255] at wn * (NTN*16) + y * 16 + l_lo!
    const uint32_t half_act = HALF_NTN * 16u;
    const uint32_t rB_base = G1 ? (wn * half_act + l_lo) : (wn * (NTN * 16u) + l_lo);
    auto b_row_for = [&](uint32_t y) -> uint32_t {
        if constexpr (G1) {
            return (y < HALF_NTN) ? (rB_base + y * 16u) : (128u + rB_base + (y - HALF_NTN) * 16u);
        } else {
            return rB_base + y * 16u;
        }
    };
    const uint32_t rB0 = b_row_for(0u), rB1 = b_row_for(1u), rB2 = b_row_for(2u), rB3 = b_row_for(3u);
    const uint32_t rB4 = (NTN > 4u) ? b_row_for(4u) : 0u;
    const uint32_t rB5 = (NTN > 4u) ? b_row_for(5u) : 0u;
    const uint32_t rB6 = (NTN > 4u) ? b_row_for(6u) : 0u;
    const uint32_t rB7 = (NTN > 4u) ? b_row_for(7u) : 0u;

    const uint32_t oB0 = A_ST + rB0 * 64u + swz8(rB0, q_rd) * 8u + sub_rd;
    const uint32_t oB1 = A_ST + rB1 * 64u + swz8(rB1, q_rd) * 8u + sub_rd;
    const uint32_t oB2 = A_ST + rB2 * 64u + swz8(rB2, q_rd) * 8u + sub_rd;
    const uint32_t oB3 = A_ST + rB3 * 64u + swz8(rB3, q_rd) * 8u + sub_rd;
    const uint32_t oB4 = A_ST + rB4 * 64u + swz8(rB4, q_rd) * 8u + sub_rd;
    const uint32_t oB5 = A_ST + rB5 * 64u + swz8(rB5, q_rd) * 8u + sub_rd;
    const uint32_t oB6 = A_ST + rB6 * 64u + swz8(rB6, q_rd) * 8u + sub_rd;
    const uint32_t oB7 = A_ST + rB7 * 64u + swz8(rB7, q_rd) * 8u + sub_rd;

    for (uint32_t i = blockIdx.x; i < total;) {
        Sched s;
        decode_tile<TY::BM, TY::BN_OUT>(p, tpre, i, ntiles, s);
        s.n_val = umin(TY::BN_OUT, N - s.n0);

        const __hip_bfloat16* aBase = G1 ? (p.permuted_x + (size_t)s.aoff * p.H)
                                         : (p.act + (size_t)s.aoff * p.I);
        const __hip_bfloat16* bGate = G1 ? (p.gate_up + (size_t)s.g * (2u * (size_t)p.I) * p.H + (size_t)s.n0 * p.H)
                                         : (p.down + (size_t)s.g * p.H * p.I + (size_t)s.n0 * p.I);
        const __hip_bfloat16* bUp   = G1 ? (bGate + (size_t)p.I * p.H)
                                         : (bGate + 128u * (size_t)p.I);

        f32x4 acc[4][NTN];
#pragma unroll
        for (int x = 0; x < 4; ++x)
#pragma unroll
            for (uint32_t y = 0; y < NTN; ++y) acc[x][y] = {0.f, 0.f, 0.f, 0.f};

        auto run_kk = [&](uint32_t xk) {
            const s16x4 a0 = *reinterpret_cast<const s16x4*>(lds + (oA0 ^ xk));
            const s16x4 a1 = *reinterpret_cast<const s16x4*>(lds + (oA1 ^ xk));
            const s16x4 a2 = *reinterpret_cast<const s16x4*>(lds + (oA2 ^ xk));
            const s16x4 a3 = *reinterpret_cast<const s16x4*>(lds + (oA3 ^ xk));
            const uint32_t bo[8] = {oB0 ^ xk, oB1 ^ xk, oB2 ^ xk, oB3 ^ xk,
                                    oB4 ^ xk, oB5 ^ xk, oB6 ^ xk, oB7 ^ xk};
            s16x4 b0 = *reinterpret_cast<const s16x4*>(lds + bo[0]);
            s16x4 b1 = *reinterpret_cast<const s16x4*>(lds + bo[1]);
#pragma unroll
            for (uint32_t y = 0; y < NTN; ++y) {
                const s16x4 bv = (y & 1u) ? b1 : b0;
                if (y + 2u < NTN) {
                    const s16x4 bnxt = *reinterpret_cast<const s16x4*>(lds + bo[y + 2u]);
                    if (y & 1u) b1 = bnxt; else b0 = bnxt;
                }
                acc[0][y] = gfx936::mma_bf16_16x16x16(a0, bv, acc[0][y]);
                acc[1][y] = gfx936::mma_bf16_16x16x16(a1, bv, acc[1][y]);
                acc[2][y] = gfx936::mma_bf16_16x16x16(a2, bv, acc[2][y]);
                acc[3][y] = gfx936::mma_bf16_16x16x16(a3, bv, acc[3][y]);
            }
        };

        const bool fast = s.m_rem == TY::BM && s.n_val == TY::BN_OUT && (Kd & 63u) == 0u && p.aligned != 0u;
        const uint32_t k_iters = (Kd + 63u) >> 6;

        if (fast) {
            const size_t s64 = (size_t)64u * Kd;
            const __hip_bfloat16* ap  = aBase + (size_t)row64 * Kd + q8 * 8u;
            const __hip_bfloat16* bgp = bGate + (size_t)row64 * Kd + q8 * 8u;
            const __hip_bfloat16* bup = bUp   + (size_t)row64 * Kd + q8 * 8u;

            uint4 ra0 = *reinterpret_cast<const uint4*>(ap);
            uint4 ra1 = *reinterpret_cast<const uint4*>(ap + s64);
            uint4 ra2 = make_uint4(0u, 0u, 0u, 0u), ra3 = make_uint4(0u, 0u, 0u, 0u);
            if constexpr (TY::NA == 4u) {
                ra2 = *reinterpret_cast<const uint4*>(ap + 2u * s64);
                ra3 = *reinterpret_cast<const uint4*>(ap + 3u * s64);
            }
            uint4 rb0 = *reinterpret_cast<const uint4*>(bgp);
            uint4 rb1 = *reinterpret_cast<const uint4*>(bgp + s64);
            uint4 rb2 = *reinterpret_cast<const uint4*>(bup);
            uint4 rb3 = *reinterpret_cast<const uint4*>(bup + s64);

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
                    ap += 64u; bgp += 64u; bup += 64u;
                    ra0 = *reinterpret_cast<const uint4*>(ap);
                    ra1 = *reinterpret_cast<const uint4*>(ap + s64);
                    if constexpr (TY::NA == 4u) {
                        ra2 = *reinterpret_cast<const uint4*>(ap + 2u * s64);
                        ra3 = *reinterpret_cast<const uint4*>(ap + 3u * s64);
                    }
                    rb0 = *reinterpret_cast<const uint4*>(bgp);
                    rb1 = *reinterpret_cast<const uint4*>(bgp + s64);
                    rb2 = *reinterpret_cast<const uint4*>(bup);
                    rb3 = *reinterpret_cast<const uint4*>(bup + s64);
                }
                run_kk(0u);
                run_kk(16u);
                run_kk(32u);
                run_kk(48u);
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
            const bool vec_ok = p.aligned != 0u;
            for (uint32_t it = 0; it < k_iters; ++it) {
                wide_load_edge<TY>(aBase, bGate, bUp, tid, Kd, s.m_rem, s.n_val, it * 64u, vec_ok, lds);
                __syncthreads();
                run_kk(0u);
                run_kk(16u);
                run_kk(32u);
                run_kk(48u);
                __syncthreads();
            }
        }

        if constexpr (G1) {
            // Fused SwiGLU epilogue: act[row, n0 + col] = bf16(bf16(up) * silu(bf16(gate)))
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                uint32_t xr = (uint32_t)x;
                asm volatile("" : "+v"(xr));
                const uint32_t r = wm * 64u + xr * 16u + l_lo;
                if (r < s.m_rem) {
                    uint16_t* c = reinterpret_cast<uint16_t*>(p.act) + (size_t)(s.aoff + r) * p.I + s.n0;
#pragma unroll
                    for (uint32_t y = 0; y < HALF_NTN; ++y) {
                        uint32_t yr = y;
                        asm volatile("" : "+v"(yr));
                        const uint32_t col0 = wn * half_act + yr * 16u + l_hi;
#pragma unroll
                        for (uint32_t e = 0; e < 4u; ++e) {
                            const uint32_t col = col0 + e * 4u;
                            if (col < s.n_val) {
                                const float g = gfx936::bf16_to_f32(gfx936::f32_to_bf16_rn(acc[x][y][e]));
                                const float u = gfx936::bf16_to_f32(gfx936::f32_to_bf16_rn(acc[x][y + HALF_NTN][e]));
                                c[col] = gfx936::f32_to_bf16_rn(u * (g / (1.0f + expf(-g))));
                            }
                        }
                    }
                }
            }
        } else {
            // Fused weight + bf16 + atomic reduce epilogue (barrier BEFORE reusing lds!)
            __syncthreads();
            uint32_t* s_tok = reinterpret_cast<uint32_t*>(lds);
            float* s_w = reinterpret_cast<float*>(s_tok + TY::BM);
            if (tid < TY::BM) {
                const bool ok = tid < s.m_rem;
                s_tok[tid] = ok ? (uint32_t)p.sorted_tok[s.aoff + tid] : 0u;
                s_w[tid]   = ok ? p.sorted_w[s.aoff + tid] : 0.f;
            }
            __syncthreads();
#pragma unroll
            for (int x = 0; x < 4; ++x) {
                uint32_t xr = (uint32_t)x;
                asm volatile("" : "+v"(xr));
                const uint32_t r = wm * 64u + xr * 16u + l_lo;
                if (r < s.m_rem) {
                    const uint32_t tok = s_tok[r];
                    const float w = s_w[r];
                    float* o = p.out_f32 + (size_t)tok * p.H + s.n0;
#pragma unroll
                    for (uint32_t y = 0; y < NTN; ++y) {
                        uint32_t yr = y;
                        asm volatile("" : "+v"(yr));
                        const uint32_t col0 = wn * (NTN * 16u) + yr * 16u + l_hi;
#pragma unroll
                        for (uint32_t e = 0; e < 4u; ++e) {
                            const uint32_t col = col0 + e * 4u;
                            if (col < s.n_val) {
                                const uint16_t b = gfx936::f32_to_bf16_rn(acc[x][y][e] * w);
                                atomicAdd(&o[col], gfx936::bf16_to_f32(b));
                            }
                        }
                    }
                }
            }
        }
        __syncthreads();
        uint32_t* s_next = reinterpret_cast<uint32_t*>(lds);
        if (tid == 0u) *s_next = atomicAdd(counter, 1u);
        __syncthreads();
        i = *s_next;
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// 4) Cast out_f32 -> out (bf16) and re-zero out_f32 in place for next call
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads) moe_cast_and_zero_kernel(MoeArgs p) {
    const uint32_t n = (p.T * p.H) >> 2, step = gridDim.x * kThreads;
    float4* src = reinterpret_cast<float4*>(p.out_f32);
    uint2* dst = reinterpret_cast<uint2*>(p.out);
    const float4 zero = {0.f, 0.f, 0.f, 0.f};
    for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < n; i += step) {
        const float4 v = src[i];
        uint2 o;
        o.x = (uint32_t)gfx936::f32_to_bf16_rn(v.x) | ((uint32_t)gfx936::f32_to_bf16_rn(v.y) << 16);
        o.y = (uint32_t)gfx936::f32_to_bf16_rn(v.z) | ((uint32_t)gfx936::f32_to_bf16_rn(v.w) << 16);
        dst[i] = o;
        src[i] = zero;
    }
}

// ---------------------------------------------------------------------------
// Host launcher: no sync, no allocation, everything on caller's HIP stream
// ---------------------------------------------------------------------------
template <typename TY>
static inline hipError_t launch_small(hipStream_t stream, const MoeArgs& p, uint32_t grid) {
    moe_small_gemm_kernel<TY><<<grid, kThreads, 0, stream>>>(p);
    return hipGetLastError();
}

template <typename TY>
static inline hipError_t launch_wide(hipStream_t stream, const MoeArgs& p) {
    moe_wide_gemm_bk64_kernel<TY><<<TY::GRID, 512, 0, stream>>>(p);
    return hipGetLastError();
}

hipError_t moe_run(const MoeArgs& p, hipStream_t stream) {
    if (p.T == 0u || p.K == 0u) return hipSuccess;
    constexpr uint32_t kHistBlocks = 128;
    const uint32_t tk = p.T * p.K;
    const uint32_t nb4 = (p.T * p.H / 4u + kThreads - 1u) / kThreads;
    const uint32_t nblk = kHistBlocks < (tk + kThreads - 1u) / kThreads ? kHistBlocks
                                                                      : (tk + kThreads - 1u) / kThreads;
    const uint32_t ncast = 2048u < nb4 ? 2048u : nb4;
    hipError_t e_;
    if ((e_ = hipMemsetAsync(p.meta + META_COUNTS, 0, kMaxExperts * sizeof(uint32_t), stream)) != hipSuccess)
        return e_;
    moe_histogram_kernel<<<nblk, kThreads, 0, stream>>>(p);
    if ((e_ = hipGetLastError()) != hipSuccess) return e_;
    moe_scan_meta_kernel<<<1, kThreads, 0, stream>>>(p);
    if ((e_ = hipGetLastError()) != hipSuccess) return e_;
    moe_scatter_meta_kernel<<<nblk, kThreads, 0, stream>>>(p);
    if ((e_ = hipGetLastError()) != hipSuccess) return e_;
    moe_gather_x_kernel<<<tk, kThreads, 0, stream>>>(p);
    if ((e_ = hipGetLastError()) != hipSuccess) return e_;
    // 2) fused GEMM1 + SwiGLU (4 M-tile tiers: T16, T64, W128, W256)
    if ((e_ = launch_small<G1T16>(stream, p, kGridT16)) != hipSuccess) return e_;
    if ((e_ = launch_small<G1T64>(stream, p, kGridT64)) != hipSuccess) return e_;
    if ((e_ = launch_wide<G1W128>(stream, p)) != hipSuccess) return e_;
    if ((e_ = launch_wide<G1W256>(stream, p)) != hipSuccess) return e_;
    // 3) fused GEMM2 + weight + reduce (4 M-tile tiers: T16, T64, W128, W256)
    if ((e_ = launch_small<G2T16>(stream, p, kGridT16)) != hipSuccess) return e_;
    if ((e_ = launch_small<G2T64>(stream, p, kGridT64)) != hipSuccess) return e_;
    if ((e_ = launch_wide<G2W128>(stream, p)) != hipSuccess) return e_;
    if ((e_ = launch_wide<G2W256>(stream, p)) != hipSuccess) return e_;
    // 4) bf16 cast + in-place f32 re-zero
    moe_cast_and_zero_kernel<<<ncast, kThreads, 0, stream>>>(p);
    return hipGetLastError();
}

} // namespace moe
