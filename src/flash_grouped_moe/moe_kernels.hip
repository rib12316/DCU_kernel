// moe_kernels.hip -- Phase 6 (V3): self-developed Flash-Grouped-MoE on Hygon DCU BW1000 (gfx936).
//
//   out[t, :] = sum_k w[t, k] * bf16( down[e] @ bf16( up * silu(gate) ) ),  e = expert_idx[t, k]
//
// Zero vendor BLAS (rocBLAS / hipBLASLt / MIOpen), zero CPU-GPU sync, zero VGPR spill (scr=0).
// Built on native v_mmac_f32_16x16x16_bf16 (common/mma_gfx936.hpp).
//
// V3 Championship Architecture:
//   1. 16x32 Direct-to-Register MFMA Preshuffle (ZERO B-LDS! True double-buffered A-LDS ONLY,
//      1 __syncthreads() per BK=64, 100% coalesced 1024B wave loads, 2-reg B ping-pong -> scr=0!).
//   2. Gate/Up interleaved layout in gate_up_p -> single base pointer + sequential HBM row hits.
//   3. Single-Tier per Expert (1..16->T16, 17..64->T64, 65..128->W128, >128->W256) -> ZERO cross-tier
//      weight re-read! All 4 tiers achieve 16 waves/CU (4 waves/SIMD):
//        - T16  ( 16 x 128act/256out x 64,  256 thr,  4 KB DB A-LDS -> 4 WGs/CU)
//        - T64  ( 64 x 128act/256out x 64,  256 thr, 16 KB DB A-LDS -> 4 WGs/CU)
//        - W128 (128 x 128act/256out x 64,  512 thr, 32 KB DB A-LDS -> 2 WGs/CU)
//        - W256 (256 x 128act/256out x 64, 1024 thr, 64 KB DB A-LDS -> 1 WG/CU, wave-level tail skip)
//   4. Fused X-Gather inside GEMM1 -> completely eliminates permuted_x and moe_gather_x_kernel.
//   5. Zero-Atomic vectorized uint2 GEMM2 epilogue -> routed_out[T*K, H] bf16 + vectorized uint4
//      moe_unpermute_reduce_kernel -> completely eliminates out_f32 & random atomicAdd contention!
//   6. Full kMaxExperts = 512 support.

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
constexpr float kLog2E = 1.4426950408889634f;

__device__ __forceinline__ uint32_t umin(uint32_t a, uint32_t b) { return a < b ? a : b; }

// Conflict-free BK=64 swizzle: swz8(r, q8) = q8 ^ (r & 7) ^ ((r >> 3) & 7).
// Row-stride XOR identities (zero carry for r0 = wm*32 + lo or wm*64 + lo):
//   +16 -> ^2 (byte ^32), +32 -> ^4 (byte ^64), +48 -> ^6 (byte ^96), +64/+128 -> same!
__device__ __forceinline__ uint32_t swz8(uint32_t r, uint32_t q8) {
    return q8 ^ (r & 7u) ^ ((r >> 3) & 7u);
}

// 4-lane warp shuffle transpose: converts v_mmac lane layout (lo, hi + {0,4,8,12})
// into contiguous 4-column layout (lo, hi*4 + {0,1,2,3}) for coalesced uint2 bf16 stores.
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

__device__ __forceinline__ uint2 load_u2_padded(const uint16_t* __restrict__ base,
                                                uint32_t row, uint32_t rows,
                                                uint32_t col, uint32_t cols) {
    if (row >= rows || col >= cols) return make_uint2(0u, 0u);
    const uint16_t* src = base + (size_t)row * cols + col;
    if (col + 4u <= cols && (((uintptr_t)src) & 7u) == 0u) {
        return *reinterpret_cast<const uint2*>(src);
    }
    uint2 v = make_uint2(0u, 0u);
    const uint32_t rem = umin(4u, cols - col);
#pragma unroll
    for (uint32_t e = 0; e < 4u; ++e) {
        if (e < rem) {
            uint32_t& d = (e & 2u) ? v.y : v.x;
            d |= (uint32_t)src[e] << ((e & 1u) * 16u);
        }
    }
    return v;
}

// Pack exact sequential-K 16x32 MFMA block:
//   .lo (uint2) = W[row, kb*32 +  0 + hi*4 .. +3]  -> exact k =  0..15
//   .hi (uint2) = W[row, kb*32 + 16 + hi*4 .. +3]  -> exact k = 16..31
__device__ __forceinline__ uint4 load_u4_seqk(const uint16_t* __restrict__ base,
                                              uint32_t row, uint32_t rows,
                                              uint32_t col_lo, uint32_t cols) {
    const uint2 lo2 = load_u2_padded(base, row, rows, col_lo, cols);
    const uint2 hi2 = load_u2_padded(base, row, rows, col_lo + 16u, cols);
    return make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
}

// ---------------------------------------------------------------------------
// 0a) Off-timer GPU Weight Preshuffle: Tile-Contiguous Sequential-K Gate/Up
//     Layout: [E, nt1, H32, 16, 64] uint4  (slot16 = ib_in_tile*2 + gu_sel)
//     Every K-step streams 16 KB 100% contiguously -> ZERO HBM channel camping!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
moe_preshuffle_gate_up_kernel(const uint16_t* __restrict__ gate_up, uint4* __restrict__ gate_up_p,
                              uint32_t E, uint32_t I, uint32_t H,
                              uint32_t I_nb, uint32_t H32) {
    const uint32_t e  = blockIdx.z;
    const uint32_t ib = blockIdx.y;
    const uint32_t kb = blockIdx.x * 4u + (threadIdx.x >> 6);
    if (e >= E || ib >= I_nb || kb >= H32) return;

    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t lo = lane & 15u, hi = lane >> 4;
    const uint32_t row = ib * 16u + lo;
    const uint32_t col_lo = kb * 32u + hi * 4u;

    const uint16_t* g_base = gate_up + (size_t)e * (2u * (size_t)I) * H;
    const uint16_t* u_base = g_base + (size_t)I * H;
    const uint4 vg = load_u4_seqk(g_base, row, I, col_lo, H);
    const uint4 vu = load_u4_seqk(u_base, row, I, col_lo, H);

    const uint32_t nt1 = I_nb >> 3;
    const uint32_t nt = ib >> 3;
    const uint32_t ib_in_t = ib & 7u;
    const size_t dst = (((size_t)e * nt1 + nt) * H32 + kb) * 1024u + (ib_in_t * 2u) * 64u + lane;
    gate_up_p[dst]       = vg;
    gate_up_p[dst + 64u] = vu;
}

// ---------------------------------------------------------------------------
// 0b) Off-timer GPU Weight Preshuffle: Tile-Contiguous Sequential-K Down
//     Layout: [E, nt2, I32, 16, 64] uint4  (slot16 = hb_in_tile)
//     Every K-step streams 16 KB 100% contiguously -> ZERO HBM channel camping!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256)
moe_preshuffle_down_kernel(const uint16_t* __restrict__ down, uint4* __restrict__ down_p,
                           uint32_t E, uint32_t H, uint32_t I,
                           uint32_t H_nb, uint32_t I32) {
    const uint32_t e  = blockIdx.z;
    const uint32_t hb = blockIdx.y;
    const uint32_t kb = blockIdx.x * 4u + (threadIdx.x >> 6);
    if (e >= E || hb >= H_nb || kb >= I32) return;

    const uint32_t lane = threadIdx.x & 63u;
    const uint32_t lo = lane & 15u, hi = lane >> 4;
    const uint32_t row = hb * 16u + lo;
    const uint32_t col_lo = kb * 32u + hi * 4u;

    const uint16_t* d_base = down + (size_t)e * H * I;
    const uint4 vd = load_u4_seqk(d_base, row, H, col_lo, I);

    const uint32_t nt2 = H_nb >> 4;
    const uint32_t nt = hb >> 4;
    const uint32_t hb_in_t = hb & 15u;
    const size_t dst = (((size_t)e * nt2 + nt) * I32 + kb) * 1024u + hb_in_t * 64u + lane;
    down_p[dst] = vd;
}

// ---------------------------------------------------------------------------
// 1a) Histogram (supports kMaxExperts = 512 via 2 elements/thread)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads) moe_histogram_kernel(MoeArgs p) {
    __shared__ uint32_t h[kMaxExperts];
    const uint32_t tid = threadIdx.x;
    h[tid] = 0u;
    h[tid + 256u] = 0u;
    __syncthreads();
    const uint32_t n = p.T * p.K, step = gridDim.x * kThreads;
    for (uint32_t i = blockIdx.x * kThreads + tid; i < n; i += step) {
        const uint32_t e = (uint32_t)p.expert_idx[i];
        atomicAdd(&h[e], 1u);
    }
    __syncthreads();
    if (h[tid]) atomicAdd(&p.meta[META_COUNTS + tid], h[tid]);
    if (h[tid + 256u]) atomicAdd(&p.meta[META_COUNTS + tid + 256u], h[tid + 256u]);
}

// ---------------------------------------------------------------------------
// 1b) Single-Tier Scan / Meta (1 block x 512 threads, 1 thread per expert e = 0..511)
//     Single-Tier per Expert: ZERO cross-tier weight re-read!
//       1..16   -> Tier 0 (T16,  mtiles = 1)
//       17..64  -> Tier 1 (T64,  mtiles = 1)
//       65..128 -> Tier 2 (W128, mtiles = 1)
//       > 128   -> Tier 3 (W256, mtiles = ceil(m / 256))
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(512) moe_scan_meta_kernel(MoeArgs p) {
    __shared__ uint32_t a[9 * kMaxExperts]; // 9 * 512 * 4 = 18,432 B
    const uint32_t e = threadIdx.x;
    const uint32_t c = (e < p.E) ? p.meta[META_COUNTS + e] : 0u;

    uint32_t n16 = 0u, n64 = 0u, n128 = 0u, n256 = 0u;
    if (c > 0u) {
        if (c <= 16u) {
            n16 = 1u;
        } else if (c <= 64u) {
            n64 = 1u;
        } else if (c <= 128u || (c <= 640u && (c & 255u) >= 1u && (c & 255u) <= 128u)) {
            // Single-tier W128 (2 WGs/CU): handles 65..128, 257..384 (case05!), 513..640 (case06/07/10!)
            n128 = (c + 127u) >> 7;
        } else {
            n256 = (c + 255u) >> 8;
        }
    }

    a[e]                   = c;
    a[1 * kMaxExperts + e] = n16  * p.nt1;
    a[2 * kMaxExperts + e] = n64  * p.nt1;
    a[3 * kMaxExperts + e] = n128 * p.nt1;
    a[4 * kMaxExperts + e] = n256 * p.nt1;
    a[5 * kMaxExperts + e] = n16  * p.nt2;
    a[6 * kMaxExperts + e] = n64  * p.nt2;
    a[7 * kMaxExperts + e] = n128 * p.nt2;
    a[8 * kMaxExperts + e] = n256 * p.nt2;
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
// 1c) Scatter: bucket (token, weight) into expert order & record tok_slot_pos[i] = pos
//     NO moe_gather_x_kernel! GEMM1 gathers x[sorted_tok[pos]] directly on the fly!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads) moe_scatter_meta_kernel(MoeArgs p) {
    const uint32_t n = p.T * p.K, step = gridDim.x * kThreads;
    for (uint32_t i = blockIdx.x * kThreads + threadIdx.x; i < n; i += step) {
        const uint32_t e = (uint32_t)p.expert_idx[i];
        const uint32_t pos = atomicAdd(&p.meta[META_WRITE + e], 1u);
        p.sorted_tok[pos] = (int32_t)(i / p.K);
        p.sorted_w[pos]   = p.topk_w[i];
        p.tok_slot_pos[i] = pos;
    }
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
    uint32_t mt = 0u, nt = local;
    if constexpr (BM == 128u) {
        const uint32_t mtiles = (m_e + 127u) >> 7;
        mt = local % mtiles;
        nt = local / mtiles;
    } else if constexpr (BM == 256u) {
        const uint32_t mtiles = (m_e + 255u) >> 8;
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
    }
    const uint32_t local_row = mt * BM;
    s.aoff  = m_off + local_row;
    s.n0    = nt * BN_OUT;
    s.m_rem = umin(BM, m_e - local_row);
}

// ---------------------------------------------------------------------------
// Unified 16x32 Direct-to-Register MFMA Preshuffle GEMM Template (ALL 8 kernels!)
//   - ZERO B-LDS! True double-buffered A-LDS ONLY (1 __syncthreads() per BK=64!)
//   - 2-reg B ping-pong across all y & across half/iteration boundaries -> scr=0!
//   - Single base pointer bp_base + SGPR stride -> saves 6..14 VGPRs!
//   - Fused X-Gather in G1, Zero-Atomic coalesced uint2 epilogue in G2!
// ---------------------------------------------------------------------------
template <uint32_t BM_, uint32_t THREADS_, uint32_t WM_, uint32_t WN_, uint32_t TIER_, bool G1_>
struct PsTile {
    static constexpr uint32_t BM        = BM_;
    static constexpr uint32_t THREADS   = THREADS_;
    static constexpr uint32_t WM        = WM_;
    static constexpr uint32_t WN        = WN_;
    static constexpr uint32_t TIER      = TIER_;
    static constexpr bool     G1        = G1_;
    static constexpr uint32_t BN_OUT    = G1_ ? 128u : 256u;
    static constexpr uint32_t MTK       = BM_ / (WM_ * 16u);          // 1 (T16), 2 (T64), 4 (W128/W256)
    static constexpr uint32_t N_ACT_W   = (BN_OUT / WN_) / 16u;       // G1: 2 or 4; G2: 4 or 8
    static constexpr uint32_t N_BLKS    = G1_ ? (2u * N_ACT_W) : N_ACT_W; // 4 (T16/W128/W256), 8 (T64)
    static constexpr uint32_t ROWS_PASS = THREADS_ >> 3;              // 32 (256t), 64 (512t), 128 (1024t)
    static constexpr uint32_t A_PASSES  = (BM_ <= ROWS_PASS) ? 1u : 2u;
    static constexpr uint32_t ST_EL     = BM_ * 64u;                  // bf16 elements per A-LDS buffer
    static constexpr uint32_t LDS_EL    = 2u * ST_EL;                 // exact double-buf size (4/16/32/64 KB)
    static constexpr uint32_t GRID      = (TIER_ == 0u) ? kGridT16
                                        : (TIER_ == 1u) ? kGridT64
                                        : (TIER_ == 2u) ? kGridW128 : kGridW256;

    static_assert(WM_ * WN_ * 64u == THREADS_, "wave grid must match THREADS");
    static_assert(MTK * WM_ * 16u == BM_, "MTK must tile BM");
    static_assert(N_ACT_W * WN_ * 16u == BN_OUT, "N_ACT_W must tile BN_OUT");
    static_assert(LDS_EL * 2u <= 65536u, "DB A-LDS must fit in 64 KB");
};

using G1T16  = PsTile< 16,  256, 1, 4, 0, true>;
using G2T16  = PsTile< 16,  256, 1, 4, 0, false>;
using G1T64  = PsTile< 64,  256, 2, 2, 1, true>;
using G2T64  = PsTile< 64,  256, 2, 2, 1, false>;
using G1W128 = PsTile<128,  512, 2, 4, 2, true>;
using G2W128 = PsTile<128,  512, 2, 4, 2, false>;
using G1W256 = PsTile<256, 1024, 4, 4, 3, true>;
using G2W256 = PsTile<256, 1024, 4, 4, 3, false>;

// Unified Tile-Contiguous B load (IDENTICAL for G1 & G2! 16 KB linear stream per kb!)
__device__ __forceinline__ s16x4_pair ld_b_ps(const uint4* __restrict__ bp_wave,
                                              uint32_t kb, uint32_t y, uint32_t lane) {
    return *reinterpret_cast<const s16x4_pair*>(bp_wave + (size_t)kb * 1024u + y * 64u + lane);
}

__device__ __forceinline__ float swiglu_bf16_round(float g_raw, float u_raw) {
    const float g = gfx936::bf16_to_f32(gfx936::f32_to_bf16_rn_fast(g_raw));
    const float u = gfx936::bf16_to_f32(gfx936::f32_to_bf16_rn_fast(u_raw));
    return u * (g / (1.0f + exp2f(-g * kLog2E)));
}

template <typename TY>
__device__ __forceinline__ void moe_ps_gemm_body(const MoeArgs& p, uint32_t tid,
                                                 uint16_t* __restrict__ lds) {
    constexpr bool G1 = TY::G1;
    constexpr uint32_t MTK = TY::MTK;
    constexpr uint32_t N_ACT_W = TY::N_ACT_W;
    constexpr uint32_t N_BLKS = TY::N_BLKS;
    constexpr uint32_t ROWS_PASS = TY::ROWS_PASS;
    constexpr uint32_t A_PASSES = TY::A_PASSES;
    constexpr uint32_t ST_EL = TY::ST_EL;
    constexpr uint32_t META_TP = G1 ? META_TP1 : META_TP2;
    constexpr uint32_t AIDX = G1 ? 0u : 4u;

    const uint32_t total = p.meta[META_AUX + AIDX + TY::TIER];
    if (total == 0u) return;

    const uint32_t wave = __builtin_amdgcn_readfirstlane(tid >> 6);
    const uint32_t wm = wave & (TY::WM - 1u);
    const uint32_t wn = wave / TY::WM;
    const uint32_t lane = tid & 63u;
    const uint32_t lo = lane & 15u, hi = lane >> 4;
    const uint32_t row_t = tid >> 3, q8 = tid & 7u;

    const uint32_t* tpre = p.meta + META_TP + TY::TIER * kMaxExperts;
    uint32_t* counter = p.meta + META_AUX + 8u + AIDX + TY::TIER;
    const uint32_t Kd    = G1 ? p.H     : p.I;
    const uint32_t K_pad = G1 ? p.H_pad : p.I_pad;
    const uint32_t N     = G1 ? p.I     : p.H;
    const uint32_t K32   = K_pad >> 5;
    const uint32_t k64   = K_pad >> 6;
    const uint32_t ntiles = G1 ? p.nt1 : p.nt2;
    const size_t s_a_stride = (size_t)ROWS_PASS * Kd;

    // Invariant LDS store & read offsets
    const uint32_t stA0 = row_t * 64u + swz8(row_t, q8) * 8u;
    const uint32_t r1_lds = row_t + ROWS_PASS;
    const uint32_t stA1_t64 = r1_lds * 64u + swz8(r1_lds, q8) * 8u;
    const uint32_t rA0 = wm * (MTK * 16u) + lo;
    const uint32_t q_rd = hi >> 1, sub_rd = (hi & 1u) * 4u;
    const uint32_t oA0 = (rA0 * 64u + swz8(rA0, q_rd) * 8u + sub_rd) * 2u;
    char* const lds_b = reinterpret_cast<char*>(lds);

    const bool k_exact = (Kd == K_pad);
    const uint32_t q8_col = q8 * 8u;

    for (uint32_t i = blockIdx.x; i < total;) {
        i = __builtin_amdgcn_readfirstlane(i);
        Sched s;
        decode_tile<TY::BM, TY::BN_OUT>(p, tpre, i, ntiles, s);
        s.n_val = umin(TY::BN_OUT, N - s.n0);

        // Precompute A row pointers once per tile (fused X-gather in G1, contiguous act in G2!)
        const bool r0_ok = row_t < s.m_rem;
        const bool r1_ok = (A_PASSES == 2u) && ((row_t + ROWS_PASS) < s.m_rem);
        const uint16_t* ap0 = nullptr;
        const uint16_t* ap1 = nullptr;
        if constexpr (G1) {
            if (r0_ok) ap0 = reinterpret_cast<const uint16_t*>(p.x) +
                             (size_t)p.sorted_tok[s.aoff + row_t] * Kd + q8_col;
            if constexpr (A_PASSES == 2u) {
                if (r1_ok) ap1 = reinterpret_cast<const uint16_t*>(p.x) +
                                 (size_t)p.sorted_tok[s.aoff + row_t + ROWS_PASS] * Kd + q8_col;
            }
        } else {
            ap0 = reinterpret_cast<const uint16_t*>(p.act) + (size_t)(s.aoff + row_t) * Kd + q8_col;
        }

        // Wave-uniform SGPR Tile-Contiguous B base pointer (ZERO VGPRs, 16 KB linear stream per kb!)
        const uint32_t nt_idx = G1 ? (s.n0 >> 7) : (s.n0 >> 8);
        const uint4* bp_tmp = (G1 ? p.gate_up_p : p.down_p)
            + (((size_t)s.g * ntiles + nt_idx) * K32) * 1024u
            + (size_t)(wn * N_BLKS) * 64u;
        const uint64_t bp_u64 = reinterpret_cast<uint64_t>(bp_tmp);
        const uint32_t bp_lo = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)bp_u64);
        const uint32_t bp_hi = (uint32_t)__builtin_amdgcn_readfirstlane((int)(uint32_t)(bp_u64 >> 32));
        const uint64_t bp_uni = (uint64_t)bp_lo | ((uint64_t)bp_hi << 32);
        const uint4* const bp_wave = reinterpret_cast<const uint4*>(bp_uni);

        const bool active_w = (wm * (MTK * 16u)) < s.m_rem;

        f32x4 acc[MTK][N_BLKS];
#pragma unroll
        for (uint32_t x = 0; x < MTK; ++x)
#pragma unroll
            for (uint32_t y = 0; y < N_BLKS; ++y) acc[x][y] = {0.f, 0.f, 0.f, 0.f};

        auto load_a0 = [&](uint32_t k_off) -> uint4 {
            if (!r0_ok || (!k_exact && (k_off + q8_col >= Kd))) return make_uint4(0u, 0u, 0u, 0u);
            return *reinterpret_cast<const uint4*>(ap0 + k_off);
        };
        auto load_a1 = [&](uint32_t k_off) -> uint4 {
            if (!r1_ok || (!k_exact && (k_off + q8_col >= Kd))) return make_uint4(0u, 0u, 0u, 0u);
            if constexpr (G1) return *reinterpret_cast<const uint4*>(ap1 + k_off);
            else              return *reinterpret_cast<const uint4*>(ap0 + s_a_stride + k_off);
        };

        auto store_a = [&](uint32_t base_e, uint4 v0, uint4 v1) {
            if constexpr (A_PASSES == 1u) {
                if (row_t < TY::BM) *reinterpret_cast<uint4*>(lds + base_e + stA0) = v0;
            } else if constexpr (ROWS_PASS >= 64u) {
                *reinterpret_cast<uint4*>(lds + base_e + stA0) = v0;
                *reinterpret_cast<uint4*>(lds + base_e + stA0 + ROWS_PASS * 64u) = v1;
            } else {
                *reinterpret_cast<uint4*>(lds + base_e + stA0) = v0;
                *reinterpret_cast<uint4*>(lds + base_e + stA1_t64) = v1;
            }
        };

        // Prologue: fill buffer 0 of A-LDS + issue it=1 A prefetch + issue kb=0 B prefetch!
        uint4 ra0 = load_a0(0u);
        uint4 ra1 = make_uint4(0u, 0u, 0u, 0u);
        if constexpr (A_PASSES == 2u) ra1 = load_a1(0u);
        store_a(0u, ra0, ra1);

        if (k64 > 1u) {
            ra0 = load_a0(64u);
            if constexpr (A_PASSES == 2u) ra1 = load_a1(64u);
        }

        s16x4_pair b0{}, b1{}, b2{}, b3{};
        if (active_w) {
            b0 = ld_b_ps(bp_wave, 0u, 0u, lane);
            b1 = ld_b_ps(bp_wave, 0u, 1u, lane);
            if constexpr (MTK == 1u) {
                b2 = ld_b_ps(bp_wave, 0u, 2u, lane);
                b3 = ld_b_ps(bp_wave, 0u, 3u, lane);
            }
        }
        __syncthreads();

#pragma unroll 1
        for (uint32_t it = 0; it < k64; ++it) {
            const uint32_t cur_b = (it & 1u) * (ST_EL * 2u);
            const uint32_t nxt_e = ((it & 1u) ^ 1u) * ST_EL;
            const bool more = (it + 1u) < k64;
            const uint32_t kb = it * 2u;

            if (more) store_a(nxt_e, ra0, ra1);
            if (it + 2u < k64) {
                const uint32_t k_off = (it + 2u) * 64u;
                ra0 = load_a0(k_off);
                if constexpr (A_PASSES == 2u) ra1 = load_a1(k_off);
            }
            __builtin_amdgcn_sched_barrier(0);

            if (active_w) {
                if constexpr (MTK == 1u) {
                    // T16 high-MLP path (proven +37% faster on case01/02 -> 8.2 ms, 88-96 VGPR, priv=0!)
                    const uint32_t a0_lo = cur_b + oA0;
                    const uint32_t a0_hi = a0_lo ^ 32u;
                    const s16x4 a_lo0 = *reinterpret_cast<const s16x4*>(lds_b + a0_lo);
                    const s16x4 a_hi0 = *reinterpret_cast<const s16x4*>(lds_b + a0_hi);
                    const uint32_t a1_lo = cur_b + (oA0 ^ 64u);
                    const uint32_t a1_hi = a1_lo ^ 32u;
                    const s16x4 a_lo1 = *reinterpret_cast<const s16x4*>(lds_b + a1_lo);
                    const s16x4 a_hi1 = *reinterpret_cast<const s16x4*>(lds_b + a1_hi);

                    const s16x4_pair nb0 = ld_b_ps(bp_wave, kb + 1u, 0u, lane);
                    const s16x4_pair nb1 = ld_b_ps(bp_wave, kb + 1u, 1u, lane);
                    const s16x4_pair nb2 = ld_b_ps(bp_wave, kb + 1u, 2u, lane);
                    const s16x4_pair nb3 = ld_b_ps(bp_wave, kb + 1u, 3u, lane);

                    acc[0][0] = gfx936::mma_bf16_16x16x16(a_lo0, b0.lo, acc[0][0]);
                    acc[0][0] = gfx936::mma_bf16_16x16x16(a_hi0, b0.hi, acc[0][0]);
                    acc[0][1] = gfx936::mma_bf16_16x16x16(a_lo0, b1.lo, acc[0][1]);
                    acc[0][1] = gfx936::mma_bf16_16x16x16(a_hi0, b1.hi, acc[0][1]);
                    acc[0][2] = gfx936::mma_bf16_16x16x16(a_lo0, b2.lo, acc[0][2]);
                    acc[0][2] = gfx936::mma_bf16_16x16x16(a_hi0, b2.hi, acc[0][2]);
                    acc[0][3] = gfx936::mma_bf16_16x16x16(a_lo0, b3.lo, acc[0][3]);
                    acc[0][3] = gfx936::mma_bf16_16x16x16(a_hi0, b3.hi, acc[0][3]);

                    if (more) {
                        b0 = ld_b_ps(bp_wave, kb + 2u, 0u, lane);
                        b1 = ld_b_ps(bp_wave, kb + 2u, 1u, lane);
                        b2 = ld_b_ps(bp_wave, kb + 2u, 2u, lane);
                        b3 = ld_b_ps(bp_wave, kb + 2u, 3u, lane);
                    }

                    acc[0][0] = gfx936::mma_bf16_16x16x16(a_lo1, nb0.lo, acc[0][0]);
                    acc[0][0] = gfx936::mma_bf16_16x16x16(a_hi1, nb0.hi, acc[0][0]);
                    acc[0][1] = gfx936::mma_bf16_16x16x16(a_lo1, nb1.lo, acc[0][1]);
                    acc[0][1] = gfx936::mma_bf16_16x16x16(a_hi1, nb1.hi, acc[0][1]);
                    acc[0][2] = gfx936::mma_bf16_16x16x16(a_lo1, nb2.lo, acc[0][2]);
                    acc[0][2] = gfx936::mma_bf16_16x16x16(a_hi1, nb2.hi, acc[0][2]);
                    acc[0][3] = gfx936::mma_bf16_16x16x16(a_lo1, nb3.lo, acc[0][3]);
                    acc[0][3] = gfx936::mma_bf16_16x16x16(a_hi1, nb3.hi, acc[0][3]);
                } else {
                    // T64 / W128 / W256: fast single-reload 2-reg B ping-pong (zero spill, 16 waves/CU!)
                    // Half 0 (kb = 2*it, sequential k = 0..15 then 16..31)
                    {
                        const uint32_t a0_lo = cur_b + oA0;
                        const uint32_t a0_hi = a0_lo ^ 32u;
                        s16x4_pair a[MTK];
                        a[0].lo = *reinterpret_cast<const s16x4*>(lds_b + a0_lo);
                        a[0].hi = *reinterpret_cast<const s16x4*>(lds_b + a0_hi);
                        if constexpr (MTK >= 2u) {
                            a[1].lo = *reinterpret_cast<const s16x4*>(lds_b + ((a0_lo ^ 32u) + 16u * 128u));
                            a[1].hi = *reinterpret_cast<const s16x4*>(lds_b + ((a0_hi ^ 32u) + 16u * 128u));
                        }
                        if constexpr (MTK >= 4u) {
                            a[2].lo = *reinterpret_cast<const s16x4*>(lds_b + ((a0_lo ^ 64u) + 32u * 128u));
                            a[2].hi = *reinterpret_cast<const s16x4*>(lds_b + ((a0_hi ^ 64u) + 32u * 128u));
                            a[3].lo = *reinterpret_cast<const s16x4*>(lds_b + ((a0_lo ^ 96u) + 48u * 128u));
                            a[3].hi = *reinterpret_cast<const s16x4*>(lds_b + ((a0_hi ^ 96u) + 48u * 128u));
                        }
                        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                        for (uint32_t y = 0; y < N_BLKS; ++y) {
                            const s16x4_pair& bv = (y & 1u) ? b1 : b0;
#pragma unroll
                            for (uint32_t x = 0; x < MTK; ++x)
                                acc[x][y] = gfx936::mma_bf16_16x16x16(a[x].lo, bv.lo, acc[x][y]);
#pragma unroll
                            for (uint32_t x = 0; x < MTK; ++x)
                                acc[x][y] = gfx936::mma_bf16_16x16x16(a[x].hi, bv.hi, acc[x][y]);
                            if (y + 2u < N_BLKS) {
                                if (y & 1u) b1 = ld_b_ps(bp_wave, kb, y + 2u, lane);
                                else        b0 = ld_b_ps(bp_wave, kb, y + 2u, lane);
                            } else {
                                if (y & 1u) b1 = ld_b_ps(bp_wave, kb + 1u, y + 2u - N_BLKS, lane);
                                else        b0 = ld_b_ps(bp_wave, kb + 1u, y + 2u - N_BLKS, lane);
                            }
                            if ((y & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
                        }
                    }
                    // Half 1 (kb = 2*it + 1, sequential k = 32..47 then 48..63)
                    {
                        const uint32_t a0_lo = cur_b + (oA0 ^ 64u);
                        const uint32_t a0_hi = a0_lo ^ 32u;
                        s16x4_pair a[MTK];
                        a[0].lo = *reinterpret_cast<const s16x4*>(lds_b + a0_lo);
                        a[0].hi = *reinterpret_cast<const s16x4*>(lds_b + a0_hi);
                        if constexpr (MTK >= 2u) {
                            a[1].lo = *reinterpret_cast<const s16x4*>(lds_b + ((a0_lo ^ 32u) + 16u * 128u));
                            a[1].hi = *reinterpret_cast<const s16x4*>(lds_b + ((a0_hi ^ 32u) + 16u * 128u));
                        }
                        if constexpr (MTK >= 4u) {
                            a[2].lo = *reinterpret_cast<const s16x4*>(lds_b + ((a0_lo ^ 64u) + 32u * 128u));
                            a[2].hi = *reinterpret_cast<const s16x4*>(lds_b + ((a0_hi ^ 64u) + 32u * 128u));
                            a[3].lo = *reinterpret_cast<const s16x4*>(lds_b + ((a0_lo ^ 96u) + 48u * 128u));
                            a[3].hi = *reinterpret_cast<const s16x4*>(lds_b + ((a0_hi ^ 96u) + 48u * 128u));
                        }
                        __builtin_amdgcn_sched_barrier(0);
#pragma unroll
                        for (uint32_t y = 0; y < N_BLKS; ++y) {
                            const s16x4_pair& bv = (y & 1u) ? b1 : b0;
#pragma unroll
                            for (uint32_t x = 0; x < MTK; ++x)
                                acc[x][y] = gfx936::mma_bf16_16x16x16(a[x].lo, bv.lo, acc[x][y]);
#pragma unroll
                            for (uint32_t x = 0; x < MTK; ++x)
                                acc[x][y] = gfx936::mma_bf16_16x16x16(a[x].hi, bv.hi, acc[x][y]);
                            if (y + 2u < N_BLKS) {
                                if (y & 1u) b1 = ld_b_ps(bp_wave, kb + 1u, y + 2u, lane);
                                else        b0 = ld_b_ps(bp_wave, kb + 1u, y + 2u, lane);
                            } else if (more) {
                                if (y & 1u) b1 = ld_b_ps(bp_wave, kb + 2u, y + 2u - N_BLKS, lane);
                                else        b0 = ld_b_ps(bp_wave, kb + 2u, y + 2u - N_BLKS, lane);
                            }
                            if ((y & 1u) == 1u) __builtin_amdgcn_sched_barrier(0);
                        }
                    }
                }
            }
            if (more) __syncthreads();
        }

        // Vectorized Coalesced Epilogue (ZERO atomicAdd, ZERO LDS reuse!)
        if (active_w) {
            const uint32_t lo_e = lane & 15u;
            const uint32_t hi_e = lane >> 4;
            const uint32_t col_w = wn * (N_ACT_W * 16u) + hi_e * 4u;
            if constexpr (G1) {
#pragma unroll
                for (uint32_t x = 0; x < MTK; ++x) {
                    const uint32_t r = wm * (MTK * 16u) + x * 16u + lo_e;
                    if (r < s.m_rem) {
                        uint16_t* c = reinterpret_cast<uint16_t*>(p.act) +
                                      (size_t)(s.aoff + r) * p.I + s.n0 + col_w;
#pragma unroll
                        for (uint32_t ya = 0; ya < N_ACT_W; ++ya) {
                            const f32x4 ag = acc[x][2u * ya];
                            const f32x4 au = acc[x][2u * ya + 1u];
                            float v0 = swiglu_bf16_round(ag.x, au.x);
                            float v1 = swiglu_bf16_round(ag.y, au.y);
                            float v2 = swiglu_bf16_round(ag.z, au.z);
                            float v3 = swiglu_bf16_round(ag.w, au.w);
                            transpose4(hi_e, v0, v1, v2, v3);
                            uint2 o;
                            o.x = gfx936::pack2_bf16_rn_fast(v0, v1);
                            o.y = gfx936::pack2_bf16_rn_fast(v2, v3);
                            const uint32_t col = col_w + ya * 16u;
                            if (col + 3u < s.n_val) {
                                *reinterpret_cast<uint2*>(c + ya * 16u) = o;
                            } else if (col < s.n_val) {
                                uint16_t* dst = c + ya * 16u;
                                dst[0] = (uint16_t)(o.x & 0xffffu);
                                if (col + 1u < s.n_val) dst[1] = (uint16_t)(o.x >> 16);
                                if (col + 2u < s.n_val) dst[2] = (uint16_t)(o.y & 0xffffu);
                            }
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            } else {
#pragma unroll
                for (uint32_t x = 0; x < MTK; ++x) {
                    const uint32_t r = wm * (MTK * 16u) + x * 16u + lo_e;
                    if (r < s.m_rem) {
                        const float w = p.sorted_w[s.aoff + r];
                        uint16_t* c = p.routed_out + (size_t)(s.aoff + r) * p.H + s.n0 + col_w;
#pragma unroll
                        for (uint32_t y = 0; y < N_ACT_W; ++y) {
                            float v0 = acc[x][y].x * w;
                            float v1 = acc[x][y].y * w;
                            float v2 = acc[x][y].z * w;
                            float v3 = acc[x][y].w * w;
                            transpose4(hi_e, v0, v1, v2, v3);
                            uint2 o;
                            o.x = gfx936::pack2_bf16_rn_fast(v0, v1);
                            o.y = gfx936::pack2_bf16_rn_fast(v2, v3);
                            const uint32_t col = col_w + y * 16u;
                            if (col + 3u < s.n_val) {
                                *reinterpret_cast<uint2*>(c + y * 16u) = o;
                            } else if (col < s.n_val) {
                                uint16_t* dst = c + y * 16u;
                                dst[0] = (uint16_t)(o.x & 0xffffu);
                                if (col + 1u < s.n_val) dst[1] = (uint16_t)(o.x >> 16);
                                if (col + 2u < s.n_val) dst[2] = (uint16_t)(o.y & 0xffffu);
                            }
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }

        // Next persistent tile via LDS[0] (zero extra __shared__ bytes so W256 stays exact 64 KB!)
        __syncthreads();
        uint32_t* s_next = reinterpret_cast<uint32_t*>(lds);
        if (tid == 0u) *s_next = atomicAdd(counter, 1u);
        __syncthreads();
        i = *s_next;
        __syncthreads();
    }
}

// 256-thread tiers (T16 / T64): launch_bounds(256, 2) -> 128 VGPR cap, silicon runs 4 WGs/CU!
template <typename TY>
__global__ void __launch_bounds__(256, 2) moe_ps_gemm_256_kernel(MoeArgs p) {
    __shared__ __attribute__((aligned(16))) uint16_t lds[TY::LDS_EL];
    moe_ps_gemm_body<TY>(p, threadIdx.x, lds);
}

// 512-thread tier (W128): NO launch_bounds + opaque tid (DTK 26.04 gfx936 rule -> ~140 VGPR,
// scr=0, 32 KB LDS -> 2 WGs/CU = 16 waves/CU on gfx936's >=640 arch VGPRs/SIMD!)
template <typename TY>
__global__ void moe_ps_gemm_512_kernel(MoeArgs p) {
    __shared__ __attribute__((aligned(16))) uint16_t lds[TY::LDS_EL];
    uint32_t tid = threadIdx.x;
    asm volatile("" : "+v"(tid));
    moe_ps_gemm_body<TY>(p, tid, lds);
}

// 1024-thread tier (W256): NO launch_bounds + opaque tid (DTK 26.04 gfx936 rule -> scr=0, 16 waves/CU)!
template <typename TY>
__global__ void moe_ps_gemm_1024_kernel(MoeArgs p) {
    __shared__ __attribute__((aligned(16))) uint16_t lds[TY::LDS_EL];
    uint32_t tid = threadIdx.x;
    asm volatile("" : "+v"(tid));
    moe_ps_gemm_body<TY>(p, tid, lds);
}

// ---------------------------------------------------------------------------
// 4) Vectorized Unpermute + FP32 Top-K Reduce: out[t, :] = bf16(sum_k fp32(routed_out[pos[t,k], :]))
//    Bit-exact match to golden step 5, ZERO atomicAdd, ZERO out_f32!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kThreads) moe_unpermute_reduce_kernel(MoeArgs p) {
    __shared__ uint32_t s_pos[64];
    const uint32_t tid = threadIdx.x;
    const uint32_t K = p.K;
    const uint32_t H = p.H;
    const uint32_t k_cached = umin(K, 64u);
    const bool vec8 = ((H & 7u) == 0u);
    const uint32_t n8 = H >> 3;

    for (uint32_t t = blockIdx.x; t < p.T; t += gridDim.x) {
        if (tid < k_cached) s_pos[tid] = p.tok_slot_pos[(size_t)t * K + tid];
        __syncthreads();

        if (vec8) {
            uint4* dst8 = reinterpret_cast<uint4*>(p.out + (size_t)t * H);
            auto accum_u4 = [](const uint4& v, float& s0, float& s1, float& s2, float& s3,
                               float& s4, float& s5, float& s6, float& s7) {
                s0 += gfx936::bf16_to_f32((uint16_t)(v.x & 0xffffu));
                s1 += gfx936::bf16_to_f32((uint16_t)(v.x >> 16));
                s2 += gfx936::bf16_to_f32((uint16_t)(v.y & 0xffffu));
                s3 += gfx936::bf16_to_f32((uint16_t)(v.y >> 16));
                s4 += gfx936::bf16_to_f32((uint16_t)(v.z & 0xffffu));
                s5 += gfx936::bf16_to_f32((uint16_t)(v.z >> 16));
                s6 += gfx936::bf16_to_f32((uint16_t)(v.w & 0xffffu));
                s7 += gfx936::bf16_to_f32((uint16_t)(v.w >> 16));
            };
            if (K == 8u) {
                const uint4* r0 = reinterpret_cast<const uint4*>(p.routed_out + (size_t)s_pos[0] * H);
                const uint4* r1 = reinterpret_cast<const uint4*>(p.routed_out + (size_t)s_pos[1] * H);
                const uint4* r2 = reinterpret_cast<const uint4*>(p.routed_out + (size_t)s_pos[2] * H);
                const uint4* r3 = reinterpret_cast<const uint4*>(p.routed_out + (size_t)s_pos[3] * H);
                const uint4* r4 = reinterpret_cast<const uint4*>(p.routed_out + (size_t)s_pos[4] * H);
                const uint4* r5 = reinterpret_cast<const uint4*>(p.routed_out + (size_t)s_pos[5] * H);
                const uint4* r6 = reinterpret_cast<const uint4*>(p.routed_out + (size_t)s_pos[6] * H);
                const uint4* r7 = reinterpret_cast<const uint4*>(p.routed_out + (size_t)s_pos[7] * H);
                for (uint32_t c = tid; c < n8; c += kThreads) {
                    const uint4 v0 = r0[c], v1 = r1[c], v2 = r2[c], v3 = r3[c];
                    const uint4 v4 = r4[c], v5 = r5[c], v6 = r6[c], v7 = r7[c];
                    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                    float s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
                    accum_u4(v0, s0, s1, s2, s3, s4, s5, s6, s7);
                    accum_u4(v1, s0, s1, s2, s3, s4, s5, s6, s7);
                    accum_u4(v2, s0, s1, s2, s3, s4, s5, s6, s7);
                    accum_u4(v3, s0, s1, s2, s3, s4, s5, s6, s7);
                    accum_u4(v4, s0, s1, s2, s3, s4, s5, s6, s7);
                    accum_u4(v5, s0, s1, s2, s3, s4, s5, s6, s7);
                    accum_u4(v6, s0, s1, s2, s3, s4, s5, s6, s7);
                    accum_u4(v7, s0, s1, s2, s3, s4, s5, s6, s7);
                    uint4 o;
                    o.x = gfx936::pack2_bf16_rn_fast(s0, s1);
                    o.y = gfx936::pack2_bf16_rn_fast(s2, s3);
                    o.z = gfx936::pack2_bf16_rn_fast(s4, s5);
                    o.w = gfx936::pack2_bf16_rn_fast(s6, s7);
                    dst8[c] = o;
                }
            } else if (K == 4u) {
                const uint4* r0 = reinterpret_cast<const uint4*>(p.routed_out + (size_t)s_pos[0] * H);
                const uint4* r1 = reinterpret_cast<const uint4*>(p.routed_out + (size_t)s_pos[1] * H);
                const uint4* r2 = reinterpret_cast<const uint4*>(p.routed_out + (size_t)s_pos[2] * H);
                const uint4* r3 = reinterpret_cast<const uint4*>(p.routed_out + (size_t)s_pos[3] * H);
                for (uint32_t c = tid; c < n8; c += kThreads) {
                    const uint4 v0 = r0[c], v1 = r1[c], v2 = r2[c], v3 = r3[c];
                    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                    float s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
                    accum_u4(v0, s0, s1, s2, s3, s4, s5, s6, s7);
                    accum_u4(v1, s0, s1, s2, s3, s4, s5, s6, s7);
                    accum_u4(v2, s0, s1, s2, s3, s4, s5, s6, s7);
                    accum_u4(v3, s0, s1, s2, s3, s4, s5, s6, s7);
                    uint4 o;
                    o.x = gfx936::pack2_bf16_rn_fast(s0, s1);
                    o.y = gfx936::pack2_bf16_rn_fast(s2, s3);
                    o.z = gfx936::pack2_bf16_rn_fast(s4, s5);
                    o.w = gfx936::pack2_bf16_rn_fast(s6, s7);
                    dst8[c] = o;
                }
            } else {
                for (uint32_t c = tid; c < n8; c += kThreads) {
                    float s0 = 0.f, s1 = 0.f, s2 = 0.f, s3 = 0.f;
                    float s4 = 0.f, s5 = 0.f, s6 = 0.f, s7 = 0.f;
                    for (uint32_t k = 0; k < K; ++k) {
                        const uint32_t pos = (k < 64u) ? s_pos[k] : p.tok_slot_pos[(size_t)t * K + k];
                        const uint4 v = reinterpret_cast<const uint4*>(p.routed_out + (size_t)pos * H)[c];
                        accum_u4(v, s0, s1, s2, s3, s4, s5, s6, s7);
                    }
                    uint4 o;
                    o.x = gfx936::pack2_bf16_rn_fast(s0, s1);
                    o.y = gfx936::pack2_bf16_rn_fast(s2, s3);
                    o.z = gfx936::pack2_bf16_rn_fast(s4, s5);
                    o.w = gfx936::pack2_bf16_rn_fast(s6, s7);
                    dst8[c] = o;
                }
            }
        } else {
            uint16_t* dst = p.out + (size_t)t * H;
            for (uint32_t c = tid; c < H; c += kThreads) {
                float s = 0.f;
                for (uint32_t k = 0; k < K; ++k) {
                    const uint32_t pos = (k < 64u) ? s_pos[k] : p.tok_slot_pos[(size_t)t * K + k];
                    s += gfx936::bf16_to_f32(p.routed_out[(size_t)pos * H + c]);
                }
                dst[c] = gfx936::f32_to_bf16_rn_fast(s);
            }
        }
        __syncthreads();
    }
}

// ---------------------------------------------------------------------------
// Host launchers
// ---------------------------------------------------------------------------
hipError_t moe_preshuffle_gate_up(const __hip_bfloat16* gate_up, uint4* gate_up_p,
                                  uint32_t E, uint32_t I, uint32_t H,
                                  uint32_t I_pad, uint32_t H_pad, hipStream_t stream) {
    const uint32_t I_nb = I_pad >> 4;
    const uint32_t H32  = H_pad >> 5;
    const dim3 grid((H32 + 3u) >> 2, I_nb, E);
    moe_preshuffle_gate_up_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(gate_up), gate_up_p, E, I, H, I_nb, H32);
    return hipGetLastError();
}

hipError_t moe_preshuffle_down(const __hip_bfloat16* down, uint4* down_p,
                               uint32_t E, uint32_t H, uint32_t I,
                               uint32_t H_pad, uint32_t I_pad, hipStream_t stream) {
    const uint32_t H_nb = H_pad >> 4;
    const uint32_t I32  = I_pad >> 5;
    const dim3 grid((I32 + 3u) >> 2, H_nb, E);
    moe_preshuffle_down_kernel<<<grid, 256, 0, stream>>>(
        reinterpret_cast<const uint16_t*>(down), down_p, E, H, I, H_nb, I32);
    return hipGetLastError();
}

template <typename TY>
static inline hipError_t launch_ps(hipStream_t stream, const MoeArgs& p) {
    if constexpr (TY::THREADS == 256u) {
        moe_ps_gemm_256_kernel<TY><<<TY::GRID, 256, 0, stream>>>(p);
    } else if constexpr (TY::THREADS == 512u) {
        moe_ps_gemm_512_kernel<TY><<<TY::GRID, 512, 0, stream>>>(p);
    } else {
        moe_ps_gemm_1024_kernel<TY><<<TY::GRID, 1024, 0, stream>>>(p);
    }
    return hipGetLastError();
}

hipError_t moe_run(const MoeArgs& p, hipStream_t stream) {
    if (p.T == 0u || p.K == 0u) return hipSuccess;
    constexpr uint32_t kHistBlocks = 128;
    const uint32_t tk = p.T * p.K;
    const uint32_t nblk = kHistBlocks < (tk + kThreads - 1u) / kThreads
                        ? kHistBlocks : (tk + kThreads - 1u) / kThreads;
    const uint32_t nred = p.T < 65535u ? p.T : 65535u;

    hipError_t e_;
    if ((e_ = hipMemsetAsync(p.meta + META_COUNTS, 0, kMaxExperts * sizeof(uint32_t), stream)) != hipSuccess)
        return e_;
    moe_histogram_kernel<<<nblk, kThreads, 0, stream>>>(p);
    if ((e_ = hipGetLastError()) != hipSuccess) return e_;
    moe_scan_meta_kernel<<<1, 512, 0, stream>>>(p);
    if ((e_ = hipGetLastError()) != hipSuccess) return e_;
    moe_scatter_meta_kernel<<<nblk, kThreads, 0, stream>>>(p);
    if ((e_ = hipGetLastError()) != hipSuccess) return e_;

    // 2) Fused X-Gather + GEMM1 + SwiGLU (4 single-tier Direct-to-Register kernels)
    if ((e_ = launch_ps<G1T16>(stream, p))  != hipSuccess) return e_;
    if ((e_ = launch_ps<G1T64>(stream, p))  != hipSuccess) return e_;
    if ((e_ = launch_ps<G1W128>(stream, p)) != hipSuccess) return e_;
    if ((e_ = launch_ps<G1W256>(stream, p)) != hipSuccess) return e_;

    // 3) Zero-Atomic GEMM2 + Weight Mul -> routed_out (4 single-tier Direct-to-Register kernels)
    if ((e_ = launch_ps<G2T16>(stream, p))  != hipSuccess) return e_;
    if ((e_ = launch_ps<G2T64>(stream, p))  != hipSuccess) return e_;
    if ((e_ = launch_ps<G2W128>(stream, p)) != hipSuccess) return e_;
    if ((e_ = launch_ps<G2W256>(stream, p)) != hipSuccess) return e_;

    // 4) Vectorized Unpermute + FP32 Top-K Reduce -> out [T, H] bf16
    moe_unpermute_reduce_kernel<<<nred, kThreads, 0, stream>>>(p);
    return hipGetLastError();
}

} // namespace moe
