// flash_kda_kernels.hip -- self-developed Flash-KDA forward (chunk = 16, D = 128) for gfx936.
//
//   kda_build_chunks              1 block x 64 thr : chunk table in device workspace (no host sync)
//   kda_build_chunks              also writes seq_order[N] (longest sequence first for N <= 64)
//   kda_stage1_prep_kernel        grid (max_chunks, H) x 256 thr : one (chunk, head)
//                                  L2 norm, gate, cumsum, L / Mqk (v_mmac), (I+L)^-1, WY (W_wy, U_base)
//   kda_stage2_recurrence_kernel  grid (2, H, N) x 256 thr : D_v slice of 64 per block; each wave keeps
//                                  16 rows of the state S^T[128, dv] in registers (v_mmac B layout)
//
// All matmuls use native __builtin_amdgcn_mmac_f32_16x16x16bf16; zero vendor BLAS libraries.

#include "../common/mma_gfx936.hpp"
#include "flash_kda_types.h"

namespace flash_kda {

using gfx936::s16x4;
using gfx936::f32x4;
using gfx936::f32_to_bf16_rn;
using gfx936::bf16_to_f32;

namespace {

constexpr int kNT = 256;          // threads per block = 4 waves
// All bf16 LDS row pitches used with uint4 (16B) loads/stores MUST be multiples of 8 bf16 (16B)
// AND odd multiples of 8 (136 = 17*8, 20 = 5*8) to reduce bank conflicts while staying 16B aligned.
constexpr int kLD1 = kD + 8;      // 136 bf16 = 272 B (16B aligned)
constexpr int kLD2 = kD + 8;      // 136 bf16 = 272 B (16B aligned)
constexpr int kLDT = 20;          // pitch of s_U_T[64][16] bf16
constexpr int kLDG = kD + 1;      // 129 fp32 = 516 B (scalar access only; bank-conflict-free col scan)
constexpr int kLDM = kC + 1;      // 17 fp32  = 68 B (16*17*4 = 1088 B; 4x = 4352 B == kC*kLD1*2)
constexpr float kLog2e = 1.4426950408889634f;

__device__ __forceinline__ float sigmoid_tanh(float x) {
    return 1.0f / (1.0f + exp2f(-x * kLog2e));
}

// 16-lane sum (sub-warp groups are 16-lane aligned)
__device__ __forceinline__ float sum16(float v) {
    v += __shfl_xor(v, 1, 16);
    v += __shfl_xor(v, 2, 16);
    v += __shfl_xor(v, 4, 16);
    v += __shfl_xor(v, 8, 16);
    return v;
}

// load 8 contiguous bf16 (16B aligned) as fp32
__device__ __forceinline__ void ld8(const uint16_t* p, float f[8]) {
    const uint4 u = *reinterpret_cast<const uint4*>(p);
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&u);
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        f[2 * i] = bf16_to_f32((uint16_t)(w[i] & 0xffffu));
        f[2 * i + 1] = bf16_to_f32((uint16_t)(w[i] >> 16));
    }
}

// round 8 fp32 to bf16 and return as packed uint4
__device__ __forceinline__ uint4 pack8_bf16(const float f[8]) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        w[i] = (uint32_t)f32_to_bf16_rn(f[2 * i]) | ((uint32_t)f32_to_bf16_rn(f[2 * i + 1]) << 16);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// round 8 fp32 to bf16 and store as one 16B vector (16B aligned)
__device__ __forceinline__ void st8(uint16_t* p, const float f[8]) {
    *reinterpret_cast<uint4*>(p) = pack8_bf16(f);
}

// v_mmac B operand from a [dk][dv] tile with pitch `pitch` bf16:
//   k = k0 + l_hi*4 + {0..3} along dk, col = col0 + l_lo along dv
__device__ __forceinline__ s16x4 ld_b_dkdv(const uint16_t* tile, uint32_t pitch, uint32_t k0, uint32_t col0) {
    const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();
    const uint32_t base = (k0 + hi * 4u) * pitch + col0 + lo;
    uint32_t w[2];
    w[0] = (uint32_t)tile[base] | ((uint32_t)tile[base + pitch] << 16);
    w[1] = (uint32_t)tile[base + 2u * pitch] | ((uint32_t)tile[base + 3u * pitch] << 16);
    return *reinterpret_cast<const s16x4*>(w);
}

// 4-shuffle XOR transpose of the 4 values a lane holds for cols = hi + {0, 4, 8, 12}:
// afterwards lane (lo, hi) holds the 4 values for cols = 4*hi + {0, 1, 2, 3} (lo unchanged).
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

// v_mmac A operand from a [t][dk] tile (transposed to [dk][t]) with pitch `pitch` bf16:
//   row = row0 + l_lo (dk), k = k0 + l_hi*4 + {0..3} (t)
__device__ __forceinline__ s16x4 ld_a_tdk(const uint16_t* tile, uint32_t pitch, uint32_t row0, uint32_t k0) {
    const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();
    const uint32_t base = (k0 + hi * 4u) * pitch + row0 + lo;
    uint32_t w[2];
    w[0] = (uint32_t)tile[base] | ((uint32_t)tile[base + pitch] << 16);
    w[1] = (uint32_t)tile[base + 2u * pitch] | ((uint32_t)tile[base + 3u * pitch] << 16);
    return *reinterpret_cast<const s16x4*>(w);
}

} // namespace

// ---------------------------------------------------------------------------
// chunk table
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(64) kda_build_chunks(KdaArgs p) {
    int32_t* seq_off = reinterpret_cast<int32_t*>(p.ws);
    int32_t* total = seq_off + p.N + 1;
    int32_t* seq_order = total + 1;
    int32_t* cseq = reinterpret_cast<int32_t*>(p.ws + header_bytes(p.N));
    int32_t* cstart = cseq + p.max_chunks;
    int32_t* clen = cstart + p.max_chunks;
    const int tid = threadIdx.x;
    int64_t off = 0;
    __shared__ int32_t seq_len[64];
#pragma unroll 1
    for (uint32_t n = 0; n < p.N; ++n) {
        const int64_t start = p.cu_seqlens ? p.cu_seqlens[n] : (int64_t)n * p.T;
        const int64_t len = p.cu_seqlens ? p.cu_seqlens[n + 1] - start : (int64_t)p.T;
        const int32_t nch = (int32_t)((len + kC - 1) / kC);
        if (tid == 0) seq_off[n] = (int32_t)off;
        for (int32_t c = 0; c < nch; ++c) {
            const int32_t gi = (int32_t)off + c;
            if ((gi & 63) == tid) {
                cseq[gi] = (int32_t)n;
                cstart[gi] = (int32_t)(start + (int64_t)c * kC);
                clen[gi] = (int32_t)min<int64_t>(len - (int64_t)c * kC, kC);
            }
        }
        off += nch;
    }
    if (tid == 0) {
        seq_off[p.N] = (int32_t)off;
        *total = (int32_t)off;
        // LPT schedule: launch the longest sequences first (identity when N is large)
        if (p.N <= 64u) {
            for (uint32_t i = 0; i < p.N; ++i) {
                const int64_t start = p.cu_seqlens ? p.cu_seqlens[i] : (int64_t)i * p.T;
                seq_len[i] = p.cu_seqlens ? (int32_t)(p.cu_seqlens[i + 1] - start) : (int32_t)p.T;
                seq_order[i] = (int32_t)i;
            }
            // selection sort, descending length
            for (uint32_t i = 0; i < p.N; ++i) {
                uint32_t best = i;
                for (uint32_t j = i + 1; j < p.N; ++j)
                    if (seq_len[j] > seq_len[best]) best = j;
                const int32_t tl = seq_len[i], to = seq_order[i];
                seq_len[i] = seq_len[best]; seq_order[i] = seq_order[best];
                seq_len[best] = tl;        seq_order[best] = to;
            }
        } else {
            for (uint32_t i = 0; i < p.N; ++i) seq_order[i] = (int32_t)i;
        }
    }
}

// ---------------------------------------------------------------------------
// stage 1: per-chunk preparation (V3: 4 blocks/CU, parallel 256-thread doubling INV, 1/3 v_exp)
// Total LDS: max(8256, 3*4352=13056) + 1088 + 512 + 512 + 64 = 15,232 B (<= 16 KB -> 4 blocks/CU)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kNT, 4) kda_stage1_prep_kernel(KdaArgs p) {
    const int32_t* seq_off = reinterpret_cast<const int32_t*>(p.ws);
    const int c = blockIdx.x;
    if (c >= seq_off[p.N + 1]) return;
    const uint32_t h = blockIdx.y;
    const int32_t* cseq = reinterpret_cast<const int32_t*>(p.ws + header_bytes(p.N));
    const int32_t tok0 = cseq[p.max_chunks + c];   // already flattened token index in [0, B*T)
    const int32_t len = cseq[2 * p.max_chunks + c];
    const int tid = threadIdx.x;

    __shared__ __align__(16) union {
        float G[kC * kLDG];                        // 8,256 B (Phase A + A2)
        struct {
            uint16_t kdec[kC * kLD1];              // 4,352 B (Phase B..E)
            union {
                uint16_t qdec[kC * kLD1];          // 4,352 B (Phase B..C)
                uint16_t kres[kC * kLD1];          // 4,352 B (Phase D step 1->2 transpose)
                uint16_t v[kC * kLD1];             // 4,352 B (Phase D step 3..E)
            } qv;
            union {
                uint16_t kinv[kC * kLD1];          // 4,352 B (Phase B..C)
                struct {
                    float P0[kC * kLDM];           // 1,088 B
                    float Q0[kC * kLDM];           // 1,088 B
                    float P1[kC * kLDM];           // 1,088 B
                    float Q1[kC * kLDM];           // 1,088 B
                } inv;                             // 4,352 B (Phase D)
            } ki;
        } b;
    } s_main;
    __shared__ __align__(16) float s_L[kC * kLDM]; // 1,088 B (bank-conflict-free)
    __shared__ __align__(16) uint16_t s_INVb[kC * kC]; // 512 B
    __shared__ __align__(16) float s_gexp[kD];     // 512 B
    __shared__ float s_beta[kC];                   // 64 B

    uint32_t* rec = reinterpret_cast<uint32_t*>(p.ws + data_offset_bytes(p.N, p.max_chunks)) +
                    ((size_t)h * p.max_chunks + c) * kRecElems;

    // ---- phase A: each thread owns row r = tid >> 4 and channels d0..d0+7 (zero race) ----
    const int r = tid >> 4;
    const int d0 = (tid & 15) * 8;
    const bool valid = (r < len);
    const size_t tok_hd_off = ((size_t)(tok0 + r) * p.H + h) * kD + d0;
    const bool gated = (p.A_log != nullptr);

    float qh[8], kh[8];
    if (valid) {
        float qf[8], kf[8], gf[8];
        ld8(reinterpret_cast<const uint16_t*>(p.q) + tok_hd_off, qf);
        ld8(reinterpret_cast<const uint16_t*>(p.k) + tok_hd_off, kf);
        ld8(reinterpret_cast<const uint16_t*>(p.g) + tok_hd_off, gf);

        float sq = 0.f, sk = 0.f;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            sq += qf[i] * qf[i];
            sk += kf[i] * kf[i];
        }
        const float rq = rsqrtf(sum16(sq) + 1e-6f);
        const float rk = rsqrtf(sum16(sk) + 1e-6f);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qh[i] = bf16_to_f32(f32_to_bf16_rn(qf[i] * rq));
            kh[i] = bf16_to_f32(f32_to_bf16_rn(kf[i] * rk));
        }

        if (gated) {
            const float a = exp2f(p.A_log[h] * kLog2e);
            const float* dtb = p.dt_bias + (size_t)h * kD + d0;
#pragma unroll
            for (int i = 0; i < 8; ++i)
                gf[i] = p.lower_bound_log2e * sigmoid_tanh(a * (gf[i] + dtb[i]));
        }
#pragma unroll
        for (int i = 0; i < 8; ++i)
            s_main.G[r * kLDG + d0 + i] = gf[i];
    } else {
        // Need sum16 inactive lanes to stay uniform inside warp; valid is uniform per 16-lane row!
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qh[i] = 0.f;
            kh[i] = 0.f;
            s_main.G[r * kLDG + d0 + i] = 0.f;
        }
    }

    if (tid < kC) {
        if (tid < len) {
            const size_t bi = (size_t)(tok0 + tid) * p.H + h;
            s_beta[tid] = sigmoid_tanh(bf16_to_f32(reinterpret_cast<const uint16_t*>(p.beta)[bi]));
        } else {
            s_beta[tid] = 0.f;
        }
    }
    __syncthreads();

    // ---- phase A2: race-free cumsum over t = 0..15 per channel d = tid (0..127) ----
    if (tid < kD) {
        float acc = 0.f;
#pragma unroll
        for (int t = 0; t < kC; ++t) {
            acc += s_main.G[t * kLDG + tid];
            s_main.G[t * kLDG + tid] = acc;
        }
        const float ge = exp2f(acc);
        s_gexp[tid] = ge;
        reinterpret_cast<float*>(rec)[kOfsGexp + tid] = ge;
    }
    __syncthreads();

    // ---- phase B: compute k_dec, q_dec, k_inv, k_res in registers using 1 exp2 + 1 rcp per elem,
    // then reuse s_main.G storage for s_main.b.{kdec, qdec, kinv} ----
    uint4 r_kr = make_uint4(0u, 0u, 0u, 0u);
    {
        uint4 r_kd = make_uint4(0u, 0u, 0u, 0u);
        uint4 r_qd = make_uint4(0u, 0u, 0u, 0u);
        uint4 r_ki = make_uint4(0u, 0u, 0u, 0u);
        if (valid) {
            float en_f[8], ep_b[8], tmp[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float epos = exp2f(s_main.G[r * kLDG + d0 + i]);
                en_f[i] = __frcp_rn(epos);
                ep_b[i] = bf16_to_f32(f32_to_bf16_rn(epos));
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) tmp[i] = kh[i] * ep_b[i];
            r_kd = pack8_bf16(tmp);
#pragma unroll
            for (int i = 0; i < 8; ++i) tmp[i] = (qh[i] * ep_b[i]) * p.scale_bf16;
            r_qd = pack8_bf16(tmp);
#pragma unroll
            for (int i = 0; i < 8; ++i) tmp[i] = kh[i] * bf16_to_f32(f32_to_bf16_rn(en_f[i]));
            r_ki = pack8_bf16(tmp);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                tmp[i] = kh[i] * bf16_to_f32(f32_to_bf16_rn(s_gexp[d0 + i] * en_f[i]));
            r_kr = pack8_bf16(tmp);
        }
        *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(rec) + kOfsQdec * 2 + r * kD + d0) = r_qd;
        __syncthreads();   // s_main.G is now dead!
        *reinterpret_cast<uint4*>(&s_main.b.kdec[r * kLD1 + d0]) = r_kd;
        *reinterpret_cast<uint4*>(&s_main.b.qv.qdec[r * kLD1 + d0]) = r_qd;
        *reinterpret_cast<uint4*>(&s_main.b.ki.kinv[r * kLD1 + d0]) = r_ki;
    }
    __syncthreads();

    // ---- phase C: wave 0 -> s_L = tril(k_dec k_inv^T, -1) * beta,
    //               wave 1 -> Mqk = tril(q_dec k_inv^T, 0) stored directly as bf16 to rec ----
    if (tid < 128) {
        const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();
        const bool isL = tid < 64;
        const uint16_t* A = isL ? s_main.b.kdec : s_main.b.qv.qdec;
        f32x4 acc = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt)
            acc = gfx936::mma_bf16_16x16x16(
                gfx936::ld_a_operand(reinterpret_cast<const __hip_bfloat16*>(A) + kt * 16, kLD1),
                gfx936::ld_b_operand_nt(reinterpret_cast<const __hip_bfloat16*>(s_main.b.ki.kinv) + kt * 16, kLD1),
                acc);
        if (isL) {
            const float d[4] = {acc.x, acc.y, acc.z, acc.w};
            const float bl = s_beta[lo];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t col = hi + 4u * i;
                s_L[lo * kLDM + col] = (lo > col) ? (d[i] * bl) : 0.f;
            }
        } else {
            float m0 = (lo >= hi + 0u) ? acc.x : 0.f;
            float m1 = (lo >= hi + 4u) ? acc.y : 0.f;
            float m2 = (lo >= hi + 8u) ? acc.z : 0.f;
            float m3 = (lo >= hi + 12u) ? acc.w : 0.f;
            transpose4(hi, m0, m1, m2, m3);
            uint16_t* dst = reinterpret_cast<uint16_t*>(rec) + kOfsMqk * 2 + lo * kC + 4u * hi;
            *reinterpret_cast<uint2*>(dst) = make_uint2(
                (uint32_t)f32_to_bf16_rn(m0) | ((uint32_t)f32_to_bf16_rn(m1) << 16),
                (uint32_t)f32_to_bf16_rn(m2) | ((uint32_t)f32_to_bf16_rn(m3) << 16));
        }
    }
    __syncthreads();   // s_main.b.qv.qdec and s_main.b.ki.kinv are now dead!

    // ---- phase D: all 256 threads compute INV = (I + L)^-1 via 4-step doubling in FP32,
    // overlapping p.v global load and k_res^T transpose inside the existing barriers ----
    {
        // Issue global load of v early so it hides behind Phase D steps 1 & 2
        const uint4 r_v = valid
            ? *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(p.v) + tok_hd_off)
            : make_uint4(0u, 0u, 0u, 0u);
        *reinterpret_cast<uint4*>(&s_main.b.qv.kres[r * kLD1 + d0]) = r_kr;

        // Balanced bijection (tid -> (mr, mc)) so every wave gets 4 evenly-spaced rows
        const int wave = tid >> 6, lane = tid & 63;
        const int mr = (lane & 3) * 4 + wave;
        const int mc = lane >> 2;

        // Step 1: P0 = I - L, Q0 = L^2
        float inv = (mr == mc) ? 1.f : ((mr > mc) ? -s_L[mr * kLDM + mc] : 0.f);
        float L2 = 0.f;
        if (mr >= mc + 2) {
            for (int k = mc + 1; k < mr; ++k)
                L2 += s_L[mr * kLDM + k] * s_L[k * kLDM + mc];
        }
        s_main.b.ki.inv.P0[mr * kLDM + mc] = inv;
        s_main.b.ki.inv.Q0[mr * kLDM + mc] = L2;
        __syncthreads();

        // Step 2: transpose k_res^T -> rec, and compute P1 = P0 (I + Q0), Q1 = Q0^2
        {
            const int dk = tid >> 1, t0 = (tid & 1) * 8;
            uint32_t w[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                w[i] = (uint32_t)s_main.b.qv.kres[(t0 + 2 * i) * kLD1 + dk] |
                       ((uint32_t)s_main.b.qv.kres[(t0 + 2 * i + 1) * kLD1 + dk] << 16);
            *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(rec) + kOfsKres * 2 + dk * kC + t0) =
                make_uint4(w[0], w[1], w[2], w[3]);
        }
        if (mr >= mc + 2) {
            float s = s_main.b.ki.inv.Q0[mr * kLDM + mc];
            for (int k = mc + 2; k < mr; ++k)
                s += s_main.b.ki.inv.P0[mr * kLDM + k] * s_main.b.ki.inv.Q0[k * kLDM + mc];
            inv += s;
        }
        float L4 = 0.f;
        if (mr >= mc + 4) {
            for (int k = mc + 2; k <= mr - 2; ++k)
                L4 += s_main.b.ki.inv.Q0[mr * kLDM + k] * s_main.b.ki.inv.Q0[k * kLDM + mc];
        }
        s_main.b.ki.inv.P1[mr * kLDM + mc] = inv;
        s_main.b.ki.inv.Q1[mr * kLDM + mc] = L4;
        __syncthreads();   // s_main.b.qv.kres is now dead -> reuse for s_main.b.qv.v

        // Step 3: write r_v -> s_main.b.qv.v, and compute P0 = P1 (I + Q1), Q0 = Q1^2
        *reinterpret_cast<uint4*>(&s_main.b.qv.v[r * kLD1 + d0]) = r_v;
        if (mr >= mc + 4) {
            float s = s_main.b.ki.inv.Q1[mr * kLDM + mc];
            for (int k = mc + 4; k < mr; ++k)
                s += s_main.b.ki.inv.P1[mr * kLDM + k] * s_main.b.ki.inv.Q1[k * kLDM + mc];
            inv += s;
        }
        float L8 = 0.f;
        if (mr >= mc + 8) {
            for (int k = mc + 4; k <= mr - 4; ++k)
                L8 += s_main.b.ki.inv.Q1[mr * kLDM + k] * s_main.b.ki.inv.Q1[k * kLDM + mc];
        }
        s_main.b.ki.inv.P0[mr * kLDM + mc] = inv;
        s_main.b.ki.inv.Q0[mr * kLDM + mc] = L8;
        __syncthreads();

        // Step 4: INV = P0 (I + Q0), scale col by beta[mc] -> s_INVb
        if (mr >= mc + 8) {
            float s = s_main.b.ki.inv.Q0[mr * kLDM + mc];
            for (int k = mc + 8; k < mr; ++k)
                s += s_main.b.ki.inv.P0[mr * kLDM + k] * s_main.b.ki.inv.Q0[k * kLDM + mc];
            inv += s;
        }
        s_INVb[mr * kC + mc] = f32_to_bf16_rn(inv * s_beta[mc]);
    }
    __syncthreads();

    // ---- phase E (all 4 waves, v_mmac): W_wy = INV_beta k_dec, U_base = INV_beta v -> rec.
    // Wave w owns columns w*32 + {0..31}: 2 x 16-col tiles, 2 tiles for W_wy + 2 for U_base ----
    {
        const uint32_t wave = tid >> 6;
        const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();
        const uint32_t dc0 = wave * 32u;
        const s16x4 a_inv = gfx936::ld_a_operand(reinterpret_cast<const __hip_bfloat16*>(s_INVb), kC);
        uint16_t* rw = reinterpret_cast<uint16_t*>(rec);
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            const uint32_t col0 = dc0 + dh * 16u;
            // K = 16: one v_mmac per tile (B: kdec/v are [t][d], NN layout -> ld_b_dkdv)
            const f32x4 aw = gfx936::mma_bf16_16x16x16(a_inv, ld_b_dkdv(s_main.b.kdec, kLD1, 0, col0), {0.f, 0.f, 0.f, 0.f});
            const f32x4 au = gfx936::mma_bf16_16x16x16(a_inv, ld_b_dkdv(s_main.b.qv.v, kLD1, 0, col0), {0.f, 0.f, 0.f, 0.f});
            float w0 = aw.x, w1 = aw.y, w2 = aw.z, w3 = aw.w;
            float u0 = au.x, u1 = au.y, u2 = au.z, u3 = au.w;
            transpose4(hi, w0, w1, w2, w3);
            transpose4(hi, u0, u1, u2, u3);
            const uint32_t off = lo * kD + col0 + 4u * hi;
            *reinterpret_cast<uint2*>(rw + off) = make_uint2(
                (uint32_t)f32_to_bf16_rn(w0) | ((uint32_t)f32_to_bf16_rn(w1) << 16),
                (uint32_t)f32_to_bf16_rn(w2) | ((uint32_t)f32_to_bf16_rn(w3) << 16));
            *reinterpret_cast<uint2*>(rw + kOfsUbase * 2 + off) = make_uint2(
                (uint32_t)f32_to_bf16_rn(u0) | ((uint32_t)f32_to_bf16_rn(u1) << 16),
                (uint32_t)f32_to_bf16_rn(u2) | ((uint32_t)f32_to_bf16_rn(u3) << 16));
        }
    }
}

// ---------------------------------------------------------------------------
// stage 2: fused recurrence + output, one (D_v slice of 64, head, sequence) per block.
// V3: single-v_mmac Mqk @ U reusing u_frag, float4 s_gexp loads, LDS = 15,872 B -> 4 blocks/CU!
// Total LDS: 4352 (s_W) + 4352 (s_Qu) + 4096 (s_KresT) + 2048 (s_Ubase) + 512 (s_Mqk) + 512 (s_gexp)
//          = 15,872 B (<= 16 KB -> 4 blocks/CU = 320 slots on 80 CUs, eliminating N=1 tail wave!)
// ---------------------------------------------------------------------------
// Note: __launch_bounds__(kNT, 2) gives the compiler a 128-VGPR budget (zero spills),
// while on BW1000 (512 VGPRs/SIMD, 64 KB LDS) <=128 VGPR + 15,872 B LDS runs at 4 blocks/CU!
__global__ void __launch_bounds__(kNT, 2) kda_stage2_recurrence_kernel(KdaArgs p) {
    const uint32_t h = blockIdx.y;
    const uint32_t dv0 = blockIdx.x * kDV;
    const int tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();

    __shared__ __align__(16) uint16_t s_W[kC * kLD2];
    __shared__ __align__(16) union {
        uint16_t Q[kC * kLD2];       // q_dec[t][dk], dead after Q @ S^T
        uint16_t U_T[kDV * kLDT];    // U^T[dv][t], only the 16 rows of the owning wave are touched
    } s_Qu;
    __shared__ __align__(16) uint16_t s_KresT[kD * kC];   // k_res^T[dk][t], 32 B rows
    __shared__ __align__(16) uint16_t s_Ubase[kC * kDV];
    __shared__ __align__(16) uint16_t s_Mqk[kC * kC];     // bf16[16, 16] = 512 B
    __shared__ __align__(16) float s_gexp[kD];

    const int32_t* seq_off = reinterpret_cast<const int32_t*>(p.ws);
    const int32_t* seq_order = seq_off + p.N + 2;
    const uint32_t n = (uint32_t)seq_order[blockIdx.z];
    const int32_t* cstart = reinterpret_cast<const int32_t*>(p.ws + header_bytes(p.N)) + p.max_chunks;
    const int32_t* clen = cstart + p.max_chunks;
    const uint8_t* data = p.ws + data_offset_bytes(p.N, p.max_chunks);
    const size_t st_base = ((size_t)n * p.H + h) * (size_t)(kD * kD);

    const int c0 = seq_off[n], c1 = seq_off[n + 1];
    const uint16_t* rec0 = reinterpret_cast<const uint16_t*>(data + ((size_t)h * p.max_chunks + c0) * kRecBytes);

    // per-thread mapping of the tile loads
    const int t = tid >> 4, d = (tid & 15) * 8;        // s_W / s_Q rows
    const int dk = tid >> 1, t0 = (tid & 1) * 8;       // s_KresT rows (16 bf16 = one uint4)
    const int ut = tid >> 3, ud = (tid & 7) * 8;       // s_Ubase rows (tid < 128)
    const __hip_bfloat16* Wb = reinterpret_cast<const __hip_bfloat16*>(s_W);
    const __hip_bfloat16* Qb = reinterpret_cast<const __hip_bfloat16*>(s_Qu.Q);
    const __hip_bfloat16* UTb = reinterpret_cast<const __hip_bfloat16*>(s_Qu.U_T);
    const __hip_bfloat16* KTb = reinterpret_cast<const __hip_bfloat16*>(s_KresT);
    const __hip_bfloat16* Mqkb = reinterpret_cast<const __hip_bfloat16*>(s_Mqk);

    // ---- prologue: S_reg <- initial_state[n, h, dv_row, kt*16 + 4*hi + {0..3}] (or zero) ----
    s16x4 S_reg[8];
    {
        const uint32_t dv = dv0 + wave * 16u + lo;
        uint32_t* w = reinterpret_cast<uint32_t*>(S_reg);
        if (p.initial_state != nullptr) {
            if (p.state_fp32) {
                const float4* src = reinterpret_cast<const float4*>(
                    static_cast<const float*>(p.initial_state) + st_base + (size_t)dv * kD);
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    const float4 x = src[kt * 4u + hi];
                    w[2 * kt] = (uint32_t)f32_to_bf16_rn(x.x) | ((uint32_t)f32_to_bf16_rn(x.y) << 16);
                    w[2 * kt + 1] = (uint32_t)f32_to_bf16_rn(x.z) | ((uint32_t)f32_to_bf16_rn(x.w) << 16);
                }
            } else {
                const uint2* src = reinterpret_cast<const uint2*>(
                    reinterpret_cast<const uint16_t*>(p.initial_state) + st_base + (size_t)dv * kD);
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    const uint2 x = src[kt * 4u + hi];
                    w[2 * kt] = x.x;
                    w[2 * kt + 1] = x.y;
                }
            }
        } else {
#pragma unroll
            for (int i = 0; i < 16; ++i) w[i] = 0u;
        }
    }

    // register-prefetched double buffer of the (head, chunk) records
    uint4 rW, rQ, rKr, rUb;
    uint32_t rM;
    float rG;
    auto prefetch = [&](const uint16_t* rec) {
        rW = *reinterpret_cast<const uint4*>(rec + t * kD + d);
        rQ = *reinterpret_cast<const uint4*>(rec + kOfsQdec * 2 + t * kD + d);
        rKr = *reinterpret_cast<const uint4*>(rec + kOfsKres * 2 + dk * kC + t0);
        if (tid < 128) {
            rUb = *reinterpret_cast<const uint4*>(rec + kOfsUbase * 2 + ut * kD + dv0 + ud);
            rM = reinterpret_cast<const uint32_t*>(rec)[kOfsMqk + tid];
            rG = reinterpret_cast<const float*>(rec)[kOfsGexp + tid];
        }
    };
    auto commit = [&]() {
        *reinterpret_cast<uint4*>(&s_W[t * kLD2 + d]) = rW;
        *reinterpret_cast<uint4*>(&s_Qu.Q[t * kLD2 + d]) = rQ;
        *reinterpret_cast<uint4*>(&s_KresT[dk * kC + t0]) = rKr;
        if (tid < 128) {
            *reinterpret_cast<uint4*>(&s_Ubase[ut * kDV + ud]) = rUb;
            reinterpret_cast<uint32_t*>(s_Mqk)[tid] = rM;
            s_gexp[tid] = rG;
        }
    };

    if (c0 < c1) {
        prefetch(rec0);
        __syncthreads();
        commit();
    }
    __syncthreads();

    for (int c = c0; c < c1; ++c) {
        const int32_t tok0 = cstart[c];   // already flattened token index in [0, B*T)
        const int32_t len = clen[c];
        const bool more = (c + 1 < c1);
        // (1) issue the loads of the next chunk before any v_mmac
        if (more)
            prefetch(reinterpret_cast<const uint16_t*>(data + ((size_t)h * p.max_chunks + c + 1) * kRecBytes));

        // (2) qS = q_dec @ S^T : row = token lo, col = dv_row + hi + {0,4,8,12}
        f32x4 qS = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt)
            qS = gfx936::mma_bf16_16x16x16(gfx936::ld_a_operand(Qb + kt * 16, kLD2), S_reg[kt], qS);
        // (3) wS = W_wy @ S^T
        f32x4 wS = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
        for (int kt = 0; kt < 8; ++kt)
            wS = gfx936::mma_bf16_16x16x16(gfx936::ld_a_operand(Wb + kt * 16, kLD2), S_reg[kt], wS);
        // (4) all waves are done reading s_Q before it becomes s_U_T
        __syncthreads();

        // (5) U = U_base - wS -> bf16 transposed to s_U_T[dv][t]; only owning wave's 16 rows
        {
            const float dw[4] = {wS.x, wS.y, wS.z, wS.w};
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t dv = wave * 16u + hi + 4u * i;
                const float u = bf16_to_f32(s_Ubase[lo * kDV + dv]) - dw[i];
                s_Qu.U_T[dv * kLDT + lo] = f32_to_bf16_rn(u);
            }
            asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");   // same-wave LDS write -> read ordering
        }

        // (6) out = qS + Mqk @ U (single v_mmac! u_frag is identical for both Phase 6 B and Phase 7 A!)
        const s16x4 u_frag = gfx936::ld_a_operand(UTb + wave * 16u * kLDT, kLDT);
        {
            const s16x4 a_mqk = gfx936::ld_a_operand(Mqkb, kC);
            qS = gfx936::mma_bf16_16x16x16(a_mqk, u_frag, qS);
            float v0 = qS.x, v1 = qS.y, v2 = qS.z, v3 = qS.w;
            transpose4(hi, v0, v1, v2, v3);
            if (lo < (uint32_t)len) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(p.out) +
                                ((size_t)(tok0 + lo) * p.H + h) * kD + dv0 + wave * 16u + 4u * hi;
                *reinterpret_cast<uint2*>(dst) = make_uint2(
                    (uint32_t)f32_to_bf16_rn(v0) | ((uint32_t)f32_to_bf16_rn(v1) << 16),
                    (uint32_t)f32_to_bf16_rn(v2) | ((uint32_t)f32_to_bf16_rn(v3) << 16));
            }
        }

        // (7) S_reg <- k_res^T @ U^T + S_reg * gexp, one v_mmac per 16-wide dk tile (reuses u_frag!)
        {
            uint32_t* w = reinterpret_cast<uint32_t*>(S_reg);
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const s16x4 b_kr = gfx936::ld_b_operand_nt(KTb + kt * (kC * kC), kC);
                const f32x4 ds = gfx936::mma_bf16_16x16x16(u_frag, b_kr, {0.f, 0.f, 0.f, 0.f});
                float d0 = ds.x, d1 = ds.y, d2 = ds.z, d3 = ds.w;
                transpose4(hi, d0, d1, d2, d3);
                const float4 gv = *reinterpret_cast<const float4*>(&s_gexp[kt * 16u + 4u * hi]);
                const uint32_t o0 = w[2 * kt], o1 = w[2 * kt + 1];
                w[2 * kt] = (uint32_t)f32_to_bf16_rn(d0 + bf16_to_f32((uint16_t)o0) * gv.x) |
                             ((uint32_t)f32_to_bf16_rn(d1 + bf16_to_f32((uint16_t)(o0 >> 16)) * gv.y) << 16);
                w[2 * kt + 1] = (uint32_t)f32_to_bf16_rn(d2 + bf16_to_f32((uint16_t)o1) * gv.z) |
                                ((uint32_t)f32_to_bf16_rn(d3 + bf16_to_f32((uint16_t)(o1 >> 16)) * gv.w) << 16);
            }
        }

        // (8) all waves are done reading this chunk's tiles -> refill with the prefetched one
        __syncthreads();
        if (more) commit();
        __syncthreads();
    }

    // ---- epilogue: final_state[n, h, dv_row, kt*16 + 4*hi + {0..3}] <- S_reg ----
    if (p.final_state != nullptr) {
        const uint32_t dv = dv0 + wave * 16u + lo;
        const uint32_t* w = reinterpret_cast<const uint32_t*>(S_reg);
        if (p.state_fp32) {
            float4* dst = reinterpret_cast<float4*>(static_cast<float*>(p.final_state) + st_base + (size_t)dv * kD);
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                float4 x;
                x.x = bf16_to_f32((uint16_t)w[2 * kt]);
                x.y = bf16_to_f32((uint16_t)(w[2 * kt] >> 16));
                x.z = bf16_to_f32((uint16_t)w[2 * kt + 1]);
                x.w = bf16_to_f32((uint16_t)(w[2 * kt + 1] >> 16));
                dst[kt * 4u + hi] = x;
            }
        } else {
            uint2* dst = reinterpret_cast<uint2*>(
                reinterpret_cast<uint16_t*>(p.final_state) + st_base + (size_t)dv * kD);
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                uint2 x;
                x.x = w[2 * kt];
                x.y = w[2 * kt + 1];
                dst[kt * 4u + hi] = x;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// entry point
// ---------------------------------------------------------------------------
hipError_t flash_kda_run(const KdaArgs& args, hipStream_t stream) {
    KdaArgs p = args;
    if (p.N == 0u || p.H == 0u) return hipSuccess;
    kda_build_chunks<<<1, 64, 0, stream>>>(p);
    if (p.max_chunks > 0u)
        kda_stage1_prep_kernel<<<dim3(p.max_chunks, p.H), kNT, 0, stream>>>(p);
    kda_stage2_recurrence_kernel<<<dim3(kD / kDV, p.H, p.N), kNT, 0, stream>>>(p);
    return hipGetLastError();
}

} // namespace flash_kda
