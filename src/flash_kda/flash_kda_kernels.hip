// flash_kda_kernels.hip -- self-developed Flash-KDA forward (chunk = 16, D = 128) for gfx936.
//
//   kda_build_chunks             1 block x 64 thr : chunk table + seq_order[N] in device workspace
//   kda_stage1_prep_kernel       grid (H, max_chunks) x 256 thr : one (head, chunk) record;
//                                L2 norm, gate, cumsum, L / Mqk (v_mmac), (I+L)^-1, WY (W_wy, U_base)
//   kda_stage2_shared_kernel<64|128>  grid (128/D_v, H, N) x 4*D_v thr : one block = D_v columns
//                                of a (head, seq), one wave = 16 columns; state S^T[128, 16] slice in
//                                registers, W / Q / K_res^T / Mqk / g_exp staged in LDS once per chunk
// All matmuls use native __builtin_amdgcn_mmac_f32_16x16x16bf16; zero vendor BLAS libraries.

#include "../common/mma_gfx936.hpp"
#include "flash_kda_types.h"

#include <cstdlib>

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
constexpr int kLDTT = 16;         // pitch of the [d][t] bf16 tiles (k_dec^T, v^T, k_res^T)
constexpr int kLDM = 16;          // pitch of the fp32 [16][16] tiles L / T / A (16*16*4 = 1024 B each)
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
        f[2 * i] = __uint_as_float(w[i] << 16);
        f[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
    }
}

// round 8 fp32 to bf16 and return as packed uint4
__device__ __forceinline__ uint4 pack8_bf16(const float f[8]) {
    uint32_t w[4];
#pragma unroll
    for (int i = 0; i < 4; ++i)
        w[i] = gfx936::pack2_bf16_rn_fast(f[2 * i], f[2 * i + 1]);
    return make_uint4(w[0], w[1], w[2], w[3]);
}

// round 8 fp32 to bf16 and store as one 16B vector (16B aligned)
__device__ __forceinline__ void st8(uint16_t* p, const float f[8]) {
    *reinterpret_cast<uint4*>(p) = pack8_bf16(f);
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


// v_mmac operand of one 64-bit read (A: row = lo, k = 4*hi + {0..3}; NT B: col = lo, k = 4*hi + {0..3})
__device__ __forceinline__ s16x4 as_s16x4(uint2 u) { return *reinterpret_cast<const s16x4*>(&u); }

// 16B / 8B global loads pinned at program order (volatile asm + memory clobber): the compiler cannot
// sink them to their first use, so the HBM latency overlaps the independent work issued after them.
typedef uint32_t __attribute__((ext_vector_type(4))) u32x4;
typedef uint32_t __attribute__((ext_vector_type(2))) u32x2;
union U4 { u32x4 v; uint4 u; };
union U2 { u32x2 v; uint2 u; };
union MG { u32x4 v; uint4 m; float4 g; };     // Mqk (uint4) | g_exp (float4): disjoint thread sets
__device__ __forceinline__ U4 gld128(const void* p) {
    U4 r;
    r.u = *reinterpret_cast<const uint4*>(p);
    return r;
}
__device__ __forceinline__ U2 gld64(const void* p) {
    U2 r;
    r.u = *reinterpret_cast<const uint2*>(p);
    return r;
}

typedef float __attribute__((ext_vector_type(2))) f32x2;
__device__ __forceinline__ f32x4 mk4(const float* v) { return {v[0], v[1], v[2], v[3]}; }
constexpr f32x4 Z4 = {0.f, 0.f, 0.f, 0.f};

// v_mmac_f32_16x16x8_f32: C[16][16] = A[16][16] * B[16][16] (FP32, row-major, pitch `LD`), D = C + A*B.
// lane = lo | hi<<4 : A[lo][8*kb + 2*hi + {0,1}], B[8*kb + 2*hi + {0,1}][lo], C[lo][hi + {0,4,8,12}]
template <int LD>
__device__ __forceinline__ f32x4 mmac_f32_16(const float* X, const float* Y, f32x4 acc) {
    const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();
#pragma unroll
    for (int kb = 0; kb < 2; ++kb) {
        const uint32_t k0 = 8u * kb + 2u * hi;
        const f32x2 a = {X[lo * LD + k0], X[lo * LD + k0 + 1]};
        const f32x2 b = {Y[k0 * LD + lo], Y[(k0 + 1) * LD + lo]};
        acc = __builtin_amdgcn_mmac_f32_16x16x8f32(a, b, acc);
    }
    return acc;
}

__device__ __forceinline__ void st_acc4(float* tile, int LD, f32x4 a) {
    const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();
    tile[lo * LD + hi] = a.x; tile[lo * LD + hi + 4] = a.y;
    tile[lo * LD + hi + 8] = a.z; tile[lo * LD + hi + 12] = a.w;
}

// Single-wave LDS round trip: all lanes' ds_write are complete and visible before the next ds_read.
__device__ __forceinline__ void wave_lds_fence() {
    __builtin_amdgcn_wave_barrier();
    asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
    __builtin_amdgcn_wave_barrier();
}

// v_mmac operand from a [t][d] LDS tile with pitch 128 bf16 (16 t rows x 128 d), for a
// 16-wide K step kt: A row = l_lo, k = d = 16*kt + 4*l_hi + {0..3}; as the NT B operand of
// a [t][d] tile (B[k = t][col = l_lo] = tile[l_lo][k]) the address is the same.
__device__ __forceinline__ s16x4 ld_a128(const uint16_t* tile, uint32_t kt) {
    const uint2 u = *reinterpret_cast<const uint2*>(tile + gfx936::lane_lo() * kD + 16u * kt + 4u * gfx936::lane_hi());
    return *reinterpret_cast<const s16x4*>(&u);
}

// Store the per-row register tile R (row r = threadIdx.x >> 4, channels d0 + {0..7}) transposed into
// a [d][t] LDS tile with pitch kLDTT (t contiguous): R[r][d] -> tile[d][r].
// Lanes of an even/odd row pair exchange one word so every store is 32-bit (tile[d][r & ~1 .. +1]).
__device__ __forceinline__ void st_dT_tile(uint16_t* tile, const uint4& R) {
    const uint32_t r = threadIdx.x >> 4, d0 = (threadIdx.x & 15u) * 8u;
    const uint32_t words[4] = {R.x, R.y, R.z, R.w};
    const uint32_t odd = r & 1u;
    const uint32_t t_even = r & ~1u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t u = words[k];
        const uint32_t v = __shfl_xor(u, 16, 64);
        const uint32_t dw = odd
            ? ((v >> 16) | (u & 0xffff0000u))
            : ((u & 0xffffu) | ((v & 0xffffu) << 16));
        *reinterpret_cast<uint32_t*>(&tile[(d0 + 2u * k + odd) * kLDTT + t_even]) = dw;
    }
}

// v_mmac B operand from a transposed [d][t] tile (pitch kLDTT bf16, t contiguous):
// k = 4*l_hi + {0..3} (t), col = col0 + l_lo (d) -> one 64-bit LDS read.
__device__ __forceinline__ s16x4 ld_b_dT(const uint16_t* tile, uint32_t col0) {
    const uint2 u = *reinterpret_cast<const uint2*>(tile + col0 * kLDTT + 4u * gfx936::lane_hi() + gfx936::lane_lo() * kLDTT);
    return *reinterpret_cast<const s16x4*>(&u);
}

} // namespace

// ---------------------------------------------------------------------------
// chunk table
// ---------------------------------------------------------------------------
// C = 16 (kC) or 32 (kC32); the C = 16 instantiation is the unchanged V4.5 kernel.
template <int C>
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
        const int32_t nch = (int32_t)((len + C - 1) / C);
        if (tid == 0) seq_off[n] = (int32_t)off;
        for (int32_t c = 0; c < nch; ++c) {
            const int32_t gi = (int32_t)off + c;
            if ((gi & 63) == tid) {
                cseq[gi] = (int32_t)n;
                cstart[gi] = (int32_t)(start + (int64_t)c * C);
                clen[gi] = (int32_t)min<int64_t>(len - (int64_t)c * C, C);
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
// stage 1: per-chunk preparation (V4, 256 threads = 4 waves, 4 x __syncthreads, LDS 15,968 B)
//   A   all waves: L2 norm / gate -> G[16][128] (fp32); all threads prefetch p.v, rows 0..15 p.beta
//   A2  waves 0/1: cumsum g; threads 128..143: beta -> s_beta
//   B   all waves: k_dec / q_dec / k_inv (-> LDS [t][d]) / k_res in registers (1 exp2 + 1 rcp per elem;
//       qh / kh / the 3 exponentials stay fp32 end-to-end, each output is rounded to bf16 exactly once)
//   C   K-split x2: W0|W2 -> L (k = 0..63 | 64..127), W1|W3 -> Mqk (W1 regs + W3 lower part in s_M)
//   D   wave 0 only, zero __syncthreads: (I + L)^-1 by 3 doubling steps = 12 x v_mmac_f32_16x16x8f32
//       on 16x16 fp32 LDS tiles; waves 1-3 write Mqk, v^T, k_dec^T, k_res^T meanwhile
//   E   W_wy = INV_beta k_dec, U_base = INV_beta v (v_mmac, B operand = one 64-bit LDS read)
// Total LDS: 8,192 (G | q_dec + k_inv | k_dec^T + k_res^T) + 4,096 (k_dec | v^T) + 3 x 1,024
//            + 544 (s_M) + 64 (s_beta) = 15,968 B (<= 16 KB -> 4 blocks/CU)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kNT, 4) kda_stage1_prep_kernel(KdaArgs p) {
    const int32_t* seq_off = reinterpret_cast<const int32_t*>(p.ws);
    const uint32_t h = blockIdx.x;
    const int c = blockIdx.y;
    if (c >= seq_off[p.N + 1]) return;
    const int32_t* cseq = reinterpret_cast<const int32_t*>(p.ws + header_bytes(p.N));
    const int32_t tok0 = cseq[p.max_chunks + c];   // already flattened token index in [0, B*T)
    const int32_t len = cseq[2 * p.max_chunks + c];
    const int tid = threadIdx.x;

    __shared__ __align__(16) union {
        float G[kC * kD];                       // 8,192 B (Phase A..B; cumsum gate [16][128])
        struct {
            uint16_t qdec[kC * kD];            // 4,096 B (Phase C: q_dec [t][d])
            uint16_t kinv[kC * kD];            // 4,096 B (Phase C: k_inv [t][d])
        } b;
        struct {
            uint16_t kdecT[kD * kLDTT];        // 4,096 B (Phase E: k_dec^T [d][t])
            uint16_t kresT[kD * kLDTT];        // 4,096 B (k_res^T [d][t] -> HBM)
        } t;
    } s_main;
    __shared__ __align__(16) union {
        uint16_t kdec[kC * kD];               // 4,096 B (k_dec [t][d], Phase B..C)
        uint16_t vT[kD * kLDTT];              // 4,096 B (v^T [d][t], after Phase C .. E)
    } s_kv;
    __shared__ __align__(16) float s_L[kC * kLDM];       // 1,024 B (L -> L4)
    __shared__ __align__(16) float s_T[kC * kLDM];       // 1,024 B (L partial -> L2 / L8)
    __shared__ __align__(16) union {
        float A[kC * kLDM];                    // 1,024 B (A / A_inv)
        uint16_t INVb[kC * kC];                // 512 B (Phase E)
    } s_A;
    __shared__ __align__(16) float s_M[kC * (kC + 1) / 2];  // 544 B (Mqk lower part, k = 64..127)
    __shared__ __align__(16) float s_beta[kC];           // 64 B

    uint32_t* rec = reinterpret_cast<uint32_t*>(p.ws + data_offset_bytes(p.N, p.max_chunks)) +
                    ((size_t)c * p.H + h) * kRecElems;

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
            qh[i] = qf[i] * rq;
            kh[i] = kf[i] * rk;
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
            s_main.G[r * kD + d0 + i] = gf[i];
    } else {
        // Need sum16 inactive lanes to stay uniform inside warp; valid is uniform per 16-lane row!
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            qh[i] = 0.f;
            kh[i] = 0.f;
            s_main.G[r * kD + d0 + i] = 0.f;
        }
    }
    // all threads prefetch v (kept in registers until k_dec's LDS is dead); rows 0..15 prefetch beta
    uint4 r_v = make_uint4(0u, 0u, 0u, 0u);
    uint16_t r_beta = 0;
    if (valid) r_v = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(p.v) + tok_hd_off);
    if (tid >= 128 && tid < 144) {
        const int br = tid - 128;
        if (br < len) r_beta = reinterpret_cast<const uint16_t*>(p.beta)[(size_t)(tok0 + br) * p.H + h];
    }
    float mqk_lo[4] = {0.f, 0.f, 0.f, 0.f};   // wave 1: Mqk partial (k = 0..63)
    __syncthreads();

    // ---- phase A2: waves 0/1 race-free cumsum over t = 0..15 per channel d = tid;
    //      waves 2/3 store beta (v stays in registers until k_dec's LDS is dead) ----
    if (tid < kD) {
        float acc = 0.f;
#pragma unroll
        for (int t = 0; t < kC; ++t) {
            acc += s_main.G[t * kD + tid];
            s_main.G[t * kD + tid] = acc;
        }
        reinterpret_cast<float*>(rec)[kOfsGexp + tid] = exp2f(acc);
    }
    if (tid >= 128 && tid < 144) {
        const int br = tid - 128;
        s_beta[br] = (br < len) ? sigmoid_tanh(bf16_to_f32(r_beta)) : 0.f;
    }
    __syncthreads();

    const uint32_t wave = tid >> 6;

    // ---- phase B: k_dec, q_dec, k_inv, k_res in registers using 1 exp2 + 1 rcp per elem ----
    uint32_t kr0, kr1, kr2, kr3, kd0, kd1, kd2, kd3;
    {
        uint4 r_kd = make_uint4(0u, 0u, 0u, 0u);
        uint4 r_qd = make_uint4(0u, 0u, 0u, 0u);
        uint4 r_ki = make_uint4(0u, 0u, 0u, 0u);
        uint4 r_kr = make_uint4(0u, 0u, 0u, 0u);
        if (valid) {
            float en_f[8], ep_b[8], kres[8], tmp[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float gt = s_main.G[r * kD + d0 + i];
                const float gtot = s_main.G[(kC - 1) * kD + d0 + i];   // cumsum row 15 = g_total
                // fp32 all the way: no intermediate bf16 rounding, one pack per output
                ep_b[i] = exp2f(gt);
                en_f[i] = __frcp_rn(ep_b[i]);
                kres[i] = exp2f(gtot - gt);   // exponent <= 0: never overflows / NaN
            }
#pragma unroll
            for (int i = 0; i < 8; ++i) tmp[i] = kh[i] * ep_b[i];
            r_kd = pack8_bf16(tmp);
#pragma unroll
            for (int i = 0; i < 8; ++i) tmp[i] = (qh[i] * ep_b[i]) * p.scale_bf16;
            r_qd = pack8_bf16(tmp);
#pragma unroll
            for (int i = 0; i < 8; ++i) tmp[i] = kh[i] * en_f[i];
            r_ki = pack8_bf16(tmp);
#pragma unroll
            for (int i = 0; i < 8; ++i) tmp[i] = kh[i] * kres[i];
            r_kr = pack8_bf16(tmp);
        }
        __syncthreads();   // all waves finished reading s_main.G before s_main.b overwrites it
        *reinterpret_cast<uint4*>(&s_kv.kdec[r * kD + d0]) = r_kd;
        *reinterpret_cast<uint4*>(&s_main.b.qdec[r * kD + d0]) = r_qd;
        *reinterpret_cast<uint4*>(&s_main.b.kinv[r * kD + d0]) = r_ki;
        kr0 = r_kr.x; kr1 = r_kr.y; kr2 = r_kr.z; kr3 = r_kr.w;
        kd0 = r_kd.x; kd1 = r_kd.y; kd2 = r_kd.z; kd3 = r_kd.w;
    }
    __syncthreads();   // s_main.G is dead (its storage now holds q_dec / k_inv)

    // ---- phase C (K-split = 2; k_dec / q_dec / k_inv [t][d] in LDS, pitch 128):
    //      wave 0: L (k = 0..63)   -> s_L       wave 2: L (k = 64..127)   -> s_T
    //      wave 1: Mqk (k = 0..63) in regs      wave 3: Mqk lower part (k = 64..127) -> s_M ----
    {
        const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();
        const bool isL = (wave & 1u) == 0u;
        const uint32_t kt0 = (wave >> 1) * 4u;
        f32x4 acc = Z4;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t kt = kt0 + j;
            const s16x4 a = ld_a128(isL ? s_kv.kdec : s_main.b.qdec, kt);
            const s16x4 b = ld_a128(s_main.b.kinv, kt);
            acc = gfx936::mma_bf16_16x16x16(a, b, acc);
        }
        const float d[4] = {acc.x, acc.y, acc.z, acc.w};
        if (isL) {
            float* part = (wave == 0) ? s_L : s_T;
            const float bl = s_beta[lo];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t col = hi + 4u * i;
                part[lo * kLDM + col] = (lo > col) ? (d[i] * bl) : 0.f;
            }
        } else if (wave == 1) {
#pragma unroll
            for (int i = 0; i < 4; ++i) mqk_lo[i] = d[i];
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t col = hi + 4u * i;
                if (lo >= col) s_M[lo * (lo + 1u) / 2u + col] = d[i];
            }
        }
    }
    __syncthreads();   // s_main.G / q_dec / k_inv / k_dec are dead; s_T / s_M partials are complete

    // Q_dec -> rec as 8 x 16x16 tiles (tile kt = q_dec[t][16*kt .. +15]); each thread one 16B
    // row half, so a wavefront writes 1 KB contiguous. Must precede the k_dec^T / k_res^T stores,
    // which overlay s_main.b.qdec.
    {
        const int kt = tid >> 5, r = (tid >> 1) & 15, sub = (tid & 1) * 8;
        *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(rec) + kOfsQdec * 2 + kt * 256 + r * kC + sub) =
            *reinterpret_cast<const uint4*>(&s_main.b.qdec[r * kD + kt * 16 + sub]);
    }

    // ---- LDS is reused: k_dec^T and k_res^T ([d][t]) for phase D / E, v^T for phase E ----
    {
        const uint32_t kr[4] = {kr0, kr1, kr2, kr3};
        st_dT_tile(s_main.t.kresT, *reinterpret_cast<const uint4*>(kr));
        st_dT_tile(s_main.t.kdecT, make_uint4(kd0, kd1, kd2, kd3));
    }
    st_dT_tile(s_kv.vT, r_v);
    if (wave == 1) {
        // merge Mqk (own k = 0..63 + wave 3's k = 64..127) -> HBM
        const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();
        float m[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t col = hi + 4u * i;
            m[i] = (lo >= col) ? (mqk_lo[i] + s_M[lo * (lo + 1u) / 2u + col]) : 0.f;
        }
        transpose4(hi, m[0], m[1], m[2], m[3]);
        uint16_t* dst = reinterpret_cast<uint16_t*>(rec) + kOfsMqk * 2 + lo * kC + 4u * hi;
        *reinterpret_cast<uint2*>(dst) = make_uint2(
            gfx936::pack2_bf16_rn_fast(m[0], m[1]),
            gfx936::pack2_bf16_rn_fast(m[2], m[3]));
    }

    if (wave == 0) {
        // ---- phase D: (I + L)^-1 on one wave, (I - L)(I + L^2)(I + L^4)(I + L^8) = 12 x v_mmac_f32.
        // Every lane writes and reads whole tiles, so a wave-level fence replaces __syncthreads ----
        const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();
#pragma unroll
        for (int i = 0; i < 4; ++i) s_L[lo * kLDM + hi + 4u * i] += s_T[lo * kLDM + hi + 4u * i];
        wave_lds_fence();

        float a[4];   // running A_k = (I - L)(I + L^2)...(I + L^k)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t col = hi + 4u * i;
            a[i] = (lo == col) ? 1.f : ((lo > col) ? -s_L[lo * kLDM + col] : 0.f);
        }
        st_acc4(s_A.A, kLDM, mk4(a));
        wave_lds_fence();
        // L2 = L * L -> s_T ; A1 = A0 + A0 * L2
        st_acc4(s_T, kLDM, mmac_f32_16<kLDM>(s_L, s_L, Z4));
        wave_lds_fence();
        {
            const f32x4 t = mmac_f32_16<kLDM>(s_A.A, s_T, Z4);
            a[0] += t.x; a[1] += t.y; a[2] += t.z; a[3] += t.w;
            st_acc4(s_A.A, kLDM, mk4(a));
        }
        wave_lds_fence();
        // L4 = L2 * L2 -> s_L (L is dead) ; A2 = A1 + A1 * L4
        st_acc4(s_L, kLDM, mmac_f32_16<kLDM>(s_T, s_T, Z4));
        wave_lds_fence();
        {
            const f32x4 t = mmac_f32_16<kLDM>(s_A.A, s_L, Z4);
            a[0] += t.x; a[1] += t.y; a[2] += t.z; a[3] += t.w;
            st_acc4(s_A.A, kLDM, mk4(a));
        }
        wave_lds_fence();
        // L8 = L4 * L4 -> s_T ; INV = A2 + A2 * L8, scale col by beta -> s_INVb (overlays s_A)
        st_acc4(s_T, kLDM, mmac_f32_16<kLDM>(s_L, s_L, Z4));
        wave_lds_fence();
        {
            const f32x4 t = mmac_f32_16<kLDM>(s_A.A, s_T, Z4);
            a[0] += t.x; a[1] += t.y; a[2] += t.z; a[3] += t.w;
        }
        wave_lds_fence();   // all lanes finished reading s_A.A before it is overwritten
#pragma unroll
        for (int i = 0; i < 4; ++i)
            s_A.INVb[lo * kC + hi + 4u * i] = gfx936::f32_to_bf16_rn_fast(a[i] * s_beta[hi + 4u * i]);
    }
    __syncthreads();

    // ---- phase E (all 4 waves, v_mmac): W_wy = INV_beta k_dec, U_base = INV_beta v -> rec.
    // Wave 0 (just finished phase D) owns columns 96..127, waves 1-3 own 32 columns each:
    // 2 x 16-col tiles, 2 tiles for W_wy + 2 for U_base. All threads first drain k_res^T to HBM ----
    {
        const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();
        {
            const int dk = tid >> 1, t0 = (tid & 1) * 8;
            *reinterpret_cast<uint4*>(reinterpret_cast<uint16_t*>(rec) + kOfsKres * 2 + dk * kC + t0) =
                *reinterpret_cast<const uint4*>(&s_main.t.kresT[dk * kLDTT + t0]);
        }
        const uint32_t dc0 = (wave == 0) ? 96u : 32u * (wave - 1u);
        const s16x4 a_inv = gfx936::ld_a_operand(reinterpret_cast<const __hip_bfloat16*>(s_A.INVb), kC);
        uint16_t* rw = reinterpret_cast<uint16_t*>(rec);
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            const uint32_t col0 = dc0 + dh * 16u;
            // K = 16: one v_mmac per tile (B: kdec^T / v^T are [d][t], one 64-bit LDS read)
            const f32x4 aw = gfx936::mma_bf16_16x16x16(a_inv, ld_b_dT(s_main.t.kdecT, col0), Z4);
            const f32x4 au = gfx936::mma_bf16_16x16x16(a_inv, ld_b_dT(s_kv.vT, col0), Z4);
            float w0 = aw.x, w1 = aw.y, w2 = aw.z, w3 = aw.w;
            float u0 = au.x, u1 = au.y, u2 = au.z, u3 = au.w;
            transpose4(hi, w0, w1, w2, w3);
            transpose4(hi, u0, u1, u2, u3);
            const uint32_t off = (col0 >> 4) * 256u + lo * kC + 4u * hi;   // 512 B tile = one wavefront
            *reinterpret_cast<uint2*>(rw + off) = make_uint2(
                gfx936::pack2_bf16_rn_fast(w0, w1),
                gfx936::pack2_bf16_rn_fast(w2, w3));
            *reinterpret_cast<uint2*>(rw + kOfsUbase * 2 + off) = make_uint2(
                gfx936::pack2_bf16_rn_fast(u0, u1),
                gfx936::pack2_bf16_rn_fast(u2, u3));
        }
    }
}
// ---------------------------------------------------------------------------
// stage 2, Shared-LDS multi-wave (one wave = 16 D_v columns of a (head, sequence)):
//   DV = 64  -> 256 threads (4 waves),  grid (2, H, N),  LDS 15,616 B -> 4 blocks/CU
//   DV = 128 -> 512 threads (8 waves),  grid (1, H, N),  LDS 18,176 B -> 2 blocks/CU
// Per chunk every W_wy / Q_dec / K_res^T / Mqk / g_exp byte is read from the workspace exactly once
// by the whole block (uint4, 16B per thread) into LDS; each wave reads only its own U_base tile
// (one 512 B coalesced uint2 sweep) into registers. The state S^T[128, 16] slice lives in S_reg[8]
// (v_mmac B layout: k = dk = 16*kt + 4*hi + {0..3}, col = dv = 16*wave + lo).
// W / Q are [t][d] and K_res^T is [d][t] with pitch 128: a v_mmac operand is the contiguous
// 512 B LDS range [kt*256 .. +512) (zero bank conflicts), Mqk / g_exp are copied verbatim.
// LDS = 3 x 4,096 + 512 + 512 + (DV/16) x 16 x 20 x 2; 2 x __syncthreads() per chunk.
// s_U_T[wave][dv_local][t] pitch 20 bf16 (640 B per wave, conflict-free).
// ---------------------------------------------------------------------------
// On gfx936 (512 VGPRs/SIMD), minBlocks=2 for 256-thr gives a 128-VGPR budget (zero spill)
// while still running at 4 blocks/CU (16 waves/CU) in hardware.
template <int DV>
__global__ void __launch_bounds__(DV * 4, DV == 128 ? 1 : 2) kda_stage2_shared_kernel(KdaArgs p) {
    constexpr int kNW = DV / 16;            // waves = 16-column D_v slices per block
    constexpr int kNTH = DV * 4;            // threads
    constexpr int kLDU = 20;
    __shared__ __align__(16) uint16_t s_W[kC * kD];       // W_wy [t][d],   4,096 B
    __shared__ __align__(16) uint16_t s_Q[kC * kD];       // q_dec [t][d],  4,096 B
    __shared__ __align__(16) uint16_t s_KrT[kD * kC];     // k_res^T [d][t], 4,096 B
    __shared__ __align__(16) uint16_t s_M[kC * kC];       // Mqk,           512 B
    __shared__ __align__(16) float s_gexp[kD];            // g_exp,         512 B
    __shared__ __align__(16) uint16_t s_UT[kNW][kC][kLDU];// U^T[wave][dv_local][t], 640 B / wave

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t dv_blk = blockIdx.x * kNW + wave;      // 16-column slice of this wave
    const uint32_t h = blockIdx.y;
    const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();

    const int32_t* seq_off = reinterpret_cast<const int32_t*>(p.ws);
    const int32_t* seq_order = seq_off + p.N + 2;
    const uint32_t n = (uint32_t)seq_order[blockIdx.z];
    const int32_t* cstart = reinterpret_cast<const int32_t*>(p.ws + header_bytes(p.N)) + p.max_chunks;
    const int32_t* clen = cstart + p.max_chunks;
    const uint32_t* data = reinterpret_cast<const uint32_t*>(p.ws + data_offset_bytes(p.N, p.max_chunks));
    const size_t st_base = ((size_t)n * p.H + h) * (size_t)(kD * kD);

    // ---- prologue: S_reg <- initial_state[n, h, dv = 16*dv_blk + lo, 16*kt + 4*hi + {0..3}] ----
    s16x4 S_reg[8];
    {
        const uint32_t dv = dv_blk * 16u + lo;
        uint32_t* w = reinterpret_cast<uint32_t*>(S_reg);
        if (p.initial_state != nullptr) {
            if (p.state_fp32) {
                const float4* src = reinterpret_cast<const float4*>(
                    static_cast<const float*>(p.initial_state) + st_base + (size_t)dv * kD);
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    const float4 x = src[kt * 4u + hi];
                    w[2 * kt] = gfx936::pack2_bf16_rn_fast(x.x, x.y);
                    w[2 * kt + 1] = gfx936::pack2_bf16_rn_fast(x.z, x.w);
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

    const int c0 = seq_off[n], c1 = seq_off[n + 1];
    auto ld_tile16 = [lo, hi](const uint16_t* tile, int kt) __attribute__((always_inline)) -> s16x4 {
        const uint2 u = *reinterpret_cast<const uint2*>(&tile[(uint32_t)kt * 256u + lo * kC + 4u * hi]);
        return *reinterpret_cast<const s16x4*>(&u);
    };
    // (1') software pipeline: W | Q | K_res^T | Mqk | g_exp | U_base of a chunk are read into registers
    //     before they are needed; chunk c + 1 is issued right after chunk c's registers were committed
    //     to LDS, so its HBM latency hides behind steps (2) .. (5) of chunk c.
    const uint32_t t2 = tid & 255u;      // DV = 128: threads 256..511 load Q (same role as tid < 256)
    U4 p_w, p_q, p_kr;
    MG p_mg;
    U2 p_ru;
    const uint16_t* rec = reinterpret_cast<const uint16_t*>(data + ((size_t)c0 * p.H + h) * kRecElems);
    if (c0 < c1) {
        const uint4* src4 = reinterpret_cast<const uint4*>(rec);
        p_w = gld128(src4 + t2);
        p_q = gld128(src4 + 256u + t2);
        p_kr = gld128(src4 + 512u + t2);
        if (t2 < 32u) {
            p_mg.m = gld128(src4 + kOfsMqk / 4u + t2).u;
        } else if (t2 < 64u) {
            p_mg.m = gld128(reinterpret_cast<const float*>(rec) + kOfsGexp + (t2 - 32u) * 4u).u;
        }
        p_ru = gld64(rec + kOfsUbase * 2u + dv_blk * 256u + lo * kC + 4u * hi);
    }
    for (int c = c0; c < c1; ++c) {
        // (1) whole block: W | Q | K_res^T (3 x 4 KB) + Mqk + g_exp, straight from the registers
        if constexpr (kNTH == 512) {
            if (tid < 256u) {
                *reinterpret_cast<uint4*>(&s_W[tid * 8u]) = p_w.u;
                *reinterpret_cast<uint4*>(&s_KrT[tid * 8u]) = p_kr.u;
            } else {
                *reinterpret_cast<uint4*>(&s_Q[t2 * 8u]) = p_q.u;
                if (t2 < 32u) *reinterpret_cast<uint4*>(&s_M[t2 * 8u]) = p_mg.m;
                else if (t2 < 64u) *reinterpret_cast<float4*>(&s_gexp[(t2 - 32u) * 4u]) = p_mg.g;
            }
        } else {
            *reinterpret_cast<uint4*>(&s_W[tid * 8u]) = p_w.u;
            *reinterpret_cast<uint4*>(&s_Q[t2 * 8u]) = p_q.u;
            *reinterpret_cast<uint4*>(&s_KrT[t2 * 8u]) = p_kr.u;
            if (t2 < 32u) {
                *reinterpret_cast<uint4*>(&s_M[t2 * 8u]) = p_mg.m;
            } else if (t2 < 64u) {
                *reinterpret_cast<float4*>(&s_gexp[(t2 - 32u) * 4u]) = p_mg.g;
            }
        }
        // own U_base tile only (16x16 bf16 = 4 elements per lane), one 512 B coalesced uint2 sweep
        const uint2 rU = p_ru.u;
        if (c + 1 < c1) {   // next chunk's reads are in flight during (2) .. (5)
            const uint4* src4 = reinterpret_cast<const uint4*>(
                data + ((size_t)(c + 1) * p.H + h) * kRecElems);
            p_w = gld128(src4 + t2);
            p_q = gld128(src4 + 256u + t2);
            p_kr = gld128(src4 + 512u + t2);
            if (t2 < 32u) {
                p_mg.m = gld128(src4 + kOfsMqk / 4u + t2).u;
            } else if (t2 < 64u) {
                p_mg.m = gld128(reinterpret_cast<const float*>(src4) + kOfsGexp + (t2 - 32u) * 4u).u;
            }
            p_ru = gld64(reinterpret_cast<const uint16_t*>(src4) + kOfsUbase * 2u + dv_blk * 256u + lo * kC + 4u * hi);
        }
        __syncthreads();   // #2: LDS staging of this chunk is complete

        // (2) qS = q_dec @ S^T, wS = W_wy @ S^T : row = token lo, col = dv_local = hi + {0,4,8,12}
        f32x4 qS = Z4, wS = Z4;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            qS = gfx936::mma_bf16_16x16x16(ld_tile16(s_Q, kt), S_reg[kt], qS);
            wS = gfx936::mma_bf16_16x16x16(ld_tile16(s_W, kt), S_reg[kt], wS);
        }

        // (3) U = U_base - wS -> bf16 U^T[dv_local][t] in the wave's private LDS tile; lane holds
        //     t = lo, dv_local = 4*hi + i
        {
            float u0 = wS.x, u1 = wS.y, u2 = wS.z, u3 = wS.w;
            transpose4(hi, u0, u1, u2, u3);
            const uint16_t* ub = reinterpret_cast<const uint16_t*>(&rU);
            const float u[4] = {bf16_to_f32(ub[0]) - u0, bf16_to_f32(ub[1]) - u1,
                                bf16_to_f32(ub[2]) - u2, bf16_to_f32(ub[3]) - u3};
#pragma unroll
            for (int i = 0; i < 4; ++i)
                s_UT[wave][4u * hi + i][lo] = gfx936::f32_to_bf16_rn_fast(u[i]);
        }
        wave_lds_fence();
        // u_frag: lane holds U^T[dv_local = lo][t = 4*hi + {0..3}] = B[k = t][col = dv_local]
        const s16x4 u_frag = as_s16x4(*reinterpret_cast<const uint2*>(&s_UT[wave][lo][4u * hi]));

        // (4) out = qS + Mqk @ U -> bf16 rows (t = lo, dv_local = 4*hi + {0..3})
        qS = gfx936::mma_bf16_16x16x16(
            as_s16x4(*reinterpret_cast<const uint2*>(&s_M[lo * kC + 4u * hi])), u_frag, qS);
        {
            float v0 = qS.x, v1 = qS.y, v2 = qS.z, v3 = qS.w;
            transpose4(hi, v0, v1, v2, v3);
            if (lo < (uint32_t)clen[c]) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(p.out) +
                                ((size_t)cstart[c] + lo) * p.H * kD + h * kD + dv_blk * 16u + 4u * hi;
                *reinterpret_cast<uint2*>(dst) = make_uint2(
                    gfx936::pack2_bf16_rn_fast(v0, v1), gfx936::pack2_bf16_rn_fast(v2, v3));
            }
        }

        // (5) S_reg <- k_res^T @ U^T + S_reg * g_exp: A = U^T (row = dv_local = lo, k = t),
        //     B = k_res^T[dk = lo][t = 4*hi + i] (B[k = t][col = dk]), g_exp from LDS
        {
            uint32_t* w = reinterpret_cast<uint32_t*>(S_reg);
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const f32x4 ds = gfx936::mma_bf16_16x16x16(u_frag, ld_tile16(s_KrT, kt), Z4);
                float d0 = ds.x, d1 = ds.y, d2 = ds.z, d3 = ds.w;
                transpose4(hi, d0, d1, d2, d3);
                const float4 gv = *reinterpret_cast<const float4*>(&s_gexp[kt * 16 + 4 * hi]);
                const uint32_t o0 = w[2 * kt], o1 = w[2 * kt + 1];
                const s16x4 nw = gfx936::pack4_bf16_rn_fast(
                    d0 + __uint_as_float(o0 << 16) * gv.x,
                    d1 + __uint_as_float(o0 & 0xffff0000u) * gv.y,
                    d2 + __uint_as_float(o1 << 16) * gv.z,
                    d3 + __uint_as_float(o1 & 0xffff0000u) * gv.w);
                *reinterpret_cast<uint2*>(&w[2 * kt]) = *reinterpret_cast<const uint2*>(&nw);
            }
        }
        __syncthreads();    // #2: all waves done reading this chunk's LDS
    }

    // ---- epilogue: final_state[n, h, dv, kt*16 + 4*hi + {0..3}] <- S_reg ----
    if (p.final_state != nullptr) {
        const uint32_t dv = dv_blk * 16u + lo;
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

// ===========================================================================
// chunk = 32 path (V5). Everything below is additive: the chunk = 16 kernels above are untouched.
// ===========================================================================
namespace {

constexpr int kH = 16;            // 16-row sub-block (kC stays 16 in here, kC32 is the chunk)

// st_dT_tile for an explicit source row r (the C = 32 stage 1 owns two rows per thread)
__device__ __forceinline__ void st_dT_tile_r(uint16_t* tile, const uint4& R, uint32_t r) {
    const uint32_t d0 = (threadIdx.x & 15u) * 8u;
    const uint32_t words[4] = {R.x, R.y, R.z, R.w};
    const uint32_t odd = r & 1u;
    const uint32_t t_even = r & ~1u;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t u = words[k];
        const uint32_t v = __shfl_xor(u, 16, 64);
        const uint32_t dw = odd
            ? ((v >> 16) | (u & 0xffff0000u))
            : ((u & 0xffffu) | ((v & 0xffffu) << 16));
        *reinterpret_cast<uint32_t*>(&tile[(d0 + 2u * k + odd) * kLDTT + t_even]) = dw;
    }
}

// (I + L)^-1 = (I - L)(I + L^2)(I + L^4)(I + L^8) for a strictly lower 16x16 L (pitch 16, fp32),
// same 6 steps as the chunk = 16 phase D. L is destroyed, T is scratch. Wave-local: every lane writes and reads whole tiles, so a
// wave-level fence replaces __syncthreads.
// returns the inverse in accumulator layout (row = lo, col = 4*hi + {0..3}); A holds the same tile.
__device__ __forceinline__ f32x4 inv_unit_tri16(float* L, float* T, float* A) {
    const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();
    float a[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint32_t col = hi + 4u * i;
        a[i] = (lo == col) ? 1.f : ((lo > col) ? -L[lo * kLDM + col] : 0.f);
    }
    st_acc4(A, kLDM, mk4(a));
    wave_lds_fence();
    st_acc4(T, kLDM, mmac_f32_16<kLDM>(L, L, Z4));            // T = L2
    wave_lds_fence();
    {
        const f32x4 t = mmac_f32_16<kLDM>(A, T, Z4);          // A1 = A0 + A0 * L2
        a[0] += t.x; a[1] += t.y; a[2] += t.z; a[3] += t.w;
        st_acc4(A, kLDM, mk4(a));
    }
    wave_lds_fence();
    st_acc4(L, kLDM, mmac_f32_16<kLDM>(T, T, Z4));            // L = L4
    wave_lds_fence();
    {
        const f32x4 t = mmac_f32_16<kLDM>(A, L, Z4);          // A2 = A1 + A1 * L4
        a[0] += t.x; a[1] += t.y; a[2] += t.z; a[3] += t.w;
        st_acc4(A, kLDM, mk4(a));
    }
    wave_lds_fence();
    st_acc4(T, kLDM, mmac_f32_16<kLDM>(L, L, Z4));            // T = L8
    wave_lds_fence();
    const f32x4 t = mmac_f32_16<kLDM>(A, T, Z4);              // INV = A2 + A2 * L8
    a[0] += t.x; a[1] += t.y; a[2] += t.z; a[3] += t.w;
    st_acc4(A, kLDM, mk4(a));
    wave_lds_fence();
    return mk4(a);
}

// acc -> bf16 [16][16] tile (row = lo, col = 4*hi + {0..3}), skipping the transpose4 exchange
__device__ __forceinline__ void st_bf16_tile(uint16_t* dst, const float m[4]) {
    const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();
    *reinterpret_cast<uint2*>(dst + lo * kC + 4u * hi) = make_uint2(
        gfx936::pack2_bf16_rn_fast(m[0], m[1]),
        gfx936::pack2_bf16_rn_fast(m[2], m[3]));
}

// ---------------------------------------------------------------------------
// stage 1, chunk = 32 (256 threads = 4 waves, 12 x __syncthreads, LDS 21,632 B -> 3 blocks/CU)
// Overflow-free exponentials (every exponent is <= 0, so exp2f never returns inf), exactly the
// torch_ref.py C > 16 branch (per 16x16 sub-block reference row):
//   A   thread = (r_lo = tid >> 4, r_hi = r_lo + 16, d0 = (tid & 15) * 8): L2 norm + raw gate of
//       both rows -> G[32][128]; prefetch v of both rows; threads 0..31 prefetch beta
//   A2  threads 0..127: cumsum over t = 0..31 per channel, g_exp = 2^G[31]; threads 0..31: s_beta
//   B   per element (g0 = G[0], g15 = G[15], g16 = G[16], g31 = G[31]); all exponents <= 0:
//         k_dec  = kh * 2^G[t]                        rows 0..15 | 16..31
//         q_dec  = qh * 2^G[t] * scale                -> HBM (two 16x16 tiles)
//         k_c0   = kh * 2^(g0  - G[t])  t = 0..15     k_c1  = kh * 2^(g16 - G[t])  t = 16..31
//         k_c10  = kh * 2^(g15 - G[t])  t = 0..15
//         k_r10  = kh * 2^(G[t] - g15)  t = 16..31    q_r10 = qh * 2^(G[t] - g15) * scale
//         k_res  = kh * 2^(g31 - G[t])                -> HBM ([d][t] tiles)
//       everything except q_dec stays in registers; only the 3 tiles of the current product
//       are staged in s_main (slot[0] = A rows, slot[1] = B rows, slot[2] = k_c) -> no s_kc
//   C1  three sync steps: L00 / M00 (slot = k_dec0 | q_dec0 | k_c0), then L11 / M11
//       (k_dec1 | q_dec1 | k_c1), then L10 / M10 (k_r10 | q_r10 | k_c10):
//       wave 0: L = tril / full (k_dec k_c^T) * beta     wave 1: M = tril (q_dec k_c^T, 0)
//       during the last step wave 2: A00 = (I + L00)^-1, wave 3: A11 = (I + L11)^-1 in parallel
//   D   exact block inverse: A10 = -A11 @ L10 @ A00 (wave 3, scratch = dead s_A11). Wave 2 / 3 scale
//       the columns by beta -> INVb00 (-> dead s_L11), INVb10, INVb11 (-> dead s_X0). Meanwhile all
//       256 threads build k_res^T / k_dec^T, k_res^T goes to HBM, then v^T takes its slots
//   E   wave w owns D_v columns 32w .. 32w+31: W0 = INVb00 k_dec0, U0 = INVb00 v0,
//       W1 = INVb10 k_dec0 + INVb11 k_dec1, U1 = INVb10 v0 + INVb11 v1 (v_mmac, B = 64-bit LDS read)
// Total LDS: 16,384 (s_main = G | 4 x 4 KB slots) + 1,024 (s_X0: L00 | INVb10 + INVb11) + 1,024 (L11 |
//   INVb00) + 3 x 1,024 (L10, A00, A11) + 128 (beta) = 21,632 B (<= 21,845 -> 3 blocks/CU)
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(kNT, 2) kda_stage1_c32_kernel(KdaArgs p) {
    const int32_t* seq_off = reinterpret_cast<const int32_t*>(p.ws);
    const uint32_t h = blockIdx.x;
    const int c = blockIdx.y;
    if (c >= seq_off[p.N + 1]) return;
    const int32_t* cseq = reinterpret_cast<const int32_t*>(p.ws + header_bytes(p.N));
    const int32_t tok0 = cseq[p.max_chunks + c];   // already flattened token index in [0, B*T)
    const int32_t len = cseq[2 * p.max_chunks + c];
    const int tid = threadIdx.x;

    // s_main = 4 slots of 4 KB: G[32][128] | three [t][d] tiles of the current product (slot[2] =
    // k_c) | inverse scratch Tw[2] in slot[3] | [d][t] tiles k_res^T / k_dec^T, then v^T.
    __shared__ __align__(16) union {
        float G[kC32 * kD];                                           // 16,384 B (A .. B)
        uint16_t S[4][kH * kD];                                       // 4 x 4,096 B slots (C1 .. E)
        struct {
            uint16_t _s0[kH * kD], _s1[kH * kD], _s2[kH * kD];
            float Tw[2][kC * kLDM];                                   //       2,048 B (C2 scratch, slot[3])
            float L10[kC * kLDM];                                     //       1,024 B (C2..D, slot[3] upper half)
        } tw;
    } s_main;
    __shared__ __align__(16) union {
        float L00[kC * kLDM];                                         // 1,024 B (C1 .. C2 input of D)
        struct {
            uint16_t INVb10[kC * kC];                                 //   512 B (D .. E)
            uint16_t INVb11[kC * kC];                                 //   512 B (D .. E)
        } inv;
    } s_X0;
    __shared__ __align__(16) union {
        float L11[kC * kLDM];                                         // 1,024 B (C1 .. C2 input of D)
        uint16_t INVb00[kC * kC];                                     //   512 B (D .. E)
    } s_L11;
    __shared__ __align__(16) float s_A00[kC * kLDM];                   // 1,024 B (C2 .. D)
    __shared__ __align__(16) float s_A11[kC * kLDM];                   // 1,024 B (C2 .. D: inverse out, then tmp)
    __shared__ __align__(16) float s_beta[kC32];                       //   128 B
    // Total LDS = 16,384 + 4 x 1,024 + 128 = 20,608 B (<= 21,504 B -> 3 blocks/CU!)
    uint16_t* rec = reinterpret_cast<uint16_t*>(p.ws + data_offset_bytes(p.N, p.max_chunks)) +
                    ((size_t)c * p.H + h) * kRecElems32 * 2u;

    // ---- phase A: two rows per thread (r_lo = 0..15, r_hi = 16..31), channels d0 .. d0+7 ----
    const int r_lo = tid >> 4;
    const int r_hi = r_lo + kH;
    const int d0 = (tid & 15) * 8;
    const bool valid_lo = (r_lo < len), valid_hi = (r_hi < len);
    const size_t tok0_off = ((size_t)tok0 * p.H + h) * kD + d0;
    const size_t row_stride = (size_t)p.H * kD;
    const bool gated = (p.A_log != nullptr);

    float qh0[8], kh0[8], qh1[8], kh1[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) { qh0[i] = 0.f; kh0[i] = 0.f; qh1[i] = 0.f; kh1[i] = 0.f; }
#pragma unroll
    for (int half = 0; half < 2; ++half) {
        const bool valid = half ? valid_hi : valid_lo;
        float* qh = half ? qh1 : qh0;
        float* kh = half ? kh1 : kh0;
        const size_t roff = tok0_off + (size_t)((half ? kH : 0) + r_lo) * row_stride;
        if (valid) {
            float qf[8], kf[8], gf[8];
            ld8(reinterpret_cast<const uint16_t*>(p.q) + roff, qf);
            ld8(reinterpret_cast<const uint16_t*>(p.k) + roff, kf);
            ld8(reinterpret_cast<const uint16_t*>(p.g) + roff, gf);
            float sq = 0.f, sk = 0.f;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                sq += qf[i] * qf[i];
                sk += kf[i] * kf[i];
            }
            // sum16 needs the 16 lanes of a row group to be uniform: valid is per 16-lane row
            const float rq = rsqrtf(sum16(sq) + 1e-6f);
            const float rk = rsqrtf(sum16(sk) + 1e-6f);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                qh[i] = qf[i] * rq;
                kh[i] = kf[i] * rk;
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
                s_main.G[((half ? kH : 0) + r_lo) * kD + d0 + i] = gf[i];
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i)
                s_main.G[((half ? kH : 0) + r_lo) * kD + d0 + i] = 0.f;
        }
    }
    uint4 r_v0 = make_uint4(0u, 0u, 0u, 0u), r_v1 = make_uint4(0u, 0u, 0u, 0u);
    uint16_t r_beta = 0;
    if (valid_lo) r_v0 = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(p.v) + tok0_off + (size_t)r_lo * row_stride);
    if (valid_hi) r_v1 = *reinterpret_cast<const uint4*>(reinterpret_cast<const uint16_t*>(p.v) + tok0_off + (size_t)r_hi * row_stride);
    if (tid < kC32 && tid < len)
        r_beta = reinterpret_cast<const uint16_t*>(p.beta)[(size_t)(tok0 + tid) * p.H + h];
    __syncthreads();

    // ---- phase A2: cumsum over t = 0..31 per channel d = tid ----
    if (tid < kD) {
        float acc = 0.f;
#pragma unroll 1
        for (int t = 0; t < kC32; ++t) {
            acc += s_main.G[t * kD + tid];
            s_main.G[t * kD + tid] = acc;
        }
        reinterpret_cast<float*>(rec)[kOfsGexp32 + tid] = exp2f(acc);
    }
    if (tid < kC32) s_beta[tid] = (tid < len) ? sigmoid_tanh(bf16_to_f32(r_beta)) : 0.f;
    __syncthreads();

    // ---- phase B: all exponentials in registers (fp32 end-to-end, one bf16 rounding per output).
    //      q_dec goes straight to HBM: this thread's 16 B of the (d0 >> 4)-th 512 B tile ----
    // ---- phase B: minimal overflow-free exponentials (g_ref=0 for 0..15, g_ref=g15 for 16..31) ----
    //      For t=0..15:  G[t] in [-115,0] -> k_r0 == k_dec0, q_r0 == q_dec0, k_c0 = kh0 * rcp(2^G[t])
    //      For t=16..31: G[t]-g15 in [-115,0] -> k_r1 == k_r10, q_r1 == q_r10, k_c1 = kh1 * rcp(2^(G[t]-g15)),
    //                    k_dec1 = kh1 * (e1 * 2^g15), q_dec1 = qh1 * (e1 * 2^g15) * scale!
    uint4 u_kd0, u_kd1, u_q0, u_q1, u_kc0, u_kc1, u_kr10, u_qr10, u_kc10, u_kres0, u_kres1;
    {
        const uint4 zz = make_uint4(0u, 0u, 0u, 0u);
        u_kd0 = u_kd1 = u_q0 = u_q1 = u_kc0 = u_kc1 = zz;
        u_kr10 = u_qr10 = u_kc10 = u_kres0 = u_kres1 = zz;
        float e[8], t[8];
        const uint32_t qtile = (uint32_t)(d0 >> 4) * 256u + r_lo * kH + (uint32_t)(d0 & 15);
        if (valid_lo) {
            const uint32_t go = r_lo * kD + d0;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                e[i] = exp2f(s_main.G[go + i]);
                t[i] = kh0[i] * e[i];
            }
            u_kd0 = pack8_bf16(t);
#pragma unroll
            for (int i = 0; i < 8; ++i) t[i] = (qh0[i] * e[i]) * p.scale_bf16;
            u_q0 = pack8_bf16(t);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                t[i] = kh0[i] * __frcp_rn(e[i]);                                                    // k_c0 (ref=0)
            u_kc0 = pack8_bf16(t);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                t[i] = kh0[i] * exp2f(s_main.G[(kH - 1) * kD + d0 + i] - s_main.G[go + i]);         // k_c10 (ref=g15)
            u_kc10 = pack8_bf16(t);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                t[i] = kh0[i] * exp2f(s_main.G[(kC32 - 1) * kD + d0 + i] - s_main.G[go + i]);       // k_res
            u_kres0 = pack8_bf16(t);
        }
        *reinterpret_cast<uint4*>(rec + kOfsQ0 * 2u + qtile) = u_q0;
        if (valid_hi) {
            const uint32_t go = r_hi * kD + d0;
            float eg15[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float g15 = s_main.G[(kH - 1) * kD + d0 + i];
                e[i] = exp2f(s_main.G[go + i] - g15);                                               // 2^(G - g15) <= 1
                eg15[i] = exp2f(g15);
                t[i] = kh1[i] * e[i];
            }
            u_kr10 = pack8_bf16(t);
#pragma unroll
            for (int i = 0; i < 8; ++i) t[i] = (qh1[i] * e[i]) * p.scale_bf16;
            u_qr10 = pack8_bf16(t);
#pragma unroll
            for (int i = 0; i < 8; ++i) t[i] = kh1[i] * __frcp_rn(e[i]);                            // k_c1 (ref=g15)
            u_kc1 = pack8_bf16(t);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const float edec = e[i] * eg15[i];                                                  // 2^G[t]
                t[i] = kh1[i] * edec;
            }
            u_kd1 = pack8_bf16(t);
#pragma unroll
            for (int i = 0; i < 8; ++i) t[i] = (qh1[i] * (e[i] * eg15[i])) * p.scale_bf16;
            u_q1 = pack8_bf16(t);
#pragma unroll
            for (int i = 0; i < 8; ++i)
                t[i] = kh1[i] * exp2f(s_main.G[(kC32 - 1) * kD + d0 + i] - s_main.G[go + i]);       // k_res
            u_kres1 = pack8_bf16(t);
        }
        *reinterpret_cast<uint4*>(rec + kOfsQ1 * 2u + qtile) = u_q1;
    }
    __syncthreads();   // all waves finished reading s_main.G
    const uint32_t wave = tid >> 6;
    const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();
    const uint32_t o_lo = r_lo * kD + d0, o_hi = r_hi * kD + d0;
    // ---- phase C1, step 1: L00 / M00 (reference = own first row -> exp <= 0)
    {
        *reinterpret_cast<uint4*>(&s_main.S[0][o_lo]) = u_kd0;      // k_dec rows 0..15
        *reinterpret_cast<uint4*>(&s_main.S[1][o_lo]) = u_q0;       // q_dec rows 0..15
        *reinterpret_cast<uint4*>(&s_main.S[2][o_lo]) = u_kc0;      // k_c  rows 0..15
    }
    __syncthreads();
    if (wave == 0 || wave == 1) {
        const bool isL = (wave == 0);
        f32x4 acc = Z4;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt)
            acc = gfx936::mma_bf16_16x16x16(ld_a128(s_main.S[wave], kt), ld_a128(s_main.S[2], kt), acc);
        const float d[4] = {acc.x, acc.y, acc.z, acc.w};
        if (isL) {
            const float bl = s_beta[lo];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t col = hi + 4u * i;
                s_X0.L00[lo * kLDM + col] = (lo > col) ? (d[i] * bl) : 0.f;
            }
        } else {
            float m[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) m[i] = (lo >= (hi + 4u * i)) ? d[i] : 0.f;
            transpose4(hi, m[0], m[1], m[2], m[3]);
            st_bf16_tile(rec + kOfsM00 * 2u, m);
        }
    }
    __syncthreads();
    // ---- phase C1, step 2: L11 / M11 (ref = g15 -> u_kr10 / u_qr10 / u_kc1)
    {
        *reinterpret_cast<uint4*>(&s_main.S[0][o_lo]) = u_kr10;
        *reinterpret_cast<uint4*>(&s_main.S[1][o_lo]) = u_qr10;
        *reinterpret_cast<uint4*>(&s_main.S[2][o_lo]) = u_kc1;
    }
    __syncthreads();
    if (wave == 2 || wave == 3) {
        f32x4 acc = Z4;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt)
            acc = gfx936::mma_bf16_16x16x16(ld_a128(s_main.S[wave - 2u], kt), ld_a128(s_main.S[2], kt), acc);
        const float d[4] = {acc.x, acc.y, acc.z, acc.w};
        if (wave == 2) {
            const float bl = s_beta[kH + lo];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t col = hi + 4u * i;
                s_L11.L11[lo * kLDM + col] = (lo > col) ? (d[i] * bl) : 0.f;
            }
        } else {
            float m[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) m[i] = (lo >= (hi + 4u * i)) ? d[i] : 0.f;
            transpose4(hi, m[0], m[1], m[2], m[3]);
            st_bf16_tile(rec + kOfsM11 * 2u, m);
        }
    }
    __syncthreads();
    // ---- off-diagonal sub-block (rows 16..31 x cols 0..15, reference = g15):
    //      S[0]=u_kr10 and S[1]=u_qr10 are already in LDS! Only swap S[2] <- u_kc10!
    {
        *reinterpret_cast<uint4*>(&s_main.S[2][o_lo]) = u_kc10;
    }
    __syncthreads();

    // ---- phase C2 + D: L10 / M10 and both diagonal inverses are independent (one wave each)
    if (wave == 0) {
        f32x4 acc = Z4;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt)
            acc = gfx936::mma_bf16_16x16x16(ld_a128(s_main.S[0], kt), ld_a128(s_main.S[2], kt), acc);
        const float bl = s_beta[kH + lo];
        const float d[4] = {acc.x, acc.y, acc.z, acc.w};
#pragma unroll
        for (int i = 0; i < 4; ++i) s_main.tw.L10[lo * kLDM + hi + 4u * i] = d[i] * bl;     // full matrix
    } else if (wave == 1) {
        f32x4 acc = Z4;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt)
            acc = gfx936::mma_bf16_16x16x16(ld_a128(s_main.S[1], kt), ld_a128(s_main.S[2], kt), acc);
        float m[4] = {acc.x, acc.y, acc.z, acc.w};
        transpose4(hi, m[0], m[1], m[2], m[3]);
        st_bf16_tile(rec + kOfsM10 * 2u, m);
    }
    const f32x4 inv = (wave >= 2)
        ? inv_unit_tri16((wave == 2) ? s_X0.L00 : s_L11.L11, s_main.tw.Tw[wave - 2], (wave == 2) ? s_A00 : s_A11)
        : Z4;
    __syncthreads();

    // ---- phase D (cont.): A10 = -A11 @ L10 @ A00 on wave 3, column scaling by beta -> INVb.
    //      Meanwhile all 256 threads build the [d][t] tiles (the 3 product tiles are dead) ----
    {
        st_dT_tile_r(s_main.S[0], u_kres0, r_lo);                   // slot[0] = k_res^T rows 0..15
        st_dT_tile_r(s_main.S[1], u_kres1, r_lo);                   // slot[1] = k_res^T rows 16..31
        st_dT_tile_r(s_main.S[2], u_kd0, r_lo);                     // slot[2] = k_dec^T rows 0..15
        // slot[3] still holds s_main.tw.L10 during wave 3's A10 compute; u_kd1 goes to slot[3] after sync!
        if (wave == 2) {
            float m[4] = {inv.x * s_beta[hi], inv.y * s_beta[hi + 4u],
                          inv.z * s_beta[hi + 8u], inv.w * s_beta[hi + 12u]};
            transpose4(hi, m[0], m[1], m[2], m[3]);
            st_bf16_tile(s_L11.INVb00, m);                           // s_L11.L11 is dead
        } else if (wave == 3) {
            // tmp = -A11 @ L10 -> s_A11 (fence before overwrite!), A10 = tmp @ A00 (registers)
            const f32x4 neg_t = -mmac_f32_16<kLDM>(s_A11, s_main.tw.L10, Z4);
            wave_lds_fence();
            st_acc4(s_A11, kLDM, neg_t);
            wave_lds_fence();
            const f32x4 a10 = mmac_f32_16<kLDM>(s_A11, s_A00, Z4);
            float m[4] = {a10.x * s_beta[hi], a10.y * s_beta[hi + 4u],
                          a10.z * s_beta[hi + 8u], a10.w * s_beta[hi + 12u]};
            transpose4(hi, m[0], m[1], m[2], m[3]);
            st_bf16_tile(s_X0.inv.INVb10, m);
            float n[4] = {inv.x * s_beta[kH + hi], inv.y * s_beta[kH + hi + 4u],
                          inv.z * s_beta[kH + hi + 8u], inv.w * s_beta[kH + hi + 12u]};
            transpose4(hi, n[0], n[1], n[2], n[3]);
            st_bf16_tile(s_X0.inv.INVb11, n);
        }
    }
    __syncthreads();

    // ---- k_res^T -> HBM: all 256 threads write both tiles (1 uint4 each = 4 KB), then v^T + k_dec1^T ----
    {
        const int dk = tid >> 1, t0 = (tid & 1) * 8;
        *reinterpret_cast<uint4*>(rec + kOfsKr0 * 2u + dk * kH + t0) =
            *reinterpret_cast<const uint4*>(s_main.S[0] + dk * kLDTT + t0);
        *reinterpret_cast<uint4*>(rec + kOfsKr1 * 2u + dk * kH + t0) =
            *reinterpret_cast<const uint4*>(s_main.S[1] + dk * kLDTT + t0);
    }
    __syncthreads();
    st_dT_tile_r(s_main.S[0], r_v0, r_lo);                      // slot[0] = v^T rows 0..15
    st_dT_tile_r(s_main.S[1], r_v1, r_lo);                      // slot[1] = v^T rows 16..31
    st_dT_tile_r(s_main.S[3], u_kd1, r_lo);                     // slot[3] = k_dec^T rows 16..31 (L10 dead!)
    __syncthreads();

    // ---- phase E (all 4 waves, v_mmac): wave w owns D_v columns 32w .. 32w+31 ----
    {
        const s16x4 a00 = gfx936::ld_a_operand(reinterpret_cast<const __hip_bfloat16*>(s_L11.INVb00), kC);
        const s16x4 a10 = gfx936::ld_a_operand(reinterpret_cast<const __hip_bfloat16*>(s_X0.inv.INVb10), kC);
        const s16x4 a11 = gfx936::ld_a_operand(reinterpret_cast<const __hip_bfloat16*>(s_X0.inv.INVb11), kC);
        const uint32_t dc0 = 32u * wave;
#pragma unroll
        for (int dh = 0; dh < 2; ++dh) {
            const uint32_t col0 = dc0 + dh * 16u;
            const s16x4 b_k0 = ld_b_dT(s_main.S[2], col0);
            const s16x4 b_k1 = ld_b_dT(s_main.S[3], col0);
            const s16x4 b_v0 = ld_b_dT(s_main.S[0], col0);
            const s16x4 b_v1 = ld_b_dT(s_main.S[1], col0);
            float w0[4], w1[4], u0[4], u1[4];
            {
                const f32x4 a = gfx936::mma_bf16_16x16x16(a00, b_k0, Z4);
                w0[0] = a.x; w0[1] = a.y; w0[2] = a.z; w0[3] = a.w;
            }
            {
                const f32x4 a = gfx936::mma_bf16_16x16x16(a11, b_k1, gfx936::mma_bf16_16x16x16(a10, b_k0, Z4));
                w1[0] = a.x; w1[1] = a.y; w1[2] = a.z; w1[3] = a.w;
            }
            {
                const f32x4 a = gfx936::mma_bf16_16x16x16(a00, b_v0, Z4);
                u0[0] = a.x; u0[1] = a.y; u0[2] = a.z; u0[3] = a.w;
            }
            {
                const f32x4 a = gfx936::mma_bf16_16x16x16(a11, b_v1, gfx936::mma_bf16_16x16x16(a10, b_v0, Z4));
                u1[0] = a.x; u1[1] = a.y; u1[2] = a.z; u1[3] = a.w;
            }
            transpose4(hi, w0[0], w0[1], w0[2], w0[3]);
            transpose4(hi, w1[0], w1[1], w1[2], w1[3]);
            transpose4(hi, u0[0], u0[1], u0[2], u0[3]);
            transpose4(hi, u1[0], u1[1], u1[2], u1[3]);
            const uint32_t off = (col0 >> 4) * 256u + lo * kC + 4u * hi;   // 512 B tile = one wavefront
            *reinterpret_cast<uint2*>(rec + off) = make_uint2(
                gfx936::pack2_bf16_rn_fast(w0[0], w0[1]), gfx936::pack2_bf16_rn_fast(w0[2], w0[3]));
            *reinterpret_cast<uint2*>(rec + kOfsW1 * 2u + off) = make_uint2(
                gfx936::pack2_bf16_rn_fast(w1[0], w1[1]), gfx936::pack2_bf16_rn_fast(w1[2], w1[3]));
            *reinterpret_cast<uint2*>(rec + kOfsU0 * 2u + off) = make_uint2(
                gfx936::pack2_bf16_rn_fast(u0[0], u0[1]), gfx936::pack2_bf16_rn_fast(u0[2], u0[3]));
            *reinterpret_cast<uint2*>(rec + kOfsU1 * 2u + off) = make_uint2(
                gfx936::pack2_bf16_rn_fast(u1[0], u1[1]), gfx936::pack2_bf16_rn_fast(u1[2], u1[3]));
        }
    }
}

// ---------------------------------------------------------------------------
// stage 2, chunk = 32 (256 threads = 4 waves, grid (2, H, N), LDS 18,432 B -> 3 blocks/CU = 240 slots!)
// Union W|KrT (8 KB) and Q|UT (8 KB) shrinks LDS from 31.7 KB (2 blk/CU = 160 < 192 -> 2 waves!)
// down to 18.4 KB (3 blk/CU = 240 >= 192 -> SINGLE WAVE, zero tail!). KrT loads overlap with O0/O1!
// ---------------------------------------------------------------------------
__global__ void __launch_bounds__(256, 2) kda_stage2_c32_kernel(KdaArgs p) {
    constexpr int kNW = 4;                  // waves = 16-column D_v slices per block
    constexpr int kLDU = 20;
    __shared__ __align__(16) union {
        uint16_t W[2][kC * kD];             // 8,192 B (Stage A: W_wy rows 0..15 | 16..31)
        uint16_t KrT[2][kD * kC];           // 8,192 B (Stage B: k_res^T cols 0..15 | 16..31)
    } s_wk;
    __shared__ __align__(16) union {
        uint16_t Q[2][kC * kD];             // 8,192 B (Stage A: q_dec rows 0..15 | 16..31)
        uint16_t UT[2][kNW][kC][kLDU];      // 5,120 B (Stage B: U^T[sub][wave][dv_local][t])
    } s_qu;
    __shared__ __align__(16) uint16_t s_M[3][kC * kC];       // 1,536 B (M00 | M10 | M11)
    __shared__ __align__(16) float s_gexp[kD];               //   512 B (g_exp)
    // Total LDS = 8,192 + 8,192 + 1,536 + 512 = 18,432 B (3 blocks/CU on gfx936!)

    const uint32_t tid = threadIdx.x;
    const uint32_t wave = tid >> 6;
    const uint32_t dv_blk = blockIdx.x * kNW + wave;      // 16-column slice of this wave
    const uint32_t h = blockIdx.y;
    const uint32_t lo = gfx936::lane_lo(), hi = gfx936::lane_hi();

    const int32_t* seq_off = reinterpret_cast<const int32_t*>(p.ws);
    const int32_t* seq_order = seq_off + p.N + 2;
    const uint32_t n = (uint32_t)seq_order[blockIdx.z];
    const int32_t* cstart = reinterpret_cast<const int32_t*>(p.ws + header_bytes(p.N)) + p.max_chunks;
    const int32_t* clen = cstart + p.max_chunks;
    const uint32_t* data = reinterpret_cast<const uint32_t*>(p.ws + data_offset_bytes(p.N, p.max_chunks));
    const size_t st_base = ((size_t)n * p.H + h) * (size_t)(kD * kD);

    // ---- prologue: S_reg <- initial_state[n, h, dv = 16*dv_blk + lo, 16*kt + 4*hi + {0..3}] ----
    s16x4 S_reg[8];
    {
        const uint32_t dv = dv_blk * 16u + lo;
        uint32_t* w = reinterpret_cast<uint32_t*>(S_reg);
        if (p.initial_state != nullptr) {
            if (p.state_fp32) {
                const float4* src = reinterpret_cast<const float4*>(
                    static_cast<const float*>(p.initial_state) + st_base + (size_t)dv * kD);
#pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    const float4 x = src[kt * 4u + hi];
                    w[2 * kt] = gfx936::pack2_bf16_rn_fast(x.x, x.y);
                    w[2 * kt + 1] = gfx936::pack2_bf16_rn_fast(x.z, x.w);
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

    const int c0 = seq_off[n], c1 = seq_off[n + 1];
    auto ld_t16 = [lo, hi](const uint16_t* tile, int kt) __attribute__((always_inline)) -> s16x4 {
        const uint2 u = *reinterpret_cast<const uint2*>(&tile[(uint32_t)kt * 256u + lo * kC + 4u * hi]);
        return *reinterpret_cast<const s16x4*>(&u);
    };
    // Zero-spill loop (VGPR=88, scr=0, LDS=18,432 B -> 3 blk/CU = 240 >= 192 slots); KrT prefetches
    // into registers before #2 so its HBM latency hides behind #2 + UT + O0/O1!
    for (int c = c0; c < c1; ++c) {
        const uint16_t* rec = reinterpret_cast<const uint16_t*>(data + ((size_t)c * p.H + h) * kRecElems32);
        const uint4* src4 = reinterpret_cast<const uint4*>(rec);
        *reinterpret_cast<uint4*>(s_wk.W[0] + tid * 8u) = src4[0u * 256u + tid];
        *reinterpret_cast<uint4*>(s_wk.W[1] + tid * 8u) = src4[1u * 256u + tid];
        *reinterpret_cast<uint4*>(s_qu.Q[0] + tid * 8u) = src4[2u * 256u + tid];
        *reinterpret_cast<uint4*>(s_qu.Q[1] + tid * 8u) = src4[3u * 256u + tid];
        if (tid < 96u) {
            *reinterpret_cast<uint4*>(&s_M[tid >> 5][(tid & 31u) * 8u]) = src4[kOfsM00 / 4u + tid];
        } else if (tid < 128u) {
            const uint32_t gi = tid - 96u;
            *reinterpret_cast<float4*>(&s_gexp[gi * 4u]) =
                *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(rec) + kOfsGexp32 + gi * 4u);
        }
        const uint2 rU0 = *reinterpret_cast<const uint2*>(rec + kOfsU0 * 2u + dv_blk * 256u + lo * kC + 4u * hi);
        const uint2 rU1 = *reinterpret_cast<const uint2*>(rec + kOfsU1 * 2u + dv_blk * 256u + lo * kC + 4u * hi);
        __syncthreads();   // #1: W / Q / M / g_exp ready

        // (2) qS = q_dec @ S^T, wS = W_wy @ S^T for both 16-row sub-blocks
        f32x4 qS0 = Z4, qS1 = Z4, wS0 = Z4, wS1 = Z4;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const s16x4 s = S_reg[kt];
            qS0 = gfx936::mma_bf16_16x16x16(ld_t16(s_qu.Q[0], kt), s, qS0);
            qS1 = gfx936::mma_bf16_16x16x16(ld_t16(s_qu.Q[1], kt), s, qS1);
            wS0 = gfx936::mma_bf16_16x16x16(ld_t16(s_wk.W[0], kt), s, wS0);
            wS1 = gfx936::mma_bf16_16x16x16(ld_t16(s_wk.W[1], kt), s, wS1);
        }
        const uint4 p_kr0 = src4[4u * 256u + tid];
        const uint4 p_kr1 = src4[5u * 256u + tid];
        __syncthreads();   // #2: W and Q are dead -> reuse for KrT and UT

        // (3) Write wave-private UT into s_qu.UT (no cross-wave sync needed for UT!)
        auto to_UT = [&](f32x4 wS, const uint2& rU, uint16_t* ut) __attribute__((always_inline)) {
            float u0 = wS.x, u1 = wS.y, u2 = wS.z, u3 = wS.w;
            transpose4(hi, u0, u1, u2, u3);
            const uint16_t* ub = reinterpret_cast<const uint16_t*>(&rU);
            ut[(4u * hi + 0u) * kLDU + lo] = gfx936::f32_to_bf16_rn_fast(bf16_to_f32(ub[0]) - u0);
            ut[(4u * hi + 1u) * kLDU + lo] = gfx936::f32_to_bf16_rn_fast(bf16_to_f32(ub[1]) - u1);
            ut[(4u * hi + 2u) * kLDU + lo] = gfx936::f32_to_bf16_rn_fast(bf16_to_f32(ub[2]) - u2);
            ut[(4u * hi + 3u) * kLDU + lo] = gfx936::f32_to_bf16_rn_fast(bf16_to_f32(ub[3]) - u3);
        };
        to_UT(wS0, rU0, &s_qu.UT[0][wave][0][0]);
        to_UT(wS1, rU1, &s_qu.UT[1][wave][0][0]);
        wave_lds_fence();
        const s16x4 u0 = as_s16x4(*reinterpret_cast<const uint2*>(&s_qu.UT[0][wave][lo][4u * hi]));
        const s16x4 u1 = as_s16x4(*reinterpret_cast<const uint2*>(&s_qu.UT[1][wave][lo][4u * hi]));

        // (4) out = qS + M @ U -> bf16 rows (overlaps with in-flight KrT prefetch!)
        const s16x4 m00 = as_s16x4(*reinterpret_cast<const uint2*>(&s_M[0][lo * kC + 4u * hi]));
        const s16x4 m10 = as_s16x4(*reinterpret_cast<const uint2*>(&s_M[1][lo * kC + 4u * hi]));
        const s16x4 m11 = as_s16x4(*reinterpret_cast<const uint2*>(&s_M[2][lo * kC + 4u * hi]));
        {
            const f32x4 o0 = gfx936::mma_bf16_16x16x16(m00, u0, qS0);
            float v0 = o0.x, v1 = o0.y, v2 = o0.z, v3 = o0.w;
            transpose4(hi, v0, v1, v2, v3);
            if (lo < (uint32_t)clen[c]) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(p.out) +
                                ((size_t)cstart[c] + lo) * p.H * kD + h * kD + dv_blk * 16u + 4u * hi;
                *reinterpret_cast<uint2*>(dst) = make_uint2(
                    gfx936::pack2_bf16_rn_fast(v0, v1), gfx936::pack2_bf16_rn_fast(v2, v3));
            }
            const f32x4 o1 = gfx936::mma_bf16_16x16x16(m11, u1, gfx936::mma_bf16_16x16x16(m10, u0, qS1));
            v0 = o1.x; v1 = o1.y; v2 = o1.z; v3 = o1.w;
            transpose4(hi, v0, v1, v2, v3);
            if (kH + lo < (uint32_t)clen[c]) {
                uint16_t* dst = reinterpret_cast<uint16_t*>(p.out) +
                                ((size_t)cstart[c] + kH + lo) * p.H * kD + h * kD + dv_blk * 16u + 4u * hi;
                *reinterpret_cast<uint2*>(dst) = make_uint2(
                    gfx936::pack2_bf16_rn_fast(v0, v1), gfx936::pack2_bf16_rn_fast(v2, v3));
            }
        }
        *reinterpret_cast<uint4*>(s_wk.KrT[0] + tid * 8u) = p_kr0;
        *reinterpret_cast<uint4*>(s_wk.KrT[1] + tid * 8u) = p_kr1;
        __syncthreads();   // #3: KrT ready in LDS

        // (5) S_reg <- (k_res0^T @ U0^T + k_res1^T @ U1^T) + S_reg * g_exp
        {
            uint32_t* w = reinterpret_cast<uint32_t*>(S_reg);
#pragma unroll
            for (int kt = 0; kt < 8; ++kt) {
                const uint2 k0 = *reinterpret_cast<const uint2*>(&s_wk.KrT[0][(uint32_t)kt * 256u + lo * kC + 4u * hi]);
                const uint2 k1 = *reinterpret_cast<const uint2*>(&s_wk.KrT[1][(uint32_t)kt * 256u + lo * kC + 4u * hi]);
                const f32x4 ds = gfx936::mma_bf16_16x16x16(u1, as_s16x4(k1),
                                                           gfx936::mma_bf16_16x16x16(u0, as_s16x4(k0), Z4));
                float d0 = ds.x, d1 = ds.y, d2 = ds.z, d3 = ds.w;
                transpose4(hi, d0, d1, d2, d3);
                const float4 gv = *reinterpret_cast<const float4*>(&s_gexp[kt * 16 + 4 * hi]);
                const uint32_t o0 = w[2 * kt], o1 = w[2 * kt + 1];
                const s16x4 nw = gfx936::pack4_bf16_rn_fast(
                    d0 + __uint_as_float(o0 << 16) * gv.x,
                    d1 + __uint_as_float(o0 & 0xffff0000u) * gv.y,
                    d2 + __uint_as_float(o1 << 16) * gv.z,
                    d3 + __uint_as_float(o1 & 0xffff0000u) * gv.w);
                *reinterpret_cast<uint2*>(&w[2 * kt]) = *reinterpret_cast<const uint2*>(&nw);
            }
        }
        __syncthreads();   // #4: all waves done with KrT/g_exp before next chunk
    }

    // ---- epilogue: final_state[n, h, dv, kt*16 + 4*hi + {0..3}] <- S_reg ----
    if (p.final_state != nullptr) {
        const uint32_t dv = dv_blk * 16u + lo;
        const uint32_t* w = reinterpret_cast<uint32_t*>(S_reg);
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

} // namespace

// ---------------------------------------------------------------------------
// 2-stage pipeline (all launches on `stream`, no host sync):
//   chunk table -> stage 1 per (head, chunk) record -> stage 2 per (D_v slice, head, sequence)
// ---------------------------------------------------------------------------
hipError_t flash_kda_run(const KdaArgs& args, hipStream_t stream) {
    KdaArgs p = args;
    if (p.N == 0u || p.H == 0u) return hipSuccess;
    hipError_t err;
    if (p.chunk == kC32) {
        // chunk = 32 (V5): half the chunks, half the serial stage-2 steps / barriers
        kda_build_chunks<kC32><<<1, 64, 0, stream>>>(p);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
        kda_stage1_c32_kernel<<<dim3(p.H, p.max_chunks), kNT, 0, stream>>>(p);
        err = hipGetLastError();
        if (err != hipSuccess) return err;
        kda_stage2_c32_kernel<<<dim3(2, p.H, p.N), 256, 0, stream>>>(p);
        return hipGetLastError();
    }
    kda_build_chunks<kC><<<1, 64, 0, stream>>>(p);
    err = hipGetLastError();
    if (err != hipSuccess) return err;
    kda_stage1_prep_kernel<<<dim3(p.H, p.max_chunks), kNT, 0, stream>>>(p);
    err = hipGetLastError();
    if (err != hipSuccess) return err;
    // Stage 2 D_v slice per block (4-wave / 8-wave Shared-LDS variants); default = 4 waves.
    static const int dv = []() {
        const char* e = getenv("FLASH_KDA_S2_DV");
        return (e && atoi(e) == 128) ? 128 : 64;
    }();
    if (dv == 128)
        kda_stage2_shared_kernel<128><<<dim3(kD / 128, p.H, p.N), 512, 0, stream>>>(p);
    else
        kda_stage2_shared_kernel<64><<<dim3(kD / 64, p.H, p.N), 256, 0, stream>>>(p);
    return hipGetLastError();
}

} // namespace flash_kda
