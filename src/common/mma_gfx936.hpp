// mma_gfx936.hpp -- Phase 0 device primitives for Hygon DCU BW1000 (gfx936).
//
// Zero-overhead wrappers around the native matrix-core instruction
//   v_mmac_f32_16x16x16_bf16   (D += A * B, 16x16x16, BF16 in / FP32 out)
// exposed by DTK as __builtin_amdgcn_mmac_f32_16x16x16bf16.
//
// Wavefront = 64 lanes. Each lane holds 4 bf16 of A, 4 bf16 of B and 4 fp32 of C/D.
//
// LANE MAPPING (verified against /opt/dtk/include/du_mma.hpp `du_load_matrix_sync`
// fragment layouts for matrix_a / matrix_b / accumulator, 16x16, and confirmed
// numerically on gfx936 silicon by test/test_mma_smoke.hip):
//
//   lane = threadIdx.x & 63 ; l_lo = lane & 15 ; l_hi = lane >> 4
//
//   A (16x16, M x K, logical row-major):  row = l_lo
//                                        k   = l_hi*4 + {0,1,2,3}   (4 contiguous bf16 along K)
//     -> for a row-major [M,K] global tile, lane reads A[row*K + 4*l_hi .. +3] as one 64-bit load.
//
//   B (16x16, K x N, logical col-major): k   = l_hi*4 + {0,1,2,3}
//                                        col = l_lo
//     -> for an NT layout where B is stored [N,K] row-major, element (k, col) lives at
//        B[col*K + k], i.e. lane reads B[col*K + 4*l_hi .. +3]: ALSO 4 contiguous bf16.
//
//   C/D (16x16, M x N, fp32 floatx4):     row = l_lo
//                                        col = l_hi + {0, 4, 8, 12}
//     -> a full 16x16 fp32 tile is row-major in memory: D[row*16 + col].
//
// Nothing here is "like" the AMD mapping -- it IS the ISA layout, so kernels can
// feed v_mmac directly from 64-bit global/LDS loads with no shuffles.

#pragma once

#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

namespace gfx936 {

// ---------------------------------------------------------------------------
// Error checking
// ---------------------------------------------------------------------------
#define GFX936_CUDA_CHECK(x)                                                        \
    do {                                                                            \
        hipError_t err_ = (x);                                                      \
        if (err_ != hipSuccess) {                                                   \
            fprintf(stderr, "HIP error %s at %s:%d -> %s\n", hipGetErrorString(err_), \
                    __FILE__, __LINE__, #x);                                        \
            abort();                                                                \
        }                                                                           \
    } while (0)

// ---------------------------------------------------------------------------
// Vector types used by the builtin
// ---------------------------------------------------------------------------
typedef short __attribute__((ext_vector_type(4))) s16x4;   // 4 x bf16 bit patterns (64-bit A/B operand)
typedef float __attribute__((ext_vector_type(4))) f32x4;   // 4 x fp32 C/D operand

// D = C + A * B. Low 16 bits of every lane of an input must be zero (the ISA
// reads only the upper 16 bits of each VGPR pair), which is what bf16packed()
// guarantees.
__device__ __forceinline__ f32x4 mma_bf16_16x16x16(s16x4 a, s16x4 b, f32x4 c) {
    return __builtin_amdgcn_mmac_f32_16x16x16bf16(a, b, c);
}

// ---------------------------------------------------------------------------
// bf16 <-> f32 conversion (round-to-nearest-even, no libm, single instruction)
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__ uint32_t f32_to_bits(float f) {
    return __builtin_bit_cast(uint32_t, f);
}
__host__ __device__ __forceinline__ float bits_to_f32(uint32_t u) {
    return __builtin_bit_cast(float, u);
}

// f32 -> bf16, round-to-nearest-even, returned as the 16-bit pattern.
// Bit-exact and identical on host and device (no libm, no DTK-specific helper).
__host__ __device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = f32_to_bits(f);
    // NaN -> canonical quiet NaN, Inf is preserved by the rounding below.
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t)((u >> 16) | 0x0040u);
    uint32_t rounded = u + 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t)(rounded >> 16);
}
// bf16 pattern -> f32 (bf16 is the top 16 bits of an f32).
__host__ __device__ __forceinline__ float bf16_to_f32(uint16_t u) {
    return bits_to_f32((uint32_t)u << 16);
}

// ---------------------------------------------------------------------------
// Branch-free hot-path variants of f32_to_bf16_rn. Identical result for every
// finite input and for +/-Inf; only NaN differs (keeps the input payload's top
// 16 bits instead of forcing the canonical quiet NaN).
// ---------------------------------------------------------------------------
__host__ __device__ __forceinline__ uint16_t f32_to_bf16_rn_fast(float x) {
    uint32_t u = f32_to_bits(x);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}
// Two bf16 in one dword: a in the low 16 bits, b in the high 16 bits.
// a in the low 16 bits, b in the high 16 bits. The rounded words are combined with one v_perm_b32
// (src1 = a -> bytes 0..3, src0 = b -> bytes 4..7; selector takes a[31:16] then b[31:16]).
__host__ __device__ __forceinline__ uint32_t pack2_bf16_rn_fast(float a, float b) {
#ifdef __HIP_DEVICE_COMPILE__
    uint32_t ua = f32_to_bits(a);
    uint32_t ub = f32_to_bits(b);
    ua += 0x7fffu + ((ua >> 16) & 1u);
    ub += 0x7fffu + ((ub >> 16) & 1u);
    return __builtin_amdgcn_perm(ub, ua, 0x07060302u);
#else
    return (uint32_t)f32_to_bf16_rn_fast(a) | ((uint32_t)f32_to_bf16_rn_fast(b) << 16);
#endif
}
// Same as packed_bf16x4 but branch-free (see f32_to_bf16_rn_fast).
__device__ __forceinline__ s16x4 pack4_bf16_rn_fast(float a, float b, float c, float d) {
    uint32_t w[2] = {pack2_bf16_rn_fast(a, b), pack2_bf16_rn_fast(c, d)};
    return *reinterpret_cast<const s16x4*>(w);
}

// Pack 4 rounded bf16 into the 64-bit A/B operand (4 packed 16-bit bf16 values).
__device__ __forceinline__ s16x4 packed_bf16x4(float x0, float x1, float x2, float x3) {
    uint32_t w[2];
    w[0] = (uint32_t)f32_to_bf16_rn(x0) | ((uint32_t)f32_to_bf16_rn(x1) << 16);
    w[1] = (uint32_t)f32_to_bf16_rn(x2) | ((uint32_t)f32_to_bf16_rn(x3) << 16);
    return *reinterpret_cast<const s16x4*>(w);
}
__device__ __forceinline__ s16x4 packed_bf16x4(const __hip_bfloat16* p) {
    return *reinterpret_cast<const s16x4*>(p);
}

// Unpack the 4 bf16 of an s16x4 operand (debug / reference only).
__device__ __forceinline__ void unpack_bf16x4(s16x4 v, float out[4]) {
    const uint32_t* w = reinterpret_cast<const uint32_t*>(&v);
    out[0] = bf16_to_f32((uint16_t)(w[0] & 0xffffu));
    out[1] = bf16_to_f32((uint16_t)(w[0] >> 16));
    out[2] = bf16_to_f32((uint16_t)(w[1] & 0xffffu));
    out[3] = bf16_to_f32((uint16_t)(w[1] >> 16));
}

// ---------------------------------------------------------------------------
// Lane -> (row/col/k) helpers. All compile to a few scalar ops.
// ---------------------------------------------------------------------------
__device__ __forceinline__ uint32_t lane_id() { return threadIdx.x & 63u; }
__device__ __forceinline__ uint32_t lane_lo() { return threadIdx.x & 15u; }   // l_lo
__device__ __forceinline__ uint32_t lane_hi() { return lane_id() >> 4; }    // l_hi

__device__ __forceinline__ uint32_t a_row() { return lane_lo(); }
__device__ __forceinline__ uint32_t a_k0() { return lane_hi() * 4u; }         // k = a_k0() + 0..3
__device__ __forceinline__ uint32_t b_col() { return lane_lo(); }
__device__ __forceinline__ uint32_t b_k0() { return lane_hi() * 4u; }         // k = b_k0() + 0..3
__device__ __forceinline__ uint32_t d_row() { return lane_lo(); }
__device__ __forceinline__ uint32_t d_col0() { return lane_hi(); }             // col = d_col0() + {0,4,8,12}

// Lane element index within the 16-wide K extent for the i-th packed bf16.
__device__ __forceinline__ uint32_t a_k(int i) { return a_k0() + i; }
__device__ __forceinline__ uint32_t b_k(int i) { return b_k0() + i; }

// A [M,K] row-major 64-bit load address for this lane (ld = leading dim in bf16).
__device__ __forceinline__ const __hip_bfloat16* a_ptr(const __hip_bfloat16* tile, uint32_t ld) {
    return tile + a_row() * ld + a_k0();
}
// B stored [N,K] row-major (NT). col = l_lo, k = l_hi*4 + i -> contiguous in k.
__device__ __forceinline__ const __hip_bfloat16* b_ptr_nt(const __hip_bfloat16* tile, uint32_t ldK) {
    return tile + b_col() * ldK + b_k0();
}

// ---------------------------------------------------------------------------
// 128-bit global load / store (uint4 = 16B). Adds no address space casts beyond
// what the compiler already emits; use on 16B-aligned addresses.
// ---------------------------------------------------------------------------
template <typename T>
__device__ __forceinline__ uint4 ld_global_v4(const T* p) {
    return *reinterpret_cast<const uint4*>(p);
}
template <typename T>
__device__ __forceinline__ void st_global_v4(T* p, uint4 v) {
    *reinterpret_cast<uint4*>(p) = v;
}
// 64-bit load of 4 bf16 (the natural A/B operand width for v_mmac).
__device__ __forceinline__ s16x4 ld_bf16x4(const __hip_bfloat16* p) {
    return *reinterpret_cast<const s16x4*>(p);
}
// Load this lane's A operand from a row-major [M,K] tile.
__device__ __forceinline__ s16x4 ld_a_operand(const __hip_bfloat16* tile, uint32_t ld) {
    return ld_bf16x4(a_ptr(tile, ld));
}
// Load this lane's B operand from an NT ([N,K] row-major) tile.
__device__ __forceinline__ s16x4 ld_b_operand_nt(const __hip_bfloat16* tile, uint32_t ldK) {
    return ld_bf16x4(b_ptr_nt(tile, ldK));
}
// Store this lane's 4 fp32 accumulators into a row-major [16,N] tile.
__device__ __forceinline__ void st_d_rowmajor(float* tile, uint32_t ld, f32x4 d) {
    float* out = tile + d_row() * ld + d_col0();
    out[0] = d.x; out[4] = d.y; out[8] = d.z; out[12] = d.w;
}

// ---------------------------------------------------------------------------
// LDS XOR swizzle for 64KB LDS, 32 banks x 4B.
//   A row-major fp32/bf16 tile of `ld` 32-bit words per row has a bank conflict
//   pattern that repeats every 8 rows (32 banks / ld mod 32). We XOR the 3 low
//   bits of the row index into the 3 low bits of the word index, so 32
//   consecutive lanes in a half-wave read 32 distinct banks.
//   Caveat: this is the generic form; tune in Phase 1+ against SQ_LDS_BANK_CONFLICT.
// ---------------------------------------------------------------------------
// Word index inside an unswizzled row-major tile (ld words per row).
__device__ __forceinline__ uint32_t lds_tile_word(uint32_t row, uint32_t col_word, uint32_t ld) {
    return row * ld + col_word;
}
// XOR the low 3 bits of `row` into the low 3 bits of the word index.
__device__ __forceinline__ uint32_t lds_swizzle_xor8(uint32_t word_idx, uint32_t row) {
    return word_idx ^ (row & 7u);
}

} // namespace gfx936
