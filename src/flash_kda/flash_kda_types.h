// flash_kda_types.h -- shared argument block for the self-developed gfx936 Flash-KDA forward.
// Pure host/device C++ (no torch), so binding.cpp can be compiled host-only with g++.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

namespace flash_kda {

constexpr int kC = 16;      // chunk length (tokens)
constexpr int kD = 128;     // head dim (D_k == D_v)
constexpr int kDV = 64;     // D_v slice owned by one stage-2 block

struct KdaArgs {
    const __hip_bfloat16* q;        // [B, T, H, 128]
    const __hip_bfloat16* k;
    const __hip_bfloat16* v;
    const __hip_bfloat16* g;        // [B, T, H, 128]
    const __hip_bfloat16* beta;     // [B, T, H]
    const float* A_log;             // [H] or null
    const float* dt_bias;           // [H, 128] or null
    __hip_bfloat16* out;            // [B, T, H, 128]
    const void* initial_state;      // [N, H, 128(D_v), 128(D_k)] bf16 / fp32, or null
    void* final_state;              // [N, H, 128, 128] bf16 / fp32, or null
    const int64_t* cu_seqlens;      // [N+1] on device, or null (fixed batch)
    uint8_t* ws;                    // varlen: int32[N] seq_order (>= 256 B); null for fixed batch
    float scale_bf16;               // bf16(scale) held in fp32
    float lower_bound_log2e;        // lower_bound * LOG2E
    uint32_t B, T, H, N;            // N = B (fixed batch) or len(cu_seqlens) - 1
    uint32_t max_chunks;            // host upper bound: (B*T + 15) / 16 + N
    uint32_t state_fp32;            // 1: initial_state / final_state are fp32
    uint32_t ws_cap;                // bytes available at ws
    uint32_t chunk;                 // 16 (kC) or 32 (kC32): selects the stage-1 / stage-2 kernel pair
};

// Workspace layout (bytes) of the 2-stage path (kda_build_chunks / stage 1 / stage 2):
//   [0]                  seq_chunk_off int32[N + 1]
//   [4*(N+1)]            total_chunks int32
//   [4*(N+2)]            seq_order   int32[N]   (N <= 64: longest sequence first, else identity)
//   [256]                chunk_seq   int32[max_chunks]
//   [256 + 4*maxc]       chunk_start int32[max_chunks]
//   [256 + 8*maxc]       chunk_len   int32[max_chunks]
//   [data_off, 256B aligned) per (chunk, head) records of kRecElems elements, indexed
//       (c * H + h) so the records a wave of stage-1 blocks writes are contiguous:
//       W_wy bf16[16,128] | q_dec bf16[16,128] | k_res^T bf16[128,16] | U_base bf16[16,128]
//       Mqk bf16[16,16] | g_exp fp32[128]
//   The four bf16[.][128] matrices are stored as 8 consecutive 16x16 tiles (256 uint16 = 512 B
//   each): tile[t][4*j + {0..3}] at tile_base + t*16 + 4*j; tile id = 4*j for [t][d] matrices
//   (W_wy, q_dec), = 4*j-th column block for U_base (dv), = d >> 4 for k_res^T.
// Offsets inside a record, in 4-byte units
constexpr uint32_t kOfsQdec = 1024, kOfsKres = 2048, kOfsUbase = 3072, kOfsMqk = 4096, kOfsGexp = 4224;
constexpr uint32_t kRecElems = 4352u;   // 4 bf16[16,128] + bf16[16,16] + fp32[128], in 4-byte units
constexpr uint32_t kRecBytes = kRecElems * 4u;

// chunk = 32 record (kda_stage1_c32_kernel / kda_stage2_c32_kernel), 2 x 16-row sub-blocks, indexed
// (c * H + h). Every bf16[16][128] matrix is 8 consecutive 16x16 tiles exactly like the chunk = 16
// record (tile id = column block >> 4). Offsets in 4-byte units:
//   W0 rows 0..15  | W1 rows 16..31 | Q0 | Q1 | KrT0 (k_res^T cols 0..15) | KrT1 | U0 | U1
//   M00 bf16[16,16] | M10 | M11 | g_exp fp32[128]        = 34,816 B = 2 x kRecBytes
constexpr uint32_t kC32 = 32;
constexpr uint32_t kOfsW1 = 1024, kOfsQ0 = 2048, kOfsQ1 = 3072, kOfsKr0 = 4096, kOfsKr1 = 5120,
                  kOfsU0 = 6144, kOfsU1 = 7168, kOfsM00 = 8192, kOfsM10 = 8320, kOfsM11 = 8448,
                  kOfsGexp32 = 8576;
constexpr uint32_t kRecElems32 = 8704u;  // 34,816 B
constexpr uint32_t kRecBytes32 = kRecElems32 * 4u;

__host__ __device__ inline uint32_t header_bytes(uint32_t N) {
    return (4u * (2u * N + 2u) + 255u) & ~255u;
}

__host__ __device__ inline uint64_t data_offset_bytes(uint32_t N, uint32_t max_chunks) {
    const uint64_t tbl = (uint64_t)header_bytes(N) + 12ull * max_chunks;
    return (tbl + 255ull) & ~255ull;
}

// `rec_bytes` = kRecBytes (chunk 16) or kRecBytes32 (chunk 32); `max_chunks` must be the host upper
// bound for that chunk size.
inline uint64_t workspace_bytes(uint32_t N, uint32_t max_chunks, uint32_t H, uint32_t rec_bytes = kRecBytes) {
    return data_offset_bytes(N, max_chunks) + (uint64_t)max_chunks * H * rec_bytes;
}

// Runs the 2-stage pipeline on `stream`. Zero CPU-GPU sync, zero per-call hipMalloc.
hipError_t flash_kda_run(const KdaArgs& p, hipStream_t stream);

} // namespace flash_kda
