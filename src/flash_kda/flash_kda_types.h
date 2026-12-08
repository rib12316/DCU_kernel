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
    uint8_t* ws;                    // device workspace, see flash_kda_run
    float scale_bf16;               // bf16(scale) held in fp32
    float lower_bound_log2e;        // lower_bound * LOG2E
    uint32_t B, T, H, N;            // N = B (fixed batch) or len(cu_seqlens) - 1
    uint32_t max_chunks;            // host upper bound: (B*T + 15) / 16 + N
    uint32_t state_fp32;            // 1: initial_state / final_state are fp32
    uint32_t ws_cap;                // bytes available at ws
};

// Workspace layout (bytes), written by kda_build_chunks and read by both stages:
//   [0]                  seq_chunk_off int32[N + 1]
//   [4*(N+1)]            total_chunks int32
//   [4*(N+2)]            seq_order   int32[N]   (N <= 64: longest sequence first, else identity)
//   [256]                chunk_seq   int32[max_chunks]
//   [256 + 4*maxc]       chunk_start int32[max_chunks]
//   [256 + 8*maxc]       chunk_len   int32[max_chunks]
//   [data_off, 256B aligned) per (head, chunk) records of kRecElems elements, indexed
//       (h * max_chunks + c) so consecutive chunks of a head are contiguous:
//       W_wy bf16[16,128] | q_dec bf16[16,128] | k_res^T bf16[128,16] | U_base bf16[16,128]
//       Mqk bf16[16,16] | g_exp fp32[128]
// Offsets inside a record, in 4-byte units
constexpr uint32_t kOfsQdec = 1024, kOfsKres = 2048, kOfsUbase = 3072, kOfsMqk = 4096, kOfsGexp = 4224;
constexpr uint32_t kRecElems = 4352u;   // 4 bf16[16,128] + bf16[16,16] + fp32[128], in 4-byte units
constexpr uint32_t kRecBytes = kRecElems * 4u;

__host__ __device__ inline uint32_t header_bytes(uint32_t N) {
    return (4u * (2u * N + 2u) + 255u) & ~255u;
}

__host__ __device__ inline uint64_t data_offset_bytes(uint32_t N, uint32_t max_chunks) {
    const uint64_t tbl = (uint64_t)header_bytes(N) + 12ull * max_chunks;
    return (tbl + 255ull) & ~255ull;
}

inline uint64_t workspace_bytes(uint32_t N, uint32_t max_chunks, uint32_t H) {
    return data_offset_bytes(N, max_chunks) + (uint64_t)max_chunks * H * kRecBytes;
}

// Runs the 3 kernels on `stream`. Zero CPU-GPU sync, zero per-call hipMalloc.
hipError_t flash_kda_run(const KdaArgs& p, hipStream_t stream);

} // namespace flash_kda
