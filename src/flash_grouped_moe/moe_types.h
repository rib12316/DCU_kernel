// moe_types.h -- shared argument block for the gfx936 Flash-Grouped-MoE V2 kernels.
// Pure host/device C++ (no torch), so binding.cpp can be compiled host-only.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

namespace moe {

constexpr uint32_t kMaxExperts = 256;   // E (histogram bins, prefix tables are sized for this)
constexpr uint32_t kThreads    = 256;   // prologue/small-tier block size (4 waves)
// Persistent grids (80 CUs x WGs per CU)
constexpr uint32_t kGridT16    = 240;   // 20,736 B LDS -> 3 WGs/CU
constexpr uint32_t kGridT64    = 160;   // 27,648 B LDS -> 2 WGs/CU
constexpr uint32_t kGridW128   = 80;    // 49,152 B LDS, 512 thr -> 1 WG/CU (2 waves/SIMD)
constexpr uint32_t kGridW256   = 80;    // 65,536 B LDS, 512 thr -> 1 WG/CU (2 waves/SIMD)

// Device meta scratch (uint32_t words) — 4 M-tile tiers (T16, T64, W128, W256)
constexpr uint32_t META_COUNTS = 0;                       // counts[256]          (histogram)
constexpr uint32_t META_OFFS   = kMaxExperts;             // offs[257] exclusive, offs[256] = total
constexpr uint32_t META_WRITE  = 2 * kMaxExperts + 16;    // write_ptr[256]       (scatter cursors)
constexpr uint32_t META_TP1    = 3 * kMaxExperts + 16;    // GEMM1 tile prefix, tiers 0..3 at +0/+256/+512/+768
constexpr uint32_t META_TP2    = 7 * kMaxExperts + 16;    // GEMM2 tile prefix, tiers 0..3 at +0/+256/+512/+768
constexpr uint32_t META_AUX    = 11 * kMaxExperts + 16;   // total[8], counter[8]
constexpr uint32_t kMetaWords  = META_AUX + 16;

struct MoeArgs {
    const __hip_bfloat16* x;          // [T, H]
    const int32_t* expert_idx;        // [T, K], values in 0..E-1
    const float* topk_w;              // [T, K]
    const __hip_bfloat16* gate_up;    // [E, 2I, H]  (gate rows 0..I-1, up rows I..2I-1)
    const __hip_bfloat16* down;       // [E, H, I]
    uint16_t* out;                    // [T, H] bf16
    float* out_f32;                   // [T, H] fp32 accumulate / scatter buffer (pre-zeroed)
    __hip_bfloat16* permuted_x;       // [T*K, H]
    __hip_bfloat16* act;              // [T*K, I]
    int32_t* sorted_tok;              // [T*K]
    float* sorted_w;                  // [T*K]
    uint32_t* meta;                   // kMetaWords
    uint32_t T, H, K, E, I;
    uint32_t nt1;                     // ceil(I / 64)   GEMM1 small-tier N-tiles
    uint32_t nt2;                     // ceil(H / 128)  GEMM2 small-tier N-tiles
    uint32_t nt1_wide;                // ceil(I / 128)  GEMM1 wide-tier N-tiles (128 act = 256 B rows)
    uint32_t nt2_wide;                // ceil(H / 256)  GEMM2 wide-tier N-tiles (256 down rows)
    uint32_t aligned;                 // 1: every 8-bf16 vector is a full 16 B load
};

// Defined in moe_kernels.hip. Runs entirely on `stream`, no CPU-GPU sync.
hipError_t moe_run(const MoeArgs& p, hipStream_t stream);

} // namespace moe
