// moe_types.h -- shared argument block for the gfx936 Flash-Grouped-MoE V3 kernels.
// Pure host/device C++ (no torch), so binding.cpp can be compiled host-only.
//
// V3 Architecture:
//   - 16x32 Direct-to-Register MFMA Preshuffle (ZERO B-LDS! Double-buffered A-LDS ONLY!)
//   - Gate/Up interleaved layout in gate_up_p -> 1024B coalesced wave loads + sequential HBM hits
//   - Single-Tier per Expert (1..16->T16, 17..64->T64, 65..128->W128, >128->W256) -> ZERO cross-tier weight re-read
//   - Fused X-Gather in GEMM1 -> deletes permuted_x & moe_gather_x_kernel
//   - Zero-Atomic coalesced routed_out in GEMM2 + vectorized moe_unpermute_reduce -> deletes out_f32
//   - kMaxExperts = 512 (full DeepSeek-V3 / future scale support)
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

namespace moe {

constexpr uint32_t kMaxExperts = 512;   // E (histogram bins, prefix tables are sized for this)
constexpr uint32_t kThreads    = 256;   // prologue/small-tier block size (4 waves)

// Persistent grids (80 CUs x WGs per CU = 16..20 waves/CU on ALL 4 tiers!)
constexpr uint32_t kGridT16    = 400;   //  4,096 B DB A-LDS,  256 thr, 89-96 VGPR -> 5 WGs/CU (20 waves/CU)
constexpr uint32_t kGridT64    = 160;   // 16,384 B DB A-LDS,  256 thr, 2-reg B    -> 2 WGs/CU (8 waves/CU)
constexpr uint32_t kGridW128   = 160;   // 32,768 B DB A-LDS,  256 thr, MIWT 8x4   -> 2 WGs/CU (8 waves/CU)
constexpr uint32_t kGridW256   = 80;    // 65,536 B DB A-LDS,  512 thr, MIWT 8x4   -> 1 WG/CU  (8 waves/CU)

// Device meta scratch (uint32_t words) — 4 single-tier M-tile tiers (T16, T64, W128, W256)
constexpr uint32_t META_COUNTS = 0;                       // counts[512]          (histogram)
constexpr uint32_t META_OFFS   = kMaxExperts;             // offs[513] exclusive, offs[512] = total
constexpr uint32_t META_WRITE  = 2 * kMaxExperts + 16;    // write_ptr[512]       (scatter cursors)
constexpr uint32_t META_TP1    = 3 * kMaxExperts + 16;    // GEMM1 tile prefix, tiers 0..3 at +0/+512/+1024/+1536
constexpr uint32_t META_TP2    = 7 * kMaxExperts + 16;    // GEMM2 tile prefix, tiers 0..3 at +0/+512/+1024/+1536
constexpr uint32_t META_AUX    = 11 * kMaxExperts + 16;   // total[8], counter[8]
constexpr uint32_t kMetaWords  = META_AUX + 16;

constexpr uint32_t alignUpU32(uint32_t x, uint32_t a) { return (x + a - 1u) & ~(a - 1u); }

struct MoeArgs {
    const __hip_bfloat16* x;          // [T, H]
    const int32_t* expert_idx;        // [T, K], values in 0..E-1
    const float* topk_w;              // [T, K]
    const uint4* gate_up_p;           // [E, I_pad/16, H_pad/32, 2, 64] uint4 (interleaved gate/up)
    const uint4* down_p;              // [E, H_pad/16, I_pad/32, 64] uint4
    uint16_t* out;                    // [T, H] bf16
    uint16_t* routed_out;             // [T*K, H] bf16 (zero-atomic coalesced GEMM2 output)
    __hip_bfloat16* act;              // [T*K, I] bf16 (fused GEMM1+SwiGLU output)
    int32_t* sorted_tok;              // [T*K]
    float* sorted_w;                  // [T*K]
    uint32_t* tok_slot_pos;           // [T*K] maps original slot (t*K+k) -> sorted pos
    uint32_t* meta;                   // kMetaWords
    uint32_t T, H, K, E, I;
    uint32_t H_pad, I_pad;            // H_pad = alignUp(H, 256), I_pad = alignUp(I, 128)
    uint32_t nt1;                     // I_pad / 128 (unified across ALL 4 tiers!)
    uint32_t nt2;                     // H_pad / 256 (unified across ALL 4 tiers!)
};

// Off-timer GPU weight preshuffle kernels (called in preprocess_weights).
hipError_t moe_preshuffle_gate_up(const __hip_bfloat16* gate_up, uint4* gate_up_p,
                                  uint32_t E, uint32_t I, uint32_t H,
                                  uint32_t I_pad, uint32_t H_pad, hipStream_t stream);

hipError_t moe_preshuffle_down(const __hip_bfloat16* down, uint4* down_p,
                               uint32_t E, uint32_t H, uint32_t I,
                               uint32_t H_pad, uint32_t I_pad, hipStream_t stream);

// Defined in moe_kernels.hip. Runs entirely on `stream`, no CPU-GPU sync.
hipError_t moe_run(const MoeArgs& p, hipStream_t stream);

} // namespace moe
