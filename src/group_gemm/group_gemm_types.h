// group_gemm_types.h -- shared argument block for the gfx936 Group-GEMM kernels.
// Pure host/device C++ (no torch), so binding.cpp can be compiled host-only.
#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <stdint.h>

namespace group_gemm {

enum Layout : uint32_t { LAYOUT_NT = 0, LAYOUT_NN = 1, LAYOUT_TN = 2 };
constexpr uint32_t kMaxGroups = 512;   // LDS prefix tables are sized for this

struct GroupArgs {
    const __hip_bfloat16* A;
    const __hip_bfloat16* B;
    uint16_t* C;
    const int32_t* sizes;   // int32[G] group sizes (may be null when offs is given)
    const int32_t* offs;    // int32[G] inclusive cumsum, or null
    uint32_t M;             // sumM
    uint32_t N;
    uint32_t K;
    uint32_t G;
    uint32_t bRs;           // B: stride between rows of a group
    uint64_t bGs;           // B: stride between groups (elements)
    uint32_t useOffs;
    uint32_t layout;        // Layout (LAYOUT_NT / LAYOUT_NN / LAYOUT_TN)
    uint32_t ntiles;        // ceil(N / 128)
    uint32_t ntiles256;     // ceil(N / 256), filled in by group_gemm_run (Kernel_128x256x32)
    uint32_t aligned;       // 1: every 8-bf16 vector is a full 16 B load (K%8==0, N%8==0, 16 B aligned)
    uint32_t dyn;           // 1: dynamic atomic tile counter, 0: static strided tiles
    uint32_t* meta;         // fixed device scratch: prefix tables + tile counters (kernels.hip)
};

// Defined in group_gemm_kernels.hip. Runs on `stream`, no CPU-GPU sync, no workspace.
hipError_t group_gemm_run(const GroupArgs& p, hipStream_t stream);

} // namespace group_gemm
