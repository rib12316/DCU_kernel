// ops.h -- Unified C++/HIP launch API for all three operator-challenge operators (gfx936).
//
// All compute kernels are 100% self-developed HIP C++ targeting Hygon DCU BW1000 (gfx936)
// native v_mmac_f32_16x16x16_bf16 instructions; zero rocBLAS / hipBLASLt / MIOpen / vendor
// BLAS libraries are called anywhere below this interface.
//
// Conventions:
//   * BF16 inputs, FP32 matrix-core accumulation; `stream` is never synchronized internally.
//   * Zero CPU-GPU synchronization and zero per-call hipMalloc inside timed launches.
//   * Return value: hipSuccess (0) on success, non-zero hipError_t on launch failure.
#pragma once

#include "../src/group_gemm/group_gemm_types.h"
#include "../src/flash_grouped_moe/moe_types.h"
#include "../src/flash_kda/flash_kda_types.h"

namespace ops {

inline hipError_t launch_group_gemm(const group_gemm::GroupArgs& args, hipStream_t stream) {
    return group_gemm::group_gemm_run(args, stream);
}

inline hipError_t launch_flash_grouped_moe(const moe::MoeArgs& args, hipStream_t stream) {
    return moe::moe_run(args, stream);
}

inline hipError_t launch_flash_kda(const flash_kda::KdaArgs& args, hipStream_t stream) {
    return flash_kda::flash_kda_run(args, stream);
}

} // namespace ops
