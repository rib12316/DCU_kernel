// binding.cpp -- PyTorch pybind11 bindings for the self-developed gfx936 Group-GEMM.
//
//   flash_group_gemm_forward(A, B, C, group_sizes, layout="NT")
//   flash_group_gemm_offs   (A, B, C, offs,         layout="NT")   # offs = int32 cumsum
//
// Both write bf16 C[sumM, N] in place and return it.  Zero vendor BLAS, zero CPU-GPU sync,
// zero workspace: the group sizes are consumed on the device.

#include <torch/extension.h>
#include <cstring>
#include <cstdlib>
#include <c10/hip/HIPStream.h>

#include "group_gemm_types.h"

namespace {

using group_gemm::GroupArgs;

GroupArgs make_args(const torch::Tensor& A, const torch::Tensor& B, torch::Tensor& C,
                    const torch::Tensor& groups, const std::string& layout, bool use_offs) {
    TORCH_CHECK(A.dtype() == torch::kBFloat16 && B.dtype() == torch::kBFloat16 &&
                C.dtype() == torch::kBFloat16, "A, B and C must be bf16");
    TORCH_CHECK(A.is_cuda() && B.is_cuda() && C.is_cuda() && groups.is_cuda(),
                "all tensors must be on the GPU");
    TORCH_CHECK(A.dim() == 2 && B.dim() == 3 && C.dim() == 2, "A: 2-D, B: 3-D [G, ., .], C: 2-D");
    TORCH_CHECK(C.is_contiguous(), "C must be contiguous [sumM, N]");
    TORCH_CHECK(groups.dtype() == torch::kInt32 && groups.is_contiguous(), "groups must be int32 contiguous");

    const int64_t G = B.size(0);
    TORCH_CHECK(G >= 0 && G <= (int64_t)group_gemm::kMaxGroups, "G must be in [0, 512], got ", G);
    TORCH_CHECK(groups.numel() == G, "group_sizes/offs must have G = B.size(0) entries");

    // NT with a [G, N, K] tensor whose N (not K) is innermost is the transposed view of a
    // contiguous [G, K, N] tensor (e.g. w.transpose(1, 2)): B_g^T is then already K-contiguous,
    // so it is taken zero-copy as NN.  Both B flavours of NT therefore work unchanged.
    const char* ly = layout.c_str();
    if ((layout == "NT" || layout == "NN") && B.dim() == 3 && B.stride(2) != 1 && B.stride(1) == 1)
        ly = (layout == "NT") ? "NN" : "NT";
    const bool l_NT = !strcmp(ly, "NT"), l_NN = !strcmp(ly, "NN"), l_TN = !strcmp(ly, "TN");
    TORCH_CHECK(l_NT || l_NN || l_TN, "layout must be one of NT, NN, TN, got '", layout, "'");

    // Shape / stride contract (matches baseline/GroupGemm/grouped_gemm_ref.py):
    //   NT: A[M, K] row-major, B[G, N, K] (K inner)     C[M, N]
    //   NN: A[M, K] row-major, B[G, K, N] (N inner)
    //   TN: A[K, M] with strides (1, K), B[G, K, N] (N inner)
    int64_t M, K, N;
    if (l_TN) {
        K = A.size(0); M = A.size(1);
        TORCH_CHECK(A.stride(0) == 1 && A.stride(1) == K, "TN needs A[K, M] with strides (1, K)");
    } else {
        M = A.size(0); K = A.size(1);
        TORCH_CHECK(A.is_contiguous(), "NT/NN need a contiguous A[M, K]");
    }
    // all three layouts read A as the row-major [M, K] at A.data_ptr()
    // TN: A[K, M] with strides (1, K) has A(k, m) at A[m * K + k] -- the same memory as the
    // row-major [sumM, K] of NT/NN -- so it is consumed exactly like them (same kernel).
    // logical dims & strides of one B_g after the NT <-> NN flip above (dims 1 and 2 swap with it)
    const bool flipped = (ly != layout.c_str());
    const int64_t b1  = flipped ? B.size(2)   : B.size(1);
    const int64_t b2  = flipped ? B.size(1)   : B.size(2);
    const int64_t bS1 = flipped ? B.stride(2) : B.stride(1);
    const int64_t bS2 = flipped ? B.stride(1) : B.stride(2);
    if (l_NT) {
        N = b1;
        TORCH_CHECK(b2 == K, "B[G, N, K]: K mismatch");
        TORCH_CHECK(bS2 == 1, "NT needs K as the innermost dim of B");
    } else {
        N = b2;
        TORCH_CHECK(b1 == K, "B[G, K, N]: K mismatch");
        TORCH_CHECK(bS2 == 1, "NN/TN need N as the innermost dim of B");
    }
    TORCH_CHECK(C.size(0) == M && C.size(1) == N, "C must be [sumM, N] = [", M, ", ", N, "]");
    GroupArgs p{};
    p.A = reinterpret_cast<const __hip_bfloat16*>(A.data_ptr());
    p.B = reinterpret_cast<const __hip_bfloat16*>(B.data_ptr());
    p.C = reinterpret_cast<uint16_t*>(C.data_ptr());
    p.M = (uint32_t)M; p.N = (uint32_t)N; p.K = (uint32_t)K; p.G = (uint32_t)G;
    // B: stride between consecutive rows of a group tile after any NT<->NN flip.
    p.bRs = (uint32_t)bS1;
    p.bGs = (uint64_t)B.stride(0);
    p.ntiles = (uint32_t)((N + 127) / 128);
    p.layout = l_NT ? group_gemm::LAYOUT_NT : group_gemm::LAYOUT_NN;   // TN == NN here
    const bool a_kcontig = l_TN ? (A.stride(1) % 8 == 0) : (K % 8 == 0);
    p.aligned = (a_kcontig && K % 8 == 0 && N % 8 == 0 && bS1 % 8 == 0 &&
                 (reinterpret_cast<uintptr_t>(p.A) & 15u) == 0u &&
                 (reinterpret_cast<uintptr_t>(p.B) & 15u) == 0u &&
                 (B.stride(0) % 8 == 0)) ? 1u : 0u;
    // dynamic atomic tile counter (persistent grid, zero tail) is the default; GG_DYN=0
    // switches back to the static strided tile assignment.
    p.dyn = (getenv("GG_DYN") && !atoi(getenv("GG_DYN"))) ? 0u : 1u;
    if (use_offs) {
        p.offs = groups.data_ptr<int32_t>();
        p.useOffs = 1u;
    } else {
        p.sizes = groups.data_ptr<int32_t>();
    }
    return p;
}

torch::Tensor run(const torch::Tensor& A, const torch::Tensor& B, torch::Tensor C,
                  const torch::Tensor& groups, const std::string& layout, bool use_offs) {
    GroupArgs p = make_args(A, B, C, groups, layout, use_offs);
    hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    const hipError_t err = group_gemm::group_gemm_run(p, stream);
    TORCH_CHECK(err == hipSuccess, "group_gemm kernel launch failed: ", hipGetErrorString(err));
    return C;
}

} // namespace

torch::Tensor flash_group_gemm_forward(torch::Tensor A, torch::Tensor B, torch::Tensor C,
                                       torch::Tensor group_sizes, std::string layout) {
    return run(A, B, C, group_sizes, layout, /*use_offs=*/false);
}

torch::Tensor flash_group_gemm_offs(torch::Tensor A, torch::Tensor B, torch::Tensor C,
                                    torch::Tensor offs, std::string layout) {
    return run(A, B, C, offs, layout, /*use_offs=*/true);
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("flash_group_gemm_forward", &flash_group_gemm_forward,
          "Group-GEMM (gfx936 v_mmac): C = A_g @ B_g, group sizes given as int32[G]",
          py::arg("A"), py::arg("B"), py::arg("C"), py::arg("group_sizes"), py::arg("layout") = "NT");
    m.def("flash_group_gemm_offs", &flash_group_gemm_offs,
          "Group-GEMM (gfx936 v_mmac): C = A_g @ B_g, group boundaries as int32 cumsum offs[G]",
          py::arg("A"), py::arg("B"), py::arg("C"), py::arg("offs"), py::arg("layout") = "NT");
}
