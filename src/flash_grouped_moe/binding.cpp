// binding.cpp -- PyTorch pybind11 binding for the self-developed gfx936 Flash-Grouped-MoE forward.
//
//   grouped_moe_forward(hidden_states, expert_idx, topk_weights, gate_up, down, inter_dim)
//     -> out [T, H] bf16
//
// Zero vendor BLAS, zero CPU-GPU sync inside grouped_moe_forward(): counts / offsets / tile
// tables are built on the device and the workspace is a grow-only device buffer
// (allocated through the torch caching allocator, so no hipMalloc after warm-up).

#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <c10/hip/HIPGuard.h>
#include <mutex>
#include <cstring>

#include "moe_types.h"

namespace {

using moe::MoeArgs;

// Grow-only device workspaces (reused across calls).
//   g_out_f32 is kept separate from g_ws so permuted_x can never alias it; it is zeroed once on
//   (re)allocation and re-zeroed in place by moe_cast_and_zero_kernel at the end of every call.
std::mutex g_mu;
torch::Tensor g_ws;
torch::Tensor g_out_f32;
uint64_t g_cap = 0;        // bytes
uint64_t g_f32_cap = 0;    // float elements

constexpr uint64_t kAlign = 256;
constexpr uint64_t alignUp(uint64_t x) { return (x + kAlign - 1) / kAlign * kAlign; }

struct Layout {
    uint64_t off_px, off_act, off_tok, off_w, off_meta, bytes;
};
Layout layout(int64_t T, int64_t H, int64_t K, int64_t I) {
    const int64_t tk = T * K;
    Layout L{};
    L.off_px   = 0;
    L.off_act  = alignUp(L.off_px + (uint64_t)tk * H * 2);
    L.off_tok  = alignUp(L.off_act + (uint64_t)tk * I * 2);
    L.off_w    = alignUp(L.off_tok + (uint64_t)tk * 4);
    L.off_meta = alignUp(L.off_w + (uint64_t)tk * 4);
    L.bytes    = L.off_meta + moe::kMetaWords * 4;
    return L;
}

// weights are [E, ...] or 4-D [G, P, ...]: zero-copy view to [G*P, ...]
torch::Tensor as_experts(const torch::Tensor& w, int64_t rows) {
    TORCH_CHECK(w.is_cuda() && w.scalar_type() == torch::kBFloat16, "weights must be bf16 on the GPU");
    TORCH_CHECK(w.is_contiguous(), "weights must be contiguous (use preprocess_weights)");
    if (w.dim() == 4) return w.view({w.size(0) * w.size(1), w.size(2), w.size(3)});
    TORCH_CHECK(w.dim() == 3 && w.size(1) == rows, "weights must be [E, ", rows, ", .] or [G, P, ", rows, ", .]");
    return w;
}

bool aligned16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }

torch::Tensor grouped_moe_forward(torch::Tensor hidden_states, torch::Tensor expert_idx,
                                  torch::Tensor topk_weights, torch::Tensor gate_up, torch::Tensor down,
                                  int64_t inter_dim) {
    TORCH_CHECK(hidden_states.is_cuda() && hidden_states.scalar_type() == torch::kBFloat16 &&
                hidden_states.is_contiguous() && hidden_states.dim() == 2,
                "hidden_states must be a contiguous bf16 [T, H]");
    TORCH_CHECK(expert_idx.is_cuda() && expert_idx.scalar_type() == torch::kInt32 && expert_idx.is_contiguous() &&
                expert_idx.dim() == 2, "expert_idx must be a contiguous int32 [T, K]");
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.scalar_type() == torch::kFloat32 &&
                topk_weights.is_contiguous() && topk_weights.sizes() == expert_idx.sizes(),
                "topk_weights must be a contiguous fp32 [T, K]");
    c10::cuda::CUDAGuard guard(hidden_states.device());

    const torch::Tensor& X = hidden_states;
    const torch::Tensor& EI = expert_idx;
    const torch::Tensor& W = topk_weights;
    const int64_t T = X.size(0), H = X.size(1), K = EI.size(1), I = inter_dim;
    TORCH_CHECK(EI.size(0) == T, "expert_idx must have T rows");
    TORCH_CHECK(I % 8 == 0 && H % 8 == 0 && H % 4 == 0, "inter_dim and hidden_size must be multiples of 8");
    const torch::Tensor GU = as_experts(gate_up, 2 * I);
    const torch::Tensor DN = as_experts(down, H);
    const int64_t E = GU.size(0);
    TORCH_CHECK(E >= 1 && E <= (int64_t)moe::kMaxExperts, "num experts must be in 1..", moe::kMaxExperts);
    TORCH_CHECK(DN.size(0) == E && GU.size(2) == H && DN.size(2) == I, "weight shapes do not match");

    const Layout L = layout(T, H, K, I);
    const uint64_t th = (uint64_t)T * (uint64_t)H;
    uint8_t* ws;
    float* f32;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (L.bytes > g_cap) {
            g_ws = torch::empty({(int64_t)L.bytes},
                                torch::TensorOptions().dtype(torch::kUInt8).device(X.device()));
            g_cap = L.bytes;
        }
        if (th > g_f32_cap) {
            g_out_f32 = torch::zeros({(int64_t)th},
                                     torch::TensorOptions().dtype(torch::kFloat32).device(X.device()));
            g_f32_cap = th;
        }
        ws = g_ws.data_ptr<uint8_t>();
        f32 = g_out_f32.data_ptr<float>();
    }
    hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    torch::Tensor out = torch::empty({T, H}, X.options());
    MoeArgs p{};
    p.x = reinterpret_cast<const __hip_bfloat16*>(X.data_ptr());
    p.expert_idx = EI.data_ptr<int32_t>();
    p.topk_w = W.data_ptr<float>();
    p.gate_up = reinterpret_cast<const __hip_bfloat16*>(GU.data_ptr());
    p.down = reinterpret_cast<const __hip_bfloat16*>(DN.data_ptr());
    p.out = reinterpret_cast<uint16_t*>(out.data_ptr());
    p.out_f32 = f32;
    p.permuted_x = reinterpret_cast<__hip_bfloat16*>(ws + L.off_px);
    p.act = reinterpret_cast<__hip_bfloat16*>(ws + L.off_act);
    p.sorted_tok = reinterpret_cast<int32_t*>(ws + L.off_tok);
    p.sorted_w = reinterpret_cast<float*>(ws + L.off_w);
    p.meta = reinterpret_cast<uint32_t*>(ws + L.off_meta);
    p.T = (uint32_t)T; p.H = (uint32_t)H; p.K = (uint32_t)K; p.E = (uint32_t)E; p.I = (uint32_t)I;
    p.nt1 = (uint32_t)((I + 63) / 64);
    p.nt2 = (uint32_t)((H + 127) / 128);
    p.nt1_wide = (uint32_t)((I + 127) / 128);
    p.nt2_wide = (uint32_t)((H + 255) / 256);
    p.aligned = (aligned16(p.x) && aligned16(p.gate_up) && aligned16(p.down) && aligned16(p.permuted_x) &&
                 aligned16(p.act) && (H & 7u) == 0u && (I & 7u) == 0u) ? 1u : 0u;

    hipError_t err = moe::moe_run(p, stream);
    TORCH_CHECK(err == hipSuccess, "flash_grouped_moe kernel launch failed: ", hipGetErrorString(err));
    return out;
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("grouped_moe_forward", &grouped_moe_forward,
          "Flash-Grouped-MoE forward (self-developed gfx936 v_mmac kernels, no vendor BLAS).",
          py::arg("hidden_states"), py::arg("expert_idx"), py::arg("topk_weights"), py::arg("gate_up"),
          py::arg("down"), py::arg("inter_dim"));
}
