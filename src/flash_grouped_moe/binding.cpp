// binding.cpp -- PyTorch pybind11 binding for the self-developed gfx936 Flash-Grouped-MoE V3.
//
//   preshuffle_weights(gate_up, down) -> (gate_up_p, down_p)
//   grouped_moe_forward_packed(hidden_states, expert_idx, topk_weights, gate_up_p, down_p, E, I, H)
//     -> out [T, H] bf16
//   grouped_moe_forward(hidden_states, expert_idx, topk_weights, gate_up, down, inter_dim)
//     -> fallback (preshuffles on-the-fly if called without preprocess_weights)
//
// Zero vendor BLAS, zero CPU-GPU sync inside forward(), zero out_f32, zero permuted_x.

#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <c10/hip/HIPGuard.h>
#include <mutex>
#include <tuple>

#include "moe_types.h"

namespace {

using moe::MoeArgs;

// Grow-only device workspace (reused across calls via torch caching allocator).
// Stores: routed_out[T*K, H] bf16, act[T*K, I] bf16, sorted_tok[T*K], sorted_w[T*K],
//         tok_slot_pos[T*K], meta[kMetaWords].
std::mutex g_mu;
torch::Tensor g_ws;
uint64_t g_cap = 0;

constexpr uint64_t kAlign = 256;
constexpr uint64_t alignUp(uint64_t x) { return (x + kAlign - 1) / kAlign * kAlign; }

struct Layout {
    uint64_t off_routed, off_act, off_tok, off_w, off_slot, off_meta, bytes;
};

Layout layout(int64_t T, int64_t H, int64_t K, int64_t I) {
    const int64_t tk = T * K;
    Layout L{};
    L.off_routed = 0;
    L.off_act    = alignUp(L.off_routed + (uint64_t)tk * H * 2);
    L.off_tok    = alignUp(L.off_act    + (uint64_t)tk * I * 2);
    L.off_w      = alignUp(L.off_tok    + (uint64_t)tk * 4);
    L.off_slot   = alignUp(L.off_w      + (uint64_t)tk * 4);
    L.off_meta   = alignUp(L.off_slot   + (uint64_t)tk * 4);
    L.bytes      = L.off_meta + moe::kMetaWords * 4;
    return L;
}

torch::Tensor as_experts_3d(const torch::Tensor& w) {
    TORCH_CHECK(w.is_cuda() && w.scalar_type() == torch::kBFloat16, "weights must be bf16 on the GPU");
    torch::Tensor wc = w.is_contiguous() ? w : w.contiguous();
    if (wc.dim() == 4) return wc.view({wc.size(0) * wc.size(1), wc.size(2), wc.size(3)});
    TORCH_CHECK(wc.dim() == 3, "weights must be 3D [E, R, C] or 4D [G, P, R, C]");
    return wc;
}

std::tuple<torch::Tensor, torch::Tensor, int64_t, int64_t, int64_t>
preshuffle_weights(torch::Tensor gate_up, torch::Tensor down) {
    c10::cuda::CUDAGuard guard(gate_up.device());
    const torch::Tensor GU = as_experts_3d(gate_up);
    const torch::Tensor DN = as_experts_3d(down);
    const int64_t E = GU.size(0);
    const int64_t twoI = GU.size(1);
    const int64_t H = GU.size(2);
    TORCH_CHECK((twoI & 1) == 0, "gate_up rows must be 2*I");
    const int64_t I = twoI / 2;
    TORCH_CHECK(E >= 1 && E <= (int64_t)moe::kMaxExperts, "num experts must be in 1..", moe::kMaxExperts);
    TORCH_CHECK(DN.size(0) == E && DN.size(1) == H && DN.size(2) == I, "weight shapes do not match");

    const uint32_t H_pad = moe::alignUpU32((uint32_t)H, 256u);
    const uint32_t I_pad = moe::alignUpU32((uint32_t)I, 128u);
    const int64_t gu_u4 = (int64_t)E * (I_pad >> 4) * (H_pad >> 5) * 128;
    const int64_t dn_u4 = (int64_t)E * (H_pad >> 4) * (I_pad >> 5) * 64;

    auto opts = torch::TensorOptions().dtype(torch::kUInt8).device(GU.device());
    torch::Tensor gu_p = torch::empty({gu_u4 * 16}, opts);
    torch::Tensor dn_p = torch::empty({dn_u4 * 16}, opts);

    hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    hipError_t err = moe::moe_preshuffle_gate_up(
        reinterpret_cast<const __hip_bfloat16*>(GU.data_ptr()),
        reinterpret_cast<uint4*>(gu_p.data_ptr()),
        (uint32_t)E, (uint32_t)I, (uint32_t)H, I_pad, H_pad, stream);
    TORCH_CHECK(err == hipSuccess, "moe_preshuffle_gate_up failed: ", hipGetErrorString(err));
    err = moe::moe_preshuffle_down(
        reinterpret_cast<const __hip_bfloat16*>(DN.data_ptr()),
        reinterpret_cast<uint4*>(dn_p.data_ptr()),
        (uint32_t)E, (uint32_t)H, (uint32_t)I, H_pad, I_pad, stream);
    TORCH_CHECK(err == hipSuccess, "moe_preshuffle_down failed: ", hipGetErrorString(err));

    return {gu_p, dn_p, E, I, H};
}

torch::Tensor grouped_moe_forward_packed(torch::Tensor hidden_states, torch::Tensor expert_idx,
                                         torch::Tensor topk_weights,
                                         torch::Tensor gate_up_p, torch::Tensor down_p,
                                         int64_t E, int64_t inter_dim) {
    TORCH_CHECK(hidden_states.is_cuda() && hidden_states.scalar_type() == torch::kBFloat16 &&
                hidden_states.is_contiguous() && hidden_states.dim() == 2,
                "hidden_states must be a contiguous bf16 [T, H]");
    TORCH_CHECK(expert_idx.is_cuda() && expert_idx.scalar_type() == torch::kInt32 &&
                expert_idx.is_contiguous() && expert_idx.dim() == 2,
                "expert_idx must be a contiguous int32 [T, K]");
    TORCH_CHECK(topk_weights.is_cuda() && topk_weights.scalar_type() == torch::kFloat32 &&
                topk_weights.is_contiguous() && topk_weights.sizes() == expert_idx.sizes(),
                "topk_weights must be a contiguous fp32 [T, K]");
    TORCH_CHECK(gate_up_p.is_cuda() && gate_up_p.is_contiguous() &&
                down_p.is_cuda() && down_p.is_contiguous(),
                "preshuffled weights must be contiguous on the GPU");
    c10::cuda::CUDAGuard guard(hidden_states.device());

    const torch::Tensor& X = hidden_states;
    const torch::Tensor& EI = expert_idx;
    const torch::Tensor& W = topk_weights;
    const int64_t T = X.size(0), H = X.size(1), K = EI.size(1), I = inter_dim;
    TORCH_CHECK(EI.size(0) == T, "expert_idx must have T rows");
    TORCH_CHECK(I % 8 == 0 && H % 8 == 0, "inter_dim and hidden_size must be multiples of 8");
    TORCH_CHECK(E >= 1 && E <= (int64_t)moe::kMaxExperts, "num experts must be in 1..", moe::kMaxExperts);

    const uint32_t H_pad = moe::alignUpU32((uint32_t)H, 256u);
    const uint32_t I_pad = moe::alignUpU32((uint32_t)I, 128u);

    const Layout L = layout(T, H, K, I);
    uint8_t* ws;
    {
        std::lock_guard<std::mutex> lk(g_mu);
        if (L.bytes > g_cap) {
            g_ws = torch::empty({(int64_t)L.bytes},
                                torch::TensorOptions().dtype(torch::kUInt8).device(X.device()));
            g_cap = L.bytes;
        }
        ws = g_ws.data_ptr<uint8_t>();
    }
    hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();

    torch::Tensor out = torch::empty({T, H}, X.options());
    MoeArgs p{};
    p.x            = reinterpret_cast<const __hip_bfloat16*>(X.data_ptr());
    p.expert_idx   = EI.data_ptr<int32_t>();
    p.topk_w       = W.data_ptr<float>();
    p.gate_up_p    = reinterpret_cast<const uint4*>(gate_up_p.data_ptr());
    p.down_p       = reinterpret_cast<const uint4*>(down_p.data_ptr());
    p.out          = reinterpret_cast<uint16_t*>(out.data_ptr());
    p.routed_out   = reinterpret_cast<uint16_t*>(ws + L.off_routed);
    p.act          = reinterpret_cast<__hip_bfloat16*>(ws + L.off_act);
    p.sorted_tok   = reinterpret_cast<int32_t*>(ws + L.off_tok);
    p.sorted_w     = reinterpret_cast<float*>(ws + L.off_w);
    p.tok_slot_pos = reinterpret_cast<uint32_t*>(ws + L.off_slot);
    p.meta         = reinterpret_cast<uint32_t*>(ws + L.off_meta);
    p.T = (uint32_t)T; p.H = (uint32_t)H; p.K = (uint32_t)K; p.E = (uint32_t)E; p.I = (uint32_t)I;
    p.H_pad = H_pad;
    p.I_pad = I_pad;
    p.nt1   = I_pad >> 7;
    p.nt2   = H_pad >> 8;

    hipError_t err = moe::moe_run(p, stream);
    TORCH_CHECK(err == hipSuccess, "flash_grouped_moe kernel launch failed: ", hipGetErrorString(err));
    return out;
}

torch::Tensor grouped_moe_forward(torch::Tensor hidden_states, torch::Tensor expert_idx,
                                  torch::Tensor topk_weights, torch::Tensor gate_up, torch::Tensor down,
                                  int64_t inter_dim) {
    auto [gu_p, dn_p, E, I, H] = preshuffle_weights(gate_up, down);
    TORCH_CHECK(I == inter_dim && H == hidden_states.size(1), "weight shapes do not match inter_dim / H");
    return grouped_moe_forward_packed(hidden_states, expert_idx, topk_weights, gu_p, dn_p, E, inter_dim);
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("preshuffle_weights", &preshuffle_weights,
          "Off-timer 16x32 MFMA weight preshuffle (gate/up interleaved + down).",
          py::arg("gate_up"), py::arg("down"));
    m.def("grouped_moe_forward_packed", &grouped_moe_forward_packed,
          "Flash-Grouped-MoE V3 forward on preshuffled weights (zero vendor BLAS).",
          py::arg("hidden_states"), py::arg("expert_idx"), py::arg("topk_weights"),
          py::arg("gate_up_p"), py::arg("down_p"), py::arg("num_experts"), py::arg("inter_dim"));
    m.def("grouped_moe_forward", &grouped_moe_forward,
          "Flash-Grouped-MoE V3 forward (preshuffles on-the-fly if weights not preprocessed).",
          py::arg("hidden_states"), py::arg("expert_idx"), py::arg("topk_weights"),
          py::arg("gate_up"), py::arg("down"), py::arg("inter_dim"));
}
