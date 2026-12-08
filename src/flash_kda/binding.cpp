// binding.cpp -- PyTorch pybind11 binding for the self-developed gfx936 Flash-KDA forward.
//
//   fwd(q, k, v, g, beta, scale, out, A_log=None, dt_bias=None, lower_bound=-5.0,
//       initial_state=None, final_state=None, cu_seqlens=None, chunk=16)
//
// `out` (and `final_state`, when given) are written in place; `out` is returned.
// Zero vendor BLAS, zero CPU-GPU sync inside fwd(). The 2-stage kernels write their per-chunk
// records to a grow-only device workspace (17,408 B per (chunk, head) at chunk = 16,
// 34,816 B at chunk = 32).

#include <torch/extension.h>
#include <c10/hip/HIPStream.h>
#include <c10/hip/HIPGuard.h>
#include <mutex>

#include "flash_kda_types.h"
// bf16 round-to-nearest-even of `scale` (reference multiplies by torch.tensor(scale, bf16))
inline float scale_as_bf16(double x) {
    float f = (float)x;
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t r = u + 0x7fffu + ((u >> 16) & 1u);
    uint16_t b = (uint16_t)(r >> 16);
    float out;
    uint32_t w = (uint32_t)b << 16;
    std::memcpy(&out, &w, 4);
    return out;
}

namespace {

using flash_kda::KdaArgs;

// Grow-only device workspace (one buffer per process, reused across calls).
std::mutex g_mu;
// The buffer is a torch byte tensor, so it comes from the caching allocator: no hipMalloc after
// warm-up, and a grow simply drops the old tensor (stream-ordered free inside the allocator).
torch::Tensor g_ws;
uint64_t g_cap = 0;

uint8_t* workspace(uint64_t bytes, const torch::Device& dev) {
    std::lock_guard<std::mutex> lk(g_mu);
    if (bytes > g_cap) {
        g_ws = torch::empty({(int64_t)bytes}, torch::TensorOptions().dtype(torch::kUInt8).device(dev));
        g_cap = bytes;
    }
    return g_ws.data_ptr<uint8_t>();
}

const torch::Tensor& contig(const torch::Tensor& x, const char* name, torch::Tensor& tmp) {
    TORCH_CHECK(x.is_cuda(), name, " must be on the GPU");
    if (x.is_contiguous()) return x;
    tmp = x.contiguous();
    return tmp;
}

torch::Tensor fwd(torch::Tensor q, torch::Tensor k, torch::Tensor v, torch::Tensor g, torch::Tensor beta,
                  double scale, torch::Tensor out,
                  c10::optional<torch::Tensor> A_log, c10::optional<torch::Tensor> dt_bias,
                  double lower_bound, c10::optional<torch::Tensor> initial_state,
                  c10::optional<torch::Tensor> final_state, c10::optional<torch::Tensor> cu_seqlens,
                  int64_t chunk) {
    TORCH_CHECK(chunk == flash_kda::kC || chunk == flash_kda::kC32, "flash_kda: supported chunk = 16 | 32, got ", chunk);
    TORCH_CHECK(q.scalar_type() == torch::kBFloat16, "q must be bf16");
    c10::cuda::CUDAGuard guard(q.device());
    torch::Tensor tq, tk, tv, tg, tb, tcu, ta, tdb;
    const torch::Tensor& Q = contig(q, "q", tq);
    const torch::Tensor& K = contig(k, "k", tk);
    const torch::Tensor& V = contig(v, "v", tv);
    const torch::Tensor& G = contig(g, "g", tg);
    const torch::Tensor& BE = contig(beta, "beta", tb);
    TORCH_CHECK(Q.dim() == 4 && Q.size(3) == flash_kda::kD, "q must be [B, T, H, 128]");
    const int64_t B = Q.size(0), T = Q.size(1), H = Q.size(2), D = Q.size(3);
    for (const torch::Tensor* x : {&K, &V, &G})
        TORCH_CHECK(x->scalar_type() == torch::kBFloat16 && x->sizes() == Q.sizes(), "k, v, g must be bf16 [B, T, H, 128]");
    TORCH_CHECK(BE.scalar_type() == torch::kBFloat16 && BE.size(0) == B && BE.size(1) == T && BE.size(2) == H,
                "beta must be bf16 [B, T, H]");
    TORCH_CHECK(out.scalar_type() == torch::kBFloat16 && out.sizes() == Q.sizes() && out.is_contiguous(),
                "out must be a contiguous bf16 [B, T, H, 128]");

    KdaArgs p{};
    p.q = reinterpret_cast<const __hip_bfloat16*>(Q.data_ptr());
    p.k = reinterpret_cast<const __hip_bfloat16*>(K.data_ptr());
    p.v = reinterpret_cast<const __hip_bfloat16*>(V.data_ptr());
    p.g = reinterpret_cast<const __hip_bfloat16*>(G.data_ptr());
    p.beta = reinterpret_cast<const __hip_bfloat16*>(BE.data_ptr());
    p.out = reinterpret_cast<__hip_bfloat16*>(out.data_ptr());
    p.B = (uint32_t)B; p.T = (uint32_t)T; p.H = (uint32_t)H;
    p.scale_bf16 = scale_as_bf16(scale);
    p.lower_bound_log2e = (float)(lower_bound * 1.4426950408889634);

    if (A_log.has_value()) {
        TORCH_CHECK(dt_bias.has_value(), "dt_bias is required when A_log is given");
        const torch::Tensor& A = contig(*A_log, "A_log", ta);
        const torch::Tensor& DB = contig(*dt_bias, "dt_bias", tdb);
        TORCH_CHECK(A.scalar_type() == torch::kFloat32 && A.numel() == H, "A_log must be fp32 [H]");
        TORCH_CHECK(DB.scalar_type() == torch::kFloat32 && DB.numel() == H * D, "dt_bias must be fp32 [H, 128]");
        p.A_log = A.data_ptr<float>();
        p.dt_bias = DB.data_ptr<float>();
    }

    auto state_ok = [&](const torch::Tensor& s) {
        return s.scalar_type() == torch::kBFloat16 || s.scalar_type() == torch::kFloat32;
    };
    int64_t N = B;
    if (cu_seqlens.has_value()) {
        TORCH_CHECK(B == 1, "cu_seqlens requires B == 1");
        const torch::Tensor& CU = contig(*cu_seqlens, "cu_seqlens", tcu);
        TORCH_CHECK(CU.scalar_type() == torch::kInt64 && CU.is_cuda(), "cu_seqlens must be int64 on the GPU");
        N = CU.numel() - 1;
        TORCH_CHECK(N >= 1, "cu_seqlens must have at least one entry");
        p.cu_seqlens = CU.data_ptr<int64_t>();
    }
    const int64_t st_elems = N * H * D * D;
    if (initial_state.has_value()) {
        TORCH_CHECK(state_ok(*initial_state) && initial_state->is_contiguous() && initial_state->numel() == st_elems,
                    "initial_state must be a contiguous [N, H, 128, 128] bf16 / fp32 tensor");
        p.initial_state = initial_state->data_ptr();
        p.state_fp32 = initial_state->scalar_type() == torch::kFloat32 ? 1u : 0u;
    }
    if (final_state.has_value()) {
        TORCH_CHECK(final_state->is_cuda() && state_ok(*final_state) && final_state->is_contiguous() &&
                    final_state->numel() == st_elems,
                    "final_state must be a contiguous [N, H, 128, 128] bf16 / fp32 tensor");
        TORCH_CHECK(!initial_state.has_value() ||
                    (final_state->scalar_type() == torch::kBFloat16) == (initial_state->scalar_type() == torch::kBFloat16),
                    "initial_state and final_state must both be bf16 or both be fp32");
        p.final_state = final_state->data_ptr();
        p.state_fp32 = final_state->scalar_type() == torch::kFloat32 ? 1u : 0u;
    }
    p.N = (uint32_t)N;
    p.chunk = (uint32_t)chunk;
    const int64_t c = (int64_t)chunk;
    p.max_chunks = (uint32_t)((B * T + c - 1) / c + N);
    const int64_t ws_bytes = (int64_t)flash_kda::workspace_bytes(
        p.N, p.max_chunks, (uint32_t)H, chunk == flash_kda::kC32 ? flash_kda::kRecBytes32 : flash_kda::kRecBytes);
    p.ws = workspace(ws_bytes, q.device());
    p.ws_cap = (uint32_t)ws_bytes;

    hipStream_t stream = c10::cuda::getCurrentCUDAStream().stream();
    hipError_t err = flash_kda::flash_kda_run(p, stream);
    TORCH_CHECK(err == hipSuccess, "flash_kda kernel launch failed: ", hipGetErrorString(err));
    return out;
}

} // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("fwd", &fwd,
          "Flash-KDA forward (self-developed gfx936 v_mmac kernels, chunk = 16, D = 128, 2-stage). "
          "Writes `out` / `final_state` in place and returns `out`.",
          py::arg("q"), py::arg("k"), py::arg("v"), py::arg("g"), py::arg("beta"), py::arg("scale"),
          py::arg("out"), py::arg("A_log") = py::none(), py::arg("dt_bias") = py::none(),
          py::arg("lower_bound") = -5.0, py::arg("initial_state") = py::none(),
          py::arg("final_state") = py::none(), py::arg("cu_seqlens") = py::none(), py::arg("chunk") = 16);
}

// test_fwd.py / benchmark.py load a .so path with importlib name "flash_kda_custom"; export the
// init symbol under that name too so `--module-path build/flash_kda.so` works unchanged.
extern "C" PyObject* PyInit_flash_kda_custom() { return PyInit_flash_kda(); }
