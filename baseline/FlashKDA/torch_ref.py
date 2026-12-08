#!/usr/bin/env python3
"""Flash-KDA forward, vectorised PyTorch golden reference (spec: agent guide §3.3).

Re-implements the official `torch_ref.py` math exactly, but batched over all
(n_chunks, heads) with one short Python loop for the serial chunk recurrence, so the
H=96 golden runs in seconds on DCU instead of minutes.

Math per chunk of C tokens (C = CHUNK, 16 or 32), all intermediates FP32:
  q_hat = bf16(q_f32 * rsqrt(sum(q^2) + 1e-6)), same for k            (in-kernel L2 norm)
  g_log2 = (lower_bound * LOG2E) * sigmoid_tanh(exp2(A_log * LOG2E) * (g + dt_bias))   (A_log given)
  G = cumsum(g_log2) within chunk, g_total = G[C-1]
  k_dec = k_hat * 2^G        q_dec = q_hat * 2^G * scale
  k_inv = k_hat * 2^-G       k_res = k_inv * 2^g_total
  beta_act = sigmoid_tanh(beta)
  L = tril(k_dec k_inv^T, -1) * beta_act        M_qk = tril(q_dec k_inv^T, 0)
  INV = (I + L)^-1 by doubling: (I-L)(I+L^2)(I+L^4)... 
  v_corr = (v - k_dec S^T) * beta_act;  U = INV v_corr
  out = q_dec S^T + M_qk U
  S^T <- k_res^T U + S^T * 2^g_total   (state rounded to bf16 each chunk)
State layout: [N, H, D, D] physically holds S in [D_v, D_k] order; math uses S^T.
sigmoid_tanh(x) = 0.5 * tanh(0.5 x) + 0.5, LOG2E = 1.4426950408889634.

State modes: bf16 (initial/final bf16), none (both None), fp32 (initial cast to bf16 for the
recurrence, final written back as fp32 -- exactly as the official reference).
"""
import math
import os

import torch

LOG2E = 1.4426950408889634
CHUNK = 16
BF16 = torch.bfloat16


def sigmoid_tanh(x):
    return 0.5 * torch.tanh(0.5 * x) + 0.5


def l2norm(x):
    xf = x.float()
    return (xf * torch.rsqrt((xf * xf).sum(-1, keepdim=True) + 1e-6)).to(BF16)


def fwd(q, k, v, g, beta, scale, out, A_log=None, dt_bias=None, lower_bound=-5.0,
        initial_state=None, final_state=None, cu_seqlens=None, chunk=CHUNK):
    """Same signature as flash_kda.fwd. Writes `out` and `final_state` in place."""
    B, T, H, D = q.shape
    C = chunk
    dev = q.device
    N = B
    if cu_seqlens is not None:
        assert B == 1, "cu_seqlens requires B == 1"
        cu = cu_seqlens.to(device=dev, dtype=torch.long)
        N = int(cu.numel() - 1)
        lens = cu[1:] - cu[:-1]
    else:
        lens = torch.full((N,), T, device=dev, dtype=torch.long)
    TT = B * T

    # token -> (sequence, position, global chunk, row in chunk)
    t = torch.arange(TT, device=dev)
    if cu_seqlens is not None:
        seq = torch.searchsorted(cu[1:], t, right=True)
        pos = t - cu[seq]
    else:
        seq, pos = t // T, t % T
    n_chunk_per_seq = (lens + C - 1) // C
    chunk_off = torch.cat([torch.zeros(1, device=dev, dtype=torch.long), n_chunk_per_seq.cumsum(0)])
    NC = int(chunk_off[-1])
    max_chunks = int(n_chunk_per_seq.max())
    if NC == 0:
        if final_state is not None:
            final_state.copy_(initial_state.to(final_state.dtype) if initial_state is not None else 0)
        return out
    chunk_id = chunk_off[seq] + pos // C
    row = pos % C

    def pack(x, dtype=torch.float32):
        buf = torch.zeros(NC * C, H, D, device=dev, dtype=dtype)
        buf[chunk_id * C + row] = x.reshape(TT, H, D).to(dtype)
        return buf.view(NC, C, H, D)

    def hd(x):  # [NC, C, H, D] -> [NC, H, C, D]
        return x.transpose(1, 2)

    nq, nk = l2norm(pack(q)).float(), l2norm(pack(k)).float()            # step 1 (padded rows stay 0)
    # step 2: compute gate and beta activation BEFORE packing so padded rows stay strictly 0
    g_raw = g.reshape(TT, H, D).float()
    if A_log is not None:
        a = torch.exp2(A_log.float().to(dev) * LOG2E).view(1, H, 1)      # [1, H, 1]
        g_raw = (lower_bound * LOG2E) * sigmoid_tanh(a * (g_raw + dt_bias.float().to(dev).unsqueeze(0)))
    gf = pack(g_raw)
    beta_raw = sigmoid_tanh(beta.reshape(TT, H).float())
    bbuf = torch.zeros(NC * C, H, device=dev, dtype=torch.float32)
    bbuf[chunk_id * C + row] = beta_raw
    beta_act = bbuf.view(NC, C, H)                                       # [NC, C, H]

    nq, nk, gf, beta_act = hd(nq), hd(nk), hd(gf), hd(beta_act)          # [NC, H, C, ...]
    G = gf.cumsum(dim=2)
    g_total = G[:, :, C - 1]                                             # [NC, H, D]
    k_dec = nk * torch.exp2(G).to(BF16).float()
    q_dec = nq * torch.exp2(G).to(BF16).float() * torch.tensor(scale, device=dev, dtype=BF16).float()
    # Safe for both C=16 and C=32: g_total - G <= 0 always
    k_res = nk * torch.exp2(g_total.unsqueeze(2) - G).to(BF16).float()
    vh = hd(pack(v))
    beta_h = beta_act.unsqueeze(-1)                                      # [NC, H, C, 1]

    # L / M_qk computed with per-block shifted G so exponents never overflow (even for C=32)
    L = torch.zeros(NC, H, C, C, device=dev)
    M_qk = torch.zeros(NC, H, C, C, device=dev)
    if C <= 16:
        k_inv_t = (nk * torch.exp2(-G).to(BF16).float()).transpose(-1, -2)
        L = torch.tril(k_dec @ k_inv_t, diagonal=-1)
        M_qk = torch.tril(q_dec @ k_inv_t, diagonal=0)
    else:
        for r0 in range(0, C, 16):
            r1 = min(r0 + 16, C)
            for c0 in range(0, r1, 16):
                c1 = min(c0 + 16, C)
                g_ref = G[:, :, r0:r0 + 1] if r0 == c0 else G[:, :, c1 - 1:c1]
                k_row = nk[:, :, r0:r1] * torch.exp2(G[:, :, r0:r1] - g_ref)
                q_row = nq[:, :, r0:r1] * torch.exp2(G[:, :, r0:r1] - g_ref) * scale
                k_col = nk[:, :, c0:c1] * torch.exp2(g_ref - G[:, :, c0:c1])
                kk = k_row @ k_col.transpose(-1, -2)
                qk = q_row @ k_col.transpose(-1, -2)
                if r0 == c0:
                    kk = torch.tril(kk, diagonal=-1)
                    qk = torch.tril(qk, diagonal=0)
                L[:, :, r0:r1, c0:c1] = kk
                M_qk[:, :, r0:r1, c0:c1] = qk
    L = L * beta_h                                                       # row-scaled: L[i, j] *= beta[i]
    eye = torch.eye(C, device=dev)
    inv = eye - L                                                        # (I + L)^-1, exact for nilpotent L
    power, Lp = 2, L @ L
    while power < C:
        inv = inv @ (eye + Lp)
        Lp = Lp @ Lp
        power *= 2

    if initial_state is not None:
        S = initial_state.to(BF16).float()                               # [N, H, D_v, D_k]
    else:
        S = torch.zeros(N, H, D, D, device=dev)

    # serial recurrence over chunk position; every (sequence, head) at that position advances together
    seq_chunk = torch.zeros(NC, device=dev, dtype=torch.long)
    seq_chunk[chunk_id] = seq                                            # sequence owning each chunk
    pos_chunk = torch.arange(NC, device=dev, dtype=torch.long) - chunk_off[seq_chunk]  # chunk position within sequence
    seq_start = cu[seq_chunk] if cu_seqlens is not None else seq_chunk * T
    out_buf = torch.zeros(NC * C, H, D, device=dev, dtype=BF16)
    g_exp = torch.exp2(g_total).unsqueeze(-1)                            # [NC, H, D_k, 1]
    for i in range(max_chunks):
        sel = torch.nonzero(pos_chunk == i, as_tuple=True)[0]
        St = S[seq_chunk[sel]].transpose(-1, -2)                         # [n, H, D_k, D_v]
        bh = beta_h[sel]
        v_corr = (vh[sel] - k_dec[sel] @ St) * bh
        U = inv[sel] @ v_corr
        o = q_dec[sel] @ St + M_qk[sel] @ U                              # [n, H, C, D]
        out_buf.view(NC, C, H, D)[sel] = o.transpose(1, 2).to(BF16)
        S[seq_chunk[sel]] = (k_res[sel].transpose(-1, -2) @ U + St * g_exp[sel]).transpose(-1, -2).to(BF16).float()
    out.copy_(out_buf[chunk_id * C + row].view(B, T, H, D))
    if final_state is not None:
        final_state.copy_(S.to(final_state.dtype))
    return out


def make_inputs(seqlens, H=96, D=128, device="cuda", seed=0, fixed_batch=False):
    """Random bf16 inputs. `seqlens` = list of sequence lengths.
    fixed_batch=True: equal lengths required, q is [B, T, H, D] with cu_seqlens=None (B>1 mode).
    fixed_batch=False: varlen packing, q is [1, sum(T), H, D] with cu_seqlens."""
    gen = torch.Generator(device=device).manual_seed(seed)
    lens = list(seqlens)
    fixed = fixed_batch
    if fixed:
        assert len(set(lens)) == 1, "fixed_batch needs equal lengths"
    scale = 1.0 / math.sqrt(D)

    def rnd(*shape):
        return torch.randn(*shape, generator=gen, device=device).to(BF16)
    if fixed:
        N, L = len(lens), lens[0]
        q, k, v, g = (rnd(N, L, H, D) for _ in range(4))
        beta = rnd(N, L, H)
        cu = None
    else:
        TT = sum(lens)
        q, k, v, g = (rnd(1, TT, H, D) for _ in range(4))
        beta = rnd(1, TT, H)
        cu = torch.tensor([0] + list(torch.tensor(lens).cumsum(0)), device=device, dtype=torch.long)
    return {"q": q, "k": k, "v": v, "g": g, "beta": beta, "scale": scale,
            "cu_seqlens": cu, "A_log": torch.randn(H, generator=gen, device=device),
            "dt_bias": torch.randn(H, D, generator=gen, device=device)}


def initial_state_for(kwargs, mode, device, init="arange", scale=1.0):
    N = (kwargs["cu_seqlens"].numel() - 1) if kwargs["cu_seqlens"] is not None else kwargs["q"].shape[0]
    H, D = kwargs["q"].shape[2], kwargs["q"].shape[3]
    if mode == "none":
        return None, None
    dtype = BF16 if mode == "bf16" else torch.float32
    if init == "arange":  # official test_fwd style: arange(N*H*D*D)
        s = (torch.arange(N * H * D * D, device=device, dtype=torch.float32) * scale)
    else:
        s = torch.randn(N * H * D * D, generator=torch.Generator(device=device).manual_seed(7), device=device)
    return s.view(N, H, D, D).to(dtype).contiguous(), torch.empty(N, H, D, D, device=device, dtype=dtype)


def call(fn, kwargs, mode, chunk=CHUNK, init="arange", scale=1.0):
    """Allocate out / state buffers for `mode` and call fn(**args). Returns (out, final_state)."""
    q = kwargs["q"]
    out = torch.empty_like(q)
    s0, s1 = initial_state_for(kwargs, mode, q.device, init, scale)
    fn(q=q, k=kwargs["k"], v=kwargs["v"], g=kwargs["g"], beta=kwargs["beta"], scale=kwargs["scale"], out=out,
       A_log=kwargs["A_log"], dt_bias=kwargs["dt_bias"], initial_state=s0, final_state=s1,
       cu_seqlens=kwargs["cu_seqlens"], chunk=chunk)
    torch.cuda.synchronize(q.device) if q.is_cuda else None
    return out, s1


def cos_diff(x, y):
    x, y = x.float(), y.float()
    return float(1.0 - 2.0 * (x * y).sum() / ((x * x).sum() + (y * y).sum() + 1e-12))
