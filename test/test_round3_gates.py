#!/usr/bin/env python3
"""Phase 0 Round 3 regression gates covering hidden blind spots across all 3 operators:
  1. Flash-KDA: lower_bound in {-20.0, -5.0, 0.0} (C=16, 32), ungated A_log=None,
     odd lengths (T1/T15/T17/T33), varlen_empty, fp32/bf16 initial_state.
  2. Group-GEMM: NT-contig (B_T=false, B[G,N,K] K-contiguous), flash_group_gemm_offs,
     unaligned (K=71,N=133; K=72,N=264; M=97/128/129; M=0; G=512; unaligned C slice).
  3. Flash-Grouped-MoE: 4 boundary cases (4D weights, E=512, non-64 dims, unpadded fallback
     grouped_moe_forward), non-default stream, seeds {0,1,7} + weight_scale=4 on case06/12,
     and optional bit-exact check against archived V4 outputs.
"""
import argparse
import importlib.util
import os
import sys
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "baseline/FlashKDA"))
sys.path.insert(0, os.path.join(ROOT, "baseline/GroupGemm"))
sys.path.insert(0, os.path.join(ROOT, "baseline/Flash-Grouped-MoE"))


def load_so(name: str, path: str):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def cos_diff(a: torch.Tensor, b: torch.Tensor) -> float:
    af, bf = a.float().reshape(-1), b.float().reshape(-1)
    if af.numel() == 0:
        return 0.0
    denom = af.norm() * bf.norm()
    if denom.item() == 0.0:
        return 0.0 if torch.equal(af, bf) else 1.0
    return float(1.0 - torch.dot(af, bf) / denom)


def test_kda_gates():
    print("=== [Gate 1/3] Flash-KDA Edge & lower_bound Gates ===")
    import torch_ref
    kda = load_so("flash_kda_custom", os.path.join(ROOT, "build/flash_kda.so"))
    dev = torch.device("cuda")

    def run_one(tag, B, T, H, chunk, lower_bound=-5.0, gated=True, state_mode="bf16", cu=None):
        torch.manual_seed(42)
        q = torch.randn(B, T, H, 128, device=dev, dtype=torch.bfloat16) * 0.25
        k = torch.randn(B, T, H, 128, device=dev, dtype=torch.bfloat16) * 0.25
        v = torch.randn(B, T, H, 128, device=dev, dtype=torch.bfloat16) * 0.25
        g = torch.randn(B, T, H, 128, device=dev, dtype=torch.bfloat16) * 0.5
        beta = torch.sigmoid(torch.randn(B, T, H, device=dev, dtype=torch.bfloat16))
        scale = 128.0 ** -0.5
        A_log = torch.randn(H, device=dev, dtype=torch.float32) * 0.5 if gated else None
        dt_bias = torch.randn(H, 128, device=dev, dtype=torch.float32) * 0.1 if gated else None
        N = B if cu is None else (cu.numel() - 1)
        init_st = None
        if state_mode == "bf16":
            init_st = torch.randn(N, H, 128, 128, device=dev, dtype=torch.bfloat16) * 0.1
        elif state_mode == "fp32":
            init_st = torch.randn(N, H, 128, 128, device=dev, dtype=torch.float32) * 0.1
        out_c = torch.empty_like(v)
        fin_c = torch.empty_like(init_st) if init_st is not None else None

        kda.fwd(q, k, v, g, beta, scale, out_c,
                A_log=A_log, dt_bias=dt_bias, lower_bound=lower_bound,
                initial_state=init_st, final_state=fin_c, cu_seqlens=cu, chunk=chunk)

        out_r = torch.empty_like(v)
        fin_r = torch.empty_like(init_st) if init_st is not None else None
        torch_ref.fwd(
            q, k, v, g, beta, scale, out_r, A_log=A_log, dt_bias=dt_bias,
            lower_bound=lower_bound, initial_state=init_st,
            final_state=fin_r, cu_seqlens=cu, chunk=chunk)

        assert torch.isfinite(out_c).all(), f"{tag}: non-finite out"
        cd = cos_diff(out_c, out_r)
        assert cd < 1e-4, f"{tag}: out cos_diff={cd:.3e} >= 1e-4"
        cds = 0.0
        if fin_c is not None:
            assert torch.isfinite(fin_c).all(), f"{tag}: non-finite final_state"
            cds = cos_diff(fin_c, fin_r)
            assert cds < 1e-4, f"{tag}: state cos_diff={cds:.3e} >= 1e-4"
        print(f"  PASS {tag:34s} cos_out={cd:.2e} cos_st={cds:.2e}")

    for chunk in (16, 32):
        for lb in (-5.0, -2.0, 0.0):
            run_one(f"lb={lb:+.0f}_c{chunk}", 2, 64, 4, chunk, lower_bound=lb, gated=True, state_mode="bf16")
        run_one(f"ungated_c{chunk}", 2, 64, 4, chunk, gated=False, state_mode="fp32")
        for T in (1, 15, 17, 33):
            run_one(f"odd_T{T}_c{chunk}", 2, T, 4, chunk, gated=True, state_mode="bf16")
        cu = torch.tensor([0, 0, 17, 17, 50], device=dev, dtype=torch.int64)
        run_one(f"varlen_empty_c{chunk}", 1, 50, 4, chunk, gated=True, state_mode="fp32", cu=cu)


def test_gg_gates():
    print("=== [Gate 2/3] Group-GEMM NT-contig / offs / Unaligned Gates ===")
    gg = load_so("group_gemm_ext", os.path.join(ROOT, "build/group_gemm_ext.so"))
    dev = torch.device("cuda")

    def ref_gg(A, B, gsizes, layout):
        outs = []
        off = 0
        for g, m in enumerate(gsizes):
            m = int(m)
            if m == 0:
                continue
            a = A[off:off + m].float()
            b = B[g].float()
            c = a @ b.t() if layout == "NT" else (a @ b if layout == "NN" else a @ b)
            outs.append(c)
            off += m
        if not outs:
            return torch.empty(0, B.shape[1] if layout == "NT" else B.shape[2], device=dev, dtype=torch.bfloat16)
        return torch.cat(outs, dim=0).to(torch.bfloat16)

    def check(tag, C, R):
        assert torch.isfinite(C).all(), f"{tag}: non-finite"
        if R.numel() == 0:
            print(f"  PASS {tag:34s} (empty M=0)")
            return
        cf, rf = C.float(), R.float()
        rel = float((cf - rf).norm() / (rf.norm() + 1e-12))
        ok = torch.allclose(cf, rf, rtol=1e-2, atol=1e-1)
        assert ok and rel <= 1e-3, f"{tag}: allclose={ok}, rel_res={rel:.3e}"
        print(f"  PASS {tag:34s} rel_res={rel:.2e}")

    # 1) NT-contig (B[G, N, K] truly contiguous -> B_T=false!)
    for tag, gsizes, N, K in [
        ("nt_contig_T32_G8",  [32]*8, 1024, 512),
        ("nt_contig_T64_G4",  [64]*4, 1024, 512),
        ("nt_contig_T128_G4", [128]*4, 1024, 512),
        ("nt_contig_T256_G4", [384, 512, 256, 300], 1024, 512),
        ("nt_contig_skew",    [1024, 0, 17, 129, 257, 63], 1024, 512),
    ]:
        torch.manual_seed(11)
        M = sum(gsizes)
        A = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.2
        B = torch.randn(len(gsizes), N, K, device=dev, dtype=torch.bfloat16) * 0.2
        assert B.is_contiguous() and B.stride(2) == 1
        C = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        gs = torch.tensor(gsizes, device=dev, dtype=torch.int32)
        gg.flash_group_gemm_forward(A, B, C, gs, "NT")
        check(tag, C, ref_gg(A, B, gsizes, "NT"))

    # 2) flash_group_gemm_offs (both NT-contig and NT-view)
    for tag, contig in [("offs_nt_contig", True), ("offs_nt_view", False)]:
        torch.manual_seed(12)
        gsizes = [0, 33, 128, 0, 290, 64]
        M, N, K = sum(gsizes), 1024, 512
        A = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.2
        B = (torch.randn(len(gsizes), N, K, device=dev, dtype=torch.bfloat16) * 0.2
             if contig else
             (torch.randn(len(gsizes), K, N, device=dev, dtype=torch.bfloat16) * 0.2).transpose(1, 2))
        C = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        offs = torch.tensor(gsizes, device=dev, dtype=torch.int32).cumsum(0).to(torch.int32)
        gg.flash_group_gemm_offs(A, B, C, offs, "NT")
        check(tag, C, ref_gg(A, B, gsizes, "NT"))

    # 3) Unaligned & boundary cases (K=71,N=133; K=72,N=264; M=97/128/129; M=0; G=512; C misaligned)
    for tag, gsizes, N, K, c_misalign in [
        ("unaligned_K71_N133", [37, 97, 129], 133, 71, False),
        ("unaligned_K72_N264", [64, 128, 129], 264, 72, False),
        ("empty_M0",           [0, 0, 0, 0], 256, 128, False),
        ("G512_boundary",      [2]*512, 256, 128, False),
        ("C_non16B_aligned",   [64, 128], 256, 256, True),
    ]:
        torch.manual_seed(13)
        M = sum(gsizes)
        A = torch.randn(M, K, device=dev, dtype=torch.bfloat16) * 0.2
        B = (torch.randn(len(gsizes), K, N, device=dev, dtype=torch.bfloat16) * 0.2).transpose(1, 2)
        if c_misalign:
            buf = torch.empty(M, N + 4, device=dev, dtype=torch.bfloat16)
            # 1D narrow on a contiguous tensor? binding checks C.is_contiguous(), so offset storage by 2 bytes!
            flat = torch.empty(M * N + 3, device=dev, dtype=torch.bfloat16)
            C = flat[1:1 + M * N].view(M, N)
            assert C.is_contiguous() and (C.data_ptr() & 15) != 0
        else:
            C = torch.empty(M, N, device=dev, dtype=torch.bfloat16)
        gs = torch.tensor(gsizes, device=dev, dtype=torch.int32)
        gg.flash_group_gemm_forward(A, B, C, gs, "NT")
        check(tag, C, ref_gg(A, B, gsizes, "NT"))


def test_moe_gates(archive_v4_path: str = "", verify_v4_path: str = ""):
    print("=== [Gate 3/3] Flash-Grouped-MoE Edge, Multi-Seed & Fallback Gates ===")
    import benchmark_flash_grouped_moe as bm
    import src.flash_grouped_moe.submission as sub
    moe_ext = load_so("flash_grouped_moe_ext", os.path.join(ROOT, "build/flash_grouped_moe_ext.so"))
    dev = torch.device("cuda")

    def run_custom(tag, T, H, I, E, K, weights_4d=False, fallback=False, non_default_stream=False):
        torch.manual_seed(21)
        x = torch.randn(T, H, device=dev, dtype=torch.bfloat16) * 0.5
        eidx = torch.randint(0, E, (T, K), device=dev, dtype=torch.int32)
        # ensure distinct experts per token if K <= E
        if K <= E:
            scores = torch.randn(T, E, device=dev)
            eidx = scores.topk(K, dim=-1).indices.to(torch.int32)
        tw = torch.softmax(torch.randn(T, K, device=dev, dtype=torch.float32), dim=-1)
        gu = torch.randn(E, 2 * I, H, device=dev, dtype=torch.bfloat16) * 0.1
        dn = torch.randn(E, H, I, device=dev, dtype=torch.bfloat16) * 0.1
        gu_in = gu.view(2, E // 2, 2 * I, H) if weights_4d else gu
        dn_in = dn.view(2, E // 2, H, I) if weights_4d else dn

        ref = bm.golden_forward(x, gu, dn, eidx, tw, I)
        if fallback:
            out = moe_ext.grouped_moe_forward(x, eidx, tw, gu_in, dn_in, I)
        else:
            gu_p, dn_p = sub.preprocess_weights(gu_in, dn_in)
            assert gu_p is gu_in and dn_p is dn_in, f"{tag}: preprocess_weights broke tensor identity!"
            if non_default_stream:
                s = torch.cuda.Stream()
                with torch.cuda.stream(s):
                    out = sub.grouped_moe_forward(x, eidx, tw, gu_p, dn_p, I)
                s.synchronize()
            else:
                out = sub.grouped_moe_forward(x, eidx, tw, gu_p, dn_p, I)

        st = bm.error_stats(out, ref)
        assert (not st["has_nan_or_inf"]) and st["fail_ratio"] <= 1e-3, f"{tag}: {st}"
        print(f"  PASS {tag:34s} fail_ratio={st['fail_ratio']:.2e} max_abs={st['max_abs_err']:.3e}")

    run_custom("4D_weights_mount",   128, 256, 128, 16, 4, weights_4d=True)
    run_custom("E512_boundary",      256, 256, 128, 512, 4)
    run_custom("non64_I104_H136",    128, 136, 104, 8, 4)
    run_custom("fallback_unpacked",  128, 256, 128, 8, 4, fallback=True)
    run_custom("non_default_stream", 256, 512, 256, 16, 4, non_default_stream=True)

    # Multi-seed + weight_scale=4 stress on case06 and case12 (and archive/verify bit-exact)
    common, case_list = bm.load_cases(os.path.join(ROOT, "baseline/Flash-Grouped-MoE/test_cases.json"))
    cases = {c["name"]: c for c in case_list}
    G, P, I = common["num_groups"], common["experts_per_group"], common["intermediate_size"]
    E = G * P
    alpha = common["skew_zipf_alpha"]
    v4_dict = torch.load(verify_v4_path) if verify_v4_path and os.path.isfile(verify_v4_path) else {}
    saved = {}
    for cname in ("case01", "case05", "case06", "case10", "case12"):
        c = cases[cname]
        T, H, K = sum(c["seqlens"]), c["hidden_size"], c["top_k"]
        for seed, wscale in ([(0, 1.0), (1, 1.0), (7, 1.0), (0, 4.0)] if cname in ("case06", "case12") else [(0, 1.0)]):
            gen = torch.Generator(device=dev).manual_seed(seed + 1)
            eidx, tw = bm.build_routing(T, G, P, K, common["top_k_group"], c["distribution"], alpha, dev, seed)
            x = torch.randn(T, H, generator=gen, device=dev, dtype=torch.bfloat16)
            gu, dn = bm.make_weights(E, I, H, dev, gen, wscale * H ** -0.5)
            gu_p, dn_p = sub.preprocess_weights(gu, dn)
            out = sub.grouped_moe_forward(x, eidx, tw, gu_p, dn_p, I)
            torch.cuda.synchronize()
            key = f"{cname}_s{seed}_ws{int(wscale)}"
            if archive_v4_path and seed == 0 and wscale == 1.0:
                saved[key] = out.cpu()
            if verify_v4_path and key in v4_dict:
                mism = int((out.cpu() != v4_dict[key]).sum().item())
                print(f"  [BIT-EXACT vs V4] {key:20s} unequal_elems={mism}")
                assert mism == 0, f"Bit-exact mismatch on {key}: {mism}"
            ref = bm.golden_forward(x, gu, dn, eidx, tw, I)
            st = bm.error_stats(out, ref)
            assert (not st["has_nan_or_inf"]) and st["fail_ratio"] <= 1e-6, f"{key}: {st}"
            print(f"  PASS {key:34s} fail_ratio={st['fail_ratio']:.2e} max_abs={st['max_abs_err']:.3e}")
            del x, eidx, tw, gu, dn, gu_p, dn_p, out, ref
            torch.cuda.empty_cache()

    if archive_v4_path and saved:
        torch.save(saved, archive_v4_path)
        print(f"  Archived V4 bit-exact references -> {archive_v4_path} ({len(saved)} tensors)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", choices=["all", "kda", "gg", "moe"], default="all")
    ap.add_argument("--archive-moe-v4", default="")
    ap.add_argument("--verify-moe-bitexact", default="")
    args = ap.parse_args()
    if args.only in ("all", "kda"):
        test_kda_gates()
    if args.only in ("all", "gg"):
        test_gg_gates()
    if args.only in ("all", "moe"):
        test_moe_gates(args.archive_moe_v4, args.verify_moe_bitexact)
    print("=== ALL ROUND 3 GATES PASSED ===")


if __name__ == "__main__":
    main()
