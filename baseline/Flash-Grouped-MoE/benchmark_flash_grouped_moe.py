#!/usr/bin/env python3
"""Flash-Grouped-MoE spec-exact benchmark / verification harness.

Cases come from test_cases.json (G=8, P=32, E=256, I=1280, bf16, swiglu, top_k_group=1,
skew_zipf_alpha=1.2). Golden numeric chain (official order):
  1) GEMM1  bf16 x bf16 -> FP32 acc -> bf16            [T*K, 2I]  (gate = cols[:I], up = cols[I:])
  2) SwiGLU fp32: up * silu(gate) -> bf16             [T*K, I]
  3) GEMM2  bf16 x bf16 -> FP32 acc, kept FP32        [T*K, H]
  4) route weight: FP32 * topk_weights(fp32) -> bf16
  5) sum over K in FP32 -> bf16                       [T, H]
Pass check (official): bad = |a - e| > 1e-3 * |e| (e == 0 -> any non-zero a is bad);
PASS iff fail_count / total_count < 0.01 strictly and no NaN/Inf.

Implementations:
  baseline     the golden PyTorch implementation itself (reference latency)
  submission   `submission.py` exposing preprocess_weights(gate_up_proj, down_proj) and
               grouped_moe_forward(hidden_states, expert_idx, topk_weights, gate_up, down, inter_dim)

Examples:
  MOE_CASE=case01 python benchmark_flash_grouped_moe.py --impl baseline --warmup-iters 1 --bench-iters 3
  MOE_CASE=all python benchmark_flash_grouped_moe.py --impl submission --report-json out.json
  MOE_CASE=all python benchmark_flash_grouped_moe.py --routing-only
"""
import argparse
import gc
import importlib.util
import json
import os
import platform
import statistics
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.normpath(os.path.join(HERE, "..", "..", "test", "baselines"))
TOL, MAX_FAIL_RATIO = 1e-3, 0.01


# --------------------------------------------------------------------------- config
def load_cases(path=None):
    with open(path or os.path.join(HERE, "test_cases.json")) as f:
        cfg = json.load(f)
    return cfg["common"], cfg["cases"]


def select_case(name):
    common, cases = load_cases()
    if name == "all":
        return common, cases
    for c in cases:
        if c["name"] == name:
            return common, [c]
    raise KeyError(f"MOE_CASE={name!r} not in test_cases.json")


# --------------------------------------------------------------------------- routing
def zipf_probs(n, alpha, device):
    return (1.0 / (torch.arange(1, n + 1, device=device, dtype=torch.float64) ** alpha)).float()


def build_routing(T, G, P, K, top_k_group, dist, alpha, device, seed):
    """Returns expert_idx [T, K] int32 (global id = group * P + local) and topk_weights [T, K] fp32.

    Each token picks `top_k_group` groups, then K distinct experts from those groups.
    uniform: groups and local experts are uniform.  skew: Zipf(alpha) over groups and over
    local experts (hot group / hot expert = id 0).  Weights = softmax(randn logits) along K.
    """
    gen = torch.Generator(device=device).manual_seed(seed)
    gp = zipf_probs(G, alpha, device) if dist == "skew" else None
    lp = zipf_probs(P, alpha, device) if dist == "skew" else None
    if top_k_group == 1:
        groups = (torch.randint(0, G, (T, 1), generator=gen, device=device) if gp is None
                  else torch.multinomial(gp, T, replacement=True, generator=gen)[:, None])
    else:
        groups = torch.stack([torch.randperm(G, generator=gen)[:top_k_group] for _ in range(T)])
    groups = groups.expand(T, top_k_group)
    slot_group = groups[torch.arange(T, device=device)[:, None], torch.arange(K, device=device)[None] % top_k_group]

    def draw(n):
        if lp is None:
            return torch.randint(0, P, (n, K), generator=gen, device=device)
        return torch.multinomial(lp, n * K, replacement=True, generator=gen).view(n, K)

    local = draw(T)
    for _ in range(64):  # resample tokens with duplicated experts
        bad = (torch.sort(local, dim=1).values.diff(dim=1) == 0).any(dim=1)
        if not bool(bad.any()):
            break
        local[bad] = draw(int(bad.sum()))
    expert_idx = (slot_group * P + local).to(torch.int32)
    topk_weights = torch.softmax(torch.randn(T, K, generator=gen, device=device), dim=-1)
    return expert_idx, topk_weights.contiguous()


def routing_summary(expert_idx, G, P):
    counts = torch.bincount(expert_idx.reshape(-1).long(), minlength=G * P)
    per_expert = counts.view(G, P)
    return {"max_tokens_per_expert": int(counts.max()), "min_tokens_per_expert": int(counts.min()),
            "tokens_per_group": per_expert.sum(1).tolist(),
            "max_tokens_per_group": int(per_expert.sum(1).max())}


# --------------------------------------------------------------------------- golden
_MM_MODE = None


def mm_mode():
    """'out_dtype' uses torch.mm(bf16, bf16, out_dtype=fp32) (same FP32 accumulation, much
    faster) if the build supports it and matches an IEEE fp32 matmul; otherwise fp32 copies."""
    global _MM_MODE
    if _MM_MODE is None:
        _MM_MODE = "fp32"
        try:
            a = torch.randn(256, 512, device="cuda").bfloat16()
            b = torch.randn(512, 256, device="cuda").bfloat16()
            y = torch.mm(a, b, out_dtype=torch.float32)
            ref = a.float() @ b.float()
            if y.dtype == torch.float32 and bool(torch.allclose(y, ref, rtol=1e-4, atol=1e-3)):
                _MM_MODE = "out_dtype"
        except Exception:
            pass
    return _MM_MODE


def mm_f32(a_bf16, b_bf16):
    """bf16 x bf16 with FP32 accumulation, returned in FP32 (never truncated)."""
    if mm_mode() == "out_dtype":
        return torch.mm(a_bf16, b_bf16, out_dtype=torch.float32)
    return a_bf16.float() @ b_bf16.float()


def golden_forward(hidden_states, gate_up_proj, down_proj, expert_idx, topk_weights, inter_dim):
    """Steps 1-5 exactly as the official script. Per-expert loop (host syncs) -> slow by design."""
    T, K = expert_idx.shape
    H, I = hidden_states.shape[1], inter_dim
    # weights are [E, 2I, H] / [E, H, I] (4-D [G, P, ...] layouts are also accepted)
    gw, dw = (lambda e: gate_up_proj[e]), (lambda e: down_proj[e])
    if gate_up_proj.dim() == 4:
        gw = lambda e: gate_up_proj[e // gate_up_proj.shape[1], e % gate_up_proj.shape[1]]
        dw = lambda e: down_proj[e // down_proj.shape[1], e % down_proj.shape[1]]
    E = gate_up_proj.shape[0] * (gate_up_proj.shape[1] if gate_up_proj.dim() == 4 else 1)
    flat_e_cpu = expert_idx.reshape(-1).cpu()
    sort_idx = torch.argsort(expert_idx.reshape(-1))
    counts = torch.bincount(flat_e_cpu, minlength=E).tolist()
    acc = torch.zeros(T * K, H, dtype=torch.bfloat16, device=hidden_states.device)
    w_flat = topk_weights.reshape(-1, 1)
    off = 0
    for e in range(E):
        n = counts[e]
        if n == 0:
            continue
        idx = sort_idx[off:off + n]
        off += n
        x_e = hidden_states[idx // K]
        y1 = mm_f32(x_e, gw(e).t()).to(torch.bfloat16)
        act = (y1[:, I:].float() * F.silu(y1[:, :I].float())).to(torch.bfloat16)          # step 2
        y2 = mm_f32(act, dw(e).t())  # step 3, fp32
        acc[idx] = (y2 * w_flat[idx]).to(torch.bfloat16)                                  # step 4
    return acc.view(T, K, H).float().sum(dim=1).to(torch.bfloat16)                        # step 5


def error_stats(actual, expected):
    a, e = actual.float(), expected.float()
    bad = (a - e).abs() > TOL * e.abs()
    fail_count = int(bad.sum())
    total = e.numel()
    has_bad_nan = bool((~torch.isfinite(a)).any())
    fail_ratio = fail_count / max(total, 1)
    return {"fail_count": fail_count, "total_count": total, "fail_ratio": fail_ratio,
            "has_nan_or_inf": has_bad_nan, "max_abs_err": float((a - e).abs().max()) if total else 0.0,
            "pass": (fail_ratio < MAX_FAIL_RATIO) and not has_bad_nan}


# --------------------------------------------------------------------------- plumbing
def load_submission(spec):
    if os.path.isfile(spec):
        name = "moe_submission_" + os.path.splitext(os.path.basename(os.path.dirname(spec)))[0]
        modspec = importlib.util.spec_from_file_location(name, spec)
        mod = importlib.util.module_from_spec(modspec)
        sys.path.insert(0, os.path.dirname(os.path.abspath(spec)))
        modspec.loader.exec_module(mod)
        sys.modules[name] = mod
        return mod
    return importlib.import_module(spec)


def bench(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ms = []
    for _ in range(iters):
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        ms.append(s.elapsed_time(e))
    return {"mean_ms": statistics.fmean(ms), "median_ms": statistics.median(ms),
            "min_ms": min(ms), "max_ms": max(ms)}


def make_weights(E, I, H, device, gen, scale):
    def rnd(*shape):
        # bf16 directly on the GPU: no 18.8 GiB fp32 temporary at H=7168 (14.06 GiB result)
        return torch.randn(*shape, generator=gen, device=device, dtype=torch.bfloat16).mul_(scale)
    return rnd(E, 2 * I, H), rnd(E, H, I)


def gib(t):
    return sum(x.numel() * x.element_size() for x in t) / 2**30


# --------------------------------------------------------------------------- main
def run_one(case, common, args, device, submission):
    name, seqlens, H, K = case["name"], case["seqlens"], case["hidden_size"], case["top_k"]
    G, P, I = common["num_groups"], common["experts_per_group"], common["intermediate_size"]
    E = G * P
    alpha = common["skew_zipf_alpha"]
    T = sum(seqlens)
    print(f"===== {name}: T={T} seqlens={seqlens} H={H} K={K} dist={case['distribution']} =====", flush=True)
    gen = torch.Generator(device=device).manual_seed(args.seed + 1)
    expert_idx, topk_weights = build_routing(T, G, P, K, common["top_k_group"], case["distribution"], alpha,
                                             device, args.seed)
    rsum = routing_summary(expert_idx, G, P)
    print(f"routing: {rsum}", flush=True)
    res = {"case": name, "T": T, "seqlens": seqlens, "H": H, "K": K, "I": I, "G": G, "P": P,
           "distribution": case["distribution"], "routing": rsum}
    if args.routing_only:
        return res

    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    mem0 = torch.cuda.memory_allocated()
    hidden_states = torch.randn(T, H, generator=gen, device=device, dtype=torch.bfloat16)
    gate_up, down = make_weights(E, I, H, device, gen, args.weight_scale * H ** -0.5)
    torch.cuda.empty_cache()
    res["weight_GiB"] = round(gib([gate_up, down]), 3)

    t0 = time.perf_counter()
    expected = golden_forward(hidden_states, gate_up, down, expert_idx, topk_weights, I)
    torch.cuda.synchronize()
    res["golden_compute_s"] = round(time.perf_counter() - t0, 2)
    torch.cuda.empty_cache()

    for impl in args.impl.split(","):
        item = {"impl_label": "golden_pytorch" if impl == "baseline" else impl}
        try:
            if impl == "baseline":
                fn = lambda: golden_forward(hidden_states, gate_up, down, expert_idx, topk_weights, I)
                out = fn()
            else:
                t0 = time.perf_counter()
                gu, dn = submission.preprocess_weights(gate_up, down)
                torch.cuda.synchronize()
                item["preprocess_s"] = round(time.perf_counter() - t0, 3)
                # Free the originals when the submission made its own copies (H=7168: 14 GiB each).
                if gu is not gate_up:
                    del gate_up
                if dn is not down:
                    del down
                torch.cuda.empty_cache()
                item["mem_after_preprocess_GiB"] = round(torch.cuda.memory_allocated() / 2**30, 3)
                fn = lambda: submission.grouped_moe_forward(hidden_states, expert_idx, topk_weights, gu, dn, I)
                out = fn()
                torch.cuda.synchronize()
            assert out.shape == expected.shape and out.dtype == expected.dtype and out.device == expected.device
            item.update(error_stats(out, expected))
            del out
            if not args.check_only:
                item.update(bench(fn, args.warmup_iters, args.bench_iters))
            del fn
            if impl != "baseline":
                del gu, dn
            torch.cuda.empty_cache()
        except Exception as exc:
            item.update({"pass": False, "error": f"{type(exc).__name__}: {exc}"})
        item["peak_mem_GiB"] = round(torch.cuda.max_memory_allocated() / 2**30, 3)
        res[impl] = item
        print(f"  [{item['impl_label']}] pass={item.get('pass')} fail_ratio={item.get('fail_ratio', float('nan')):.3e} "
              f"median_ms={item.get('median_ms', float('nan')):.4f} min_ms={item.get('min_ms', float('nan')):.4f} "
              f"peak_mem={item['peak_mem_GiB']}GiB {item.get('error', '')}", flush=True)
    del hidden_states, expert_idx, topk_weights, expected, gate_up, down
    gc.collect()
    torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--moe-case", default=None, help="case01..case12 | all (overrides env MOE_CASE)")
    p.add_argument("--impl", default="baseline", help="comma list of baseline,submission")
    p.add_argument("--submission", default=None,
                   help="path to submission.py or importable module (default: search, see below)")
    p.add_argument("--warmup-iters", type=int, default=5)
    p.add_argument("--bench-iters", type=int, default=20)
    p.add_argument("--check-only", action="store_true")
    p.add_argument("--routing-only", action="store_true", help="CPU-only routing load check, no weights")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--weight-scale", type=float, default=1.0, help="std of weights before 1/sqrt(H)")
    p.add_argument("--report-json", default=None)
    args = p.parse_args()

    name = args.moe_case or os.environ.get("MOE_CASE", "all")
    common, cases = select_case(name)
    try:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    except Exception:
        pass
    torch.backends.cuda.matmul.allow_tf32 = False

    submission = None
    if "submission" in args.impl.split(","):
        spec = args.submission
        if spec is None:
            for cand in (os.path.join(HERE, "submission.py"),
                         os.path.normpath(os.path.join(HERE, "..", "..", "src", "flash_grouped_moe", "submission.py"))):
                if os.path.isfile(cand):
                    spec = cand
                    break
        if spec is None:
            p.error("--impl submission needs a submission.py (use --submission)")
        submission = load_submission(spec)
        print(f"submission module: {spec}")

    device = torch.device("cpu" if args.routing_only or not torch.cuda.is_available() else "cuda")
    report = {"op": "flash_grouped_moe", "common": common, "impls": args.impl.split(","),
              "torch": torch.__version__, "device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
              "warmup_iters": args.warmup_iters, "bench_iters": args.bench_iters,
              "tolerance": {"rel_tol": TOL, "max_fail_ratio_exclusive": MAX_FAIL_RATIO},
              "golden_mm_mode": mm_mode() if device.type == "cuda" else None, "cases": []}
    all_pass = True
    for case in cases:
        res = run_one(case, common, args, device, submission)
        report["cases"].append(res)
        for impl in args.impl.split(","):
            all_pass &= res.get(impl, {}).get("pass", False) or impl == "baseline"
        out_path = args.report_json or os.path.join(DEFAULT_OUT, f"moe_{report['impls'][0]}.json")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
    report["all_pass"] = all_pass
    with open(out_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"report -> {out_path}")
    sys.exit(0 if all_pass or args.routing_only else 1)


if __name__ == "__main__":
    main()
