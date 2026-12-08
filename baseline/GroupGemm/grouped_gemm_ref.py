#!/usr/bin/env python3
"""Group-GEMM spec-exact reference: 14 official cases (TRUE (K, N) order) + edge cases.

Fixes the official `grouped_gemm_torch_test.py` K/N swap bug: every case here is
declared and consumed as (G, K, N), so C_g = A_g[M_i, K] @ B_g[K, N] -> [M_i, N].

Layouts (all bf16):
  NT: A[M, K] row-major,  B[G, N, K] row-major  (C_g = A_g @ B_g^T)
  NN: A[M, K] row-major,  B[G, K, N] row-major  (C_g = A_g @ B_g)
  TN: A[K, M] (column-major, i.e. stride (1, K)), B[G, K, N] row-major (C_g = A_g^T @ B_g)

Golden: per-group exact FP32-accumulated matmul, truncated to bf16.
Checks: torch.allclose(rtol=1e-2, atol=1e-1) AND Frobenius rel_res <= 1e-3.

Implementations:
  golden        pure fp32 per-group torch.mm (correctness oracle, also timed)
  loop          naive bf16 per-group torch.mm Python loop (torch_loop_ms baseline)
  vendor        torch.nn.functional.grouped_mm  -> hipBLASLt (reference ONLY, never a submission)
  custom        --custom-module <path.py | module name>, entry --custom-entry
                (default `grouped_gemm_forward(a, b, group_sizes, offs, layout)`)

Examples:
  python grouped_gemm_ref.py --cases all --layouts NT --impl golden --check-only
  python grouped_gemm_ref.py --cases gg7,gg11 --layouts NT,NN,TN --impl vendor \
      --warmup 5 --iters 20 --report-json ../../test/baselines/group_gemm_vendor.json
  python grouped_gemm_ref.py --impl custom --custom-module ../../src/group_gemm/binding.py
"""
import argparse
import importlib.util
import json
import math
import os
import platform
import statistics
import sys
import time

import torch
import torch.nn.functional as F

# (tag, G, K, N, dist, m_spec, note). K and N are the TRUE values from the task table.
OFFICIAL_CASES = [
    ("gg1", 8, 4096, 14336, "uniform", 256, "short-seq, low G"),
    ("gg2", 16, 4096, 14336, "uniform", 512, "short-seq, mid G"),
    ("gg3", 32, 4096, 14336, "uniform", 1024, "short-seq, high G"),
    ("gg4", 64, 4096, 14336, "uniform", 2048, "mid-seq, high G"),
    ("gg5", 128, 2048, 8192, "uniform", 4096, "mid-seq, very high G"),
    ("gg6", 64, 4096, 14336, "uniform", 8192, "long-seq, high G"),
    ("gg7", 128, 2048, 7168, "uniform", 16384, "long-seq, very high G (hipBLASLt bug case)"),
    ("gg8", 64, 2048, 8192, "uniform", 32768, "very long-seq, mid G"),
    ("gg9", 16, 4096, 14336, "uniform", [256, 512, 1024, 2048], "varlen cycle, short"),
    ("gg10", 32, 4096, 14336, "uniform", [1024, 2048, 4096, 8192], "varlen cycle, mid/long"),
    ("gg11", 128, 2048, 7168, "skew", 8192, "long-seq, skew (group 0 = total//2)"),
    ("gg12", 64, 4096, 14336, "skew", 16384, "very long-seq, skew"),
    ("gg13", 64, 4096, 14336, "varlen-skew", [4096, 8192, 16384, 32768], "varlen cycle, skew"),
    ("gg14", 128, 1024, 4096, "skew", 32768, "very long-seq, very high G, skew"),
]
# Extra edge cases (not official).
EXTRA_CASES = [
    ("empty_group", 8, 1024, 1024, "empty", [0, 37, 0, 0, 64, 1, 0, 300], "several M_i == 0"),
    ("zipf_skew", 64, 2048, 4096, "zipf", 8192, "Zipfian(1.2) token skew"),
]
ALL_CASES = OFFICIAL_CASES + EXTRA_CASES

RTOL, ATOL = 1e-2, 1e-1
REL_RES_TOL = 1e-3


# --------------------------------------------------------------------------- shapes
def proportional(weights, total):
    """Integer counts proportional to `weights`, summing exactly to `total` (largest remainder)."""
    wsum = sum(weights)
    sizes = [w * total // wsum for w in weights]
    rem = total - sum(sizes)
    order = sorted(range(len(weights)), key=lambda i: -(weights[i] * total % wsum))
    for i in order[:rem]:
        sizes[i] += 1
    return sizes


def group_sizes_for(G, m_spec, dist, gen):
    if dist == "uniform":
        if isinstance(m_spec, (list, tuple)):
            # varlen cycle: total = sum(m_spec), split over the cycled pattern by proportion.
            base = [int(m_spec[i % len(m_spec)]) for i in range(G)]
            return proportional(base, sum(int(m) for m in m_spec))
        assert int(m_spec) % G == 0, "uniform cases expect tokens divisible by G"
        return [int(m_spec) // G] * G
    if dist == "skew":
        total = int(m_spec)
        rest = total - total // 2
        base, extra = rest // (G - 1), rest % (G - 1)
        return [total // 2] + [base + (1 if i < extra else 0) for i in range(G - 1)]
    if dist == "varlen-skew":
        # Cycle the varlen pattern, then apply the official skew rule on top of it:
        # group 0 takes total // 2, the other groups keep the pattern's proportions.
        base = [int(m_spec[i % len(m_spec)]) for i in range(G)]
        total = sum(int(m) for m in m_spec)            # NOT sum(base): the pattern is not repeated G/L times
        return [total // 2] + proportional(base[1:], total - total // 2)
    if dist == "empty":
        return list(m_spec)
    if dist == "zipf":
        total = int(m_spec)
        perm = torch.randperm(G, generator=gen)
        w = 1.0 / (perm.double() + 1.0).pow(1.2)
        w = (w / w.sum() * total).floor().long()
        w[-1] += total - int(w.sum())
        return w.tolist()
    raise ValueError(dist)


def build_case(tag, seed):
    for c in ALL_CASES:
        if c[0] == tag:
            break
    else:
        raise KeyError(tag)
    _, G, K, N, dist, m_spec, note = c
    gen = torch.Generator().manual_seed(seed)
    sizes = group_sizes_for(G, m_spec, dist, gen)
    assert len(sizes) == G and sum(sizes) > 0
    return {"tag": tag, "official": tag in [c[0] for c in OFFICIAL_CASES], "G": G, "K": K, "N": N,
            "dist": dist, "sizes": sizes, "M": sum(sizes), "note": note}


def make_inputs(case, layout, device, gen):
    """Returns (a, b, group_sizes(int32), offs(int32)). Tensors are bf16 on `device`."""
    G, K, N, M = case["G"], case["K"], case["N"], case["M"]
    def rnd(*shape):
        # generated directly in bf16 on the GPU (no fp32 CPU tensor + H2D copy)
        return torch.randn(*shape, generator=gen, device=device, dtype=torch.bfloat16).mul_(0.1)
    w = rnd(G, K, N)                                   # canonical B_g[K, N]
    if layout == "NT":
        a, b = rnd(M, K), w.transpose(1, 2)            # A[M,K], B[G,N,K]
    elif layout == "NN":
        a, b = rnd(M, K), w                            # A[M,K], B[G,K,N]
    elif layout == "TN":
        a, b = rnd(M, K).t(), w                        # A[K,M] (stride (1,K)), B[G,K,N]
    else:
        raise ValueError(layout)
    sizes = torch.tensor(case["sizes"], dtype=torch.int32, device=device)
    offs = torch.cumsum(sizes, 0, dtype=torch.int32)
    return a, b, sizes, offs


# --------------------------------------------------------------------------- math
def set_fp32_exact():
    """Golden must not silently use a reduced-precision fp32 matmul path."""
    try:
        torch.backends.cuda.matmul.fp32_precision = "ieee"
    except Exception:
        pass
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


def golden(a, b, sizes, layout):
    """Per-group FP32-accumulated matmul -> bf16. Handles M_i == 0 groups."""
    G = b.shape[0]
    N = b.shape[1] if layout == "NT" else b.shape[2]
    M = a.shape[1] if layout == "TN" else a.shape[0]
    K = b.shape[2] if layout == "NT" else b.shape[1]
    out = torch.empty(M, N, dtype=torch.bfloat16, device=a.device)
    off = 0
    for g in range(G):
        m = int(sizes[g])
        if m == 0:
            continue
        ag = a[:, off:off + m].t() if layout == "TN" else a[off:off + m]
        bg = b[g].float().t() if layout == "NT" else b[g].float()
        out[off:off + m] = (ag.float() @ bg).to(torch.bfloat16)
        off += m
    return out


def verify(out, ref):
    assert out.shape == ref.shape, f"shape {tuple(out.shape)} != {tuple(ref.shape)}"
    assert out.dtype == ref.dtype, f"dtype {out.dtype} != {ref.dtype}"
    o, r = out.float(), ref.float()
    finite = bool(torch.isfinite(o).all())
    allclose = bool(torch.allclose(o, r, rtol=RTOL, atol=ATOL))
    diff = o - r
    rel_res = float(diff.norm() / torch.clamp(r.norm(), min=1e-12))
    max_abs = float(diff.abs().max()) if diff.numel() else 0.0
    max_rel = float((diff.abs() / torch.clamp(r.abs(), min=1e-6)).max()) if diff.numel() else 0.0
    ok = finite and allclose and rel_res <= REL_RES_TOL
    return {"pass": ok, "finite": finite, "allclose": allclose, "rel_res": rel_res,
            "max_abs_err": max_abs, "max_rel_err": max_rel}


# --------------------------------------------------------------------------- implementations
def vendor_grouped_mm(a, b, sizes, offs, layout):
    """torch.nn.functional.grouped_mm (hipBLASLt on DTK). REFERENCE BASELINE ONLY."""
    mb = b.transpose(1, 2) if layout == "NT" else b      # F.grouped_mm wants B as [G, K, N]
    if layout == "TN":
        try:
            return F.grouped_mm(a.t(), mb, offs=offs)
        except Exception:
            out = torch.empty(a.shape[1], b.shape[2], dtype=a.dtype, device=a.device)
            off = 0
            for g in range(b.shape[0]):
                m = int(sizes[g])
                if m:
                    out[off:off + m] = F.grouped_mm(a[:, off:off + m].t().contiguous()[None], mb[g][None])[0]
                off += m
            return out
    return F.grouped_mm(a, mb, offs=offs)


def torch_loop(a, b, sizes, offs, layout):
    """Naive baseline: per-group torch.mm on bf16 with Python loop and int(sizes[g]) syncs."""
    G = b.shape[0]
    N = b.shape[1] if layout == "NT" else b.shape[2]
    M = a.shape[1] if layout == "TN" else a.shape[0]
    out = torch.empty(M, N, dtype=a.dtype, device=a.device)
    off = 0
    for g in range(G):
        m = int(sizes[g])
        if m:
            ag = a[:, off:off + m].t() if layout == "TN" else a[off:off + m]
            bg = b[g].t() if layout == "NT" else b[g]
            out[off:off + m] = torch.mm(ag, bg)
        off += m
    return out


def load_custom(spec, entry):
    """Load `spec` (file path or importable module name) and return the entry callable."""
    if os.path.isfile(spec):
        name = "gg_custom_" + os.path.splitext(os.path.basename(spec))[0]
        modspec = importlib.util.spec_from_file_location(name, spec)
        mod = importlib.util.module_from_spec(modspec)
        modspec.loader.exec_module(mod)
        sys.modules[name] = mod
    else:
        mod = importlib.import_module(spec)
    fn = getattr(mod, entry, None) or getattr(mod, "grouped_gemm", None) or getattr(mod, "forward", None)
    if fn is None:
        raise AttributeError(f"{spec} exposes none of {entry}/grouped_gemm/forward")
    return fn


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


def free_mem():
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()


# --------------------------------------------------------------------------- main
def main():
    here = os.path.dirname(os.path.abspath(__file__))
    default_out = os.path.normpath(os.path.join(here, "..", "..", "test", "baselines"))
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--cases", default="all", help="comma list of gg1..gg14/edge tags, `official`, `extra`, `all`")
    p.add_argument("--layouts", default="NT,NN,TN")
    p.add_argument("--impl", default="loop,vendor", help="comma list of loop,golden,vendor,custom")
    p.add_argument("--custom-module", default=None, help="path.py or importable module for --impl custom")
    p.add_argument("--custom-entry", default="grouped_gemm_forward",
                   help="callable name(a, b, group_sizes, offs, layout) -> C[M, N]")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--check-only", action="store_true", help="verify only, no timing")
    p.add_argument("--report-json", default=None, help="default test/baselines/group_gemm_<impl>.json")
    args = p.parse_args()

    set_fp32_exact()
    device = torch.device("cuda")
    tags = args.cases.split(",")
    if args.cases == "all":
        tags = [c[0] for c in ALL_CASES]
    elif args.cases == "official":
        tags = [c[0] for c in OFFICIAL_CASES]
    elif args.cases == "extra":
        tags = [c[0] for c in EXTRA_CASES]
    impls = args.impl.split(",")
    if "custom" in impls and not args.custom_module:
        p.error("--impl custom requires --custom-module")
    custom = load_custom(args.custom_module, args.custom_entry) if args.custom_module else None
    layouts = args.layouts.split(",")

    report = {"op": "group_gemm", "impls": impls, "torch": torch.__version__, "python": platform.python_version(),
              "device": torch.cuda.get_device_name(0), "warmup": args.warmup, "iters": args.iters,
              "checks": {"allclose_rtol": RTOL, "allclose_atol": ATOL, "rel_res_tol": REL_RES_TOL},
              "note": "cases use TRUE (K, N); loop = naive per-group torch.mm, vendor = torch grouped_mm / hipBLASLt (vendor_ref, baseline only)",
              "results": {}}
    all_ok = True
    for tag in tags:
        case = build_case(tag, args.seed)
        for layout in layouts:
            free_mem()
            gen = torch.Generator(device=device).manual_seed(args.seed + 1234)
            a, b, sizes, offs = make_inputs(case, layout, device, gen)
            entry = {"G": case["G"], "K": case["K"], "N": case["N"], "M": case["M"], "dist": case["dist"],
                     "official": case["official"], "max_Mi": max(case["sizes"]), "min_Mi": min(case["sizes"]),
                     "weight_GiB": b.numel() * 2 / 2**30, "flops": 2 * case["M"] * case["K"] * case["N"]}
            ref = golden(a, b, sizes, layout)
            assert verify(ref, ref)["pass"]
            calls = {
                "loop": lambda: torch_loop(a, b, sizes, offs, layout),
                "golden": lambda: golden(a, b, sizes, layout),
                "vendor": lambda: vendor_grouped_mm(a, b, sizes, offs, layout),
                "custom": lambda: custom(a, b, sizes, offs, layout),
            }
            for impl in impls:
                item = {}
                try:
                    out = calls[impl]()
                    torch.cuda.synchronize()
                    item.update(verify(out, ref))
                    if not args.check_only:
                        item.update(bench(calls[impl], args.warmup, args.iters))
                        item["tflops"] = entry["flops"] / (item["median_ms"] * 1e-3) / 1e12
                    del out
                except Exception as exc:  # a crashing baseline must not abort the sweep
                    item.update({"pass": False, "error": f"{type(exc).__name__}: {exc}"})
                item["impl_label"] = {"vendor": "vendor_ref_hipblaslt", "loop": "torch_loop_naive"}.get(impl, impl)
                if impl == "loop":
                    item["torch_loop_ms"] = item.get("median_ms")
                if impl == "vendor" and not item.get("pass", False):
                    item["warning"] = "vendor hipBLASLt FAILED precision (known N=2048,G>=128 corruption bug?)"
                # Vendor precision failures are reported (hipBLASLt known bug) but only a
                # failing custom kernel makes the process exit non-zero.
                if impl == "custom":
                    all_ok &= item.get("pass", False)
                report["results"][f"{tag}/{layout}/{impl}"] = {**entry, **item}
                stats = ", ".join(f"{k}={v:.3e}" for k, v in item.items() if k in ("rel_res", "max_abs_err"))
                print(f"[{tag:>11} {layout} {impl:>6}] pass={item.get('pass')} {stats} "
                      f"median_ms={item.get('median_ms', float('nan')):.4f} "
                      f"tflops={item.get('tflops', float('nan')):.2f} {item.get('error', '')}", flush=True)
            del a, b, sizes, offs, ref
        report["all_pass"] = all_ok
        out_path = args.report_json or os.path.join(default_out, f"group_gemm_{impls[0]}.json")
        os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(report, f, indent=2)
    print(f"report -> {out_path}")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
