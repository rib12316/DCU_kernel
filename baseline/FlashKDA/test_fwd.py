#!/usr/bin/env python3
"""Flash-KDA correctness test (spec: official test_fwd.py + guide §3.4).

Cases x state modes (bf16 / none / fp32) x chunk sizes (16 / 32):
  fixed  T=8192 (B=1, cu_seqlens=None)
  varlen [1300, 547, 2048, 963, 271, 3063]  (T_total=8192)
  small sanity: T=1, 15, 16, 17, 33; batch B=3,T=48 (cu_seqlens=None); varlen with empty
  sequences; and a no-gate case (A_log=None).

Criterion: cos_diff(out, ref) < 1e-4 and cos_diff(final_state, ref) < 1e-4, amax_diff reported.

Implementations:
  torch_ref  this repo's vectorised golden (baseline/FlashKDA/torch_ref.py)
  custom     --module-path <flash_kda.so | .py | importable name>, entry `fwd(...)` (same kwargs)

Golden cache: test/baselines/kda_golden_cache/<name>_<key>.pt so custom kernels can be
checked without recomputing the slow golden (disable with --no-cache).

Examples:
  python test_fwd.py --impl torch_ref                 # self-check + fill cache
  python test_fwd.py --impl custom --module-path ../../build/flash_kda.so
  python test_fwd.py --impl custom --module-path ../../build/flash_kda.so --cases fixed_T8192,varlen_8192
"""
import argparse
import hashlib
import importlib.util
import json
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch_ref  # noqa: E402

DEFAULT_CACHE = os.path.normpath(os.path.join(HERE, "..", "..", "test", "baselines", "kda_golden_cache"))
COS_TOL = 1e-4

CASES = [  # (name, seqlens, fixed_batch, with_gate)
    ("fixed_T8192", [8192], True, True),
    ("varlen_8192", [1300, 547, 2048, 963, 271, 3063], False, True),
    ("T1", [1], True, True),
    ("T15", [15], True, True),
    ("T16", [16], True, True),
    ("T17", [17], True, True),
    ("T33", [33], True, True),
    ("batch_B3_T48", [48, 48, 48], True, True),
    ("varlen_empty", [0, 7, 0, 33, 100], False, True),
    ("nogate_T64", [64], True, False),
]
MODES = ("bf16", "none", "fp32")


def cache_key(name, seqlens, fixed, gate, mode, chunk, args):
    cfg = [name, seqlens, fixed, gate, mode, chunk, args.seed, args.state_init, args.state_scale, args.H]
    return hashlib.sha1(json.dumps(cfg).encode()).hexdigest()[:16]


def cache_path(cache_dir, name, key):
    return os.path.join(cache_dir, f"{name}_{key}.pt")


def golden_for(kwargs, name, seqlens, fixed, gate, mode, chunk, args):
    """Compute (or load) the golden outputs. Returns (out, final_state, from_cache)."""
    key = cache_key(name, seqlens, fixed, gate, mode, chunk, args)
    path = cache_path(args.cache_dir, name, key)
    if args.cache and os.path.isfile(path):
        blob = torch.load(path, map_location=kwargs["q"].device)
        return blob["out"], blob["final_state"], True
    out, st = torch_ref.call(torch_ref.fwd, kwargs, mode, chunk, args.state_init, args.state_scale)
    if args.cache:
        os.makedirs(args.cache_dir, exist_ok=True)
        torch.save({"out": out.cpu(), "final_state": None if st is None else st.cpu(), "cfg_key": key}, path)
    return out, st, False


def load_custom(spec):
    if os.path.isfile(spec):
        modspec = importlib.util.spec_from_file_location("flash_kda_custom", spec)
        mod = importlib.util.module_from_spec(modspec)
        sys.path.insert(0, os.path.dirname(os.path.abspath(spec)))
        modspec.loader.exec_module(mod)
        return mod
    return importlib.import_module(spec)


def custom_fwd(mod, **kw):
    fn = mod.fwd
    try:
        return fn(**kw)
    except TypeError:
        kw = {k: v for k, v in kw.items() if k != "chunk"}
        return fn(**kw)  # kernels compiled for a fixed chunk size


def amax_diff(a, b):
    return float((a.float() - b.float()).abs().max())


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--impl", default="torch_ref", help="torch_ref | custom")
    p.add_argument("--module-path", default="flash_kda", help="flash_kda.so / .py path or importable module")
    p.add_argument("--cases", default="all")
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--chunks", default="16,32")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--H", type=int, default=96)
    p.add_argument("--state-init", default="arange", help="arange (official) | randn")
    p.add_argument("--state-scale", type=float, default=1.0, help="multiplier on the initial state")
    p.add_argument("--cache-dir", default=DEFAULT_CACHE)
    p.add_argument("--no-cache", dest="cache", action="store_false")
    p.add_argument("--report-json", default=None)
    args = p.parse_args()

    mod = None
    if args.impl == "custom":
        try:
            mod = load_custom(args.module_path)
        except Exception as exc:
            sys.exit(f"cannot load custom module {args.module_path!r}: {exc}")

    names = [c[0] for c in CASES] if args.cases == "all" else args.cases.split(",")
    rows, all_ok = [], True
    for name, seqlens, fixed, gate in CASES:
        if name not in names:
            continue
        kwargs = torch_ref.make_inputs(seqlens, H=args.H, device="cuda", seed=args.seed, fixed_batch=fixed)
        if not gate:
            kwargs["A_log"], kwargs["dt_bias"] = None, None
        for mode in args.modes.split(","):
            for chunk in (int(c) for c in args.chunks.split(",")):
                ref_out, ref_st, cached = golden_for(kwargs, name, seqlens, fixed, gate, mode, chunk, args)
                row = {"case": name, "mode": mode, "chunk": chunk, "golden_cached": cached}
                if mod is not None:
                    out, st = torch_ref.call(lambda **kw: custom_fwd(mod, **kw), kwargs, mode, chunk,
                                             args.state_init, args.state_scale)
                    ok = bool(torch.isfinite(out.float()).all())
                    row["cos_diff_out"] = torch_ref.cos_diff(out, ref_out)
                    row["amax_diff_out"] = amax_diff(out, ref_out)
                    ok &= row["cos_diff_out"] < COS_TOL
                    if st is not None:
                        row["cos_diff_state"] = torch_ref.cos_diff(st, ref_st)
                        row["amax_diff_state"] = amax_diff(st, ref_st)
                        ok &= bool(torch.isfinite(st.float()).all()) and row["cos_diff_state"] < COS_TOL
                    row["pass"] = ok
                    del out, st
                else:
                    # self check of the golden: finite and cache round-trip stable
                    ok = bool(torch.isfinite(ref_out.float()).all())
                    if ref_st is not None:
                        ok &= bool(torch.isfinite(ref_st.float()).all())
                    row["pass"] = ok
                    if cached:
                        row["note"] = "golden loaded from cache"
                all_ok &= row["pass"]
                rows.append(row)
                extra = f" state_cos={row.get('cos_diff_state', float('nan')):.2e}" if "cos_diff_state" in row else ""
                print(f"[{name:>13} mode={mode:<4} C={chunk}] pass={row['pass']} "
                      f"cos={row.get('cos_diff_out', float('nan')):.2e} amax={row.get('amax_diff_out', float('nan')):.3e}"
                      f"{extra} cache={cached}", flush=True)
                del ref_out, ref_st
        torch.cuda.empty_cache()
    if args.report_json:
        os.makedirs(os.path.dirname(os.path.abspath(args.report_json)), exist_ok=True)
        with open(args.report_json, "w") as f:
            json.dump({"impl": args.impl, "module": args.module_path, "cos_tol": COS_TOL, "rows": rows,
                       "all_pass": all_ok}, f, indent=2)
    print(f"{'PASS' if all_ok else 'FAIL'} ({sum(r['pass'] for r in rows)}/{len(rows)})")
    sys.exit(0 if all_ok else 1)


if __name__ == "__main__":
    main()
