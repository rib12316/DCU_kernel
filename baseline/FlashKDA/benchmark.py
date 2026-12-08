#!/usr/bin/env python3
"""Flash-KDA benchmark: all 10 official cases (H=96, D=128, bf16) x 3 state modes.

Cases:
  fixed  [271] [512] [963] [4096] [8192] [16384]          (B=1, cu_seqlens=None)
  varlen [15, 256, 31, 1300] [191, 212, 322, 500]
         [1024, 2048, 4096, 8192] [22, 76, 1000, 2000]    (B=1, cu_seqlens given)
Modes: bf16 state, no state, fp32 state.
Timing: HIP/CUDA events around fwd() only; official defaults warmup=30, iters=200, repeats=5.

  python benchmark.py --impl torch_ref --warmup 1 --iters 2 --repeats 1
  python benchmark.py --impl custom --module-path ../../build/flash_kda.so --report-json kda.json
"""
import argparse
import importlib.util
import json
import os
import platform
import statistics
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch_ref  # noqa: E402

DEFAULT_OUT = os.path.normpath(os.path.join(HERE, "..", "..", "test", "baselines"))
FIXED = [[271], [512], [963], [4096], [8192], [16384]]
VARLEN = [[15, 256, 31, 1300], [191, 212, 322, 500], [1024, 2048, 4096, 8192], [22, 76, 1000, 2000]]
MODES = ("bf16", "none", "fp32")


def load_custom(spec):
    if os.path.isfile(spec):
        modspec = importlib.util.spec_from_file_location("flash_kda_custom", spec)
        mod = importlib.util.module_from_spec(modspec)
        sys.path.insert(0, os.path.dirname(os.path.abspath(spec)))
        modspec.loader.exec_module(mod)
        return mod.fwd
    return importlib.import_module(spec).fwd


def time_once(fn, iters):
    s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    s.record()
    for _ in range(iters):
        fn()
    e.record()
    e.synchronize()
    return s.elapsed_time(e) / iters


def run_case(fn, seqlens, fixed, mode, chunk, args):
    kwargs = torch_ref.make_inputs(seqlens, H=args.H, device="cuda", seed=args.seed, fixed_batch=fixed)
    out = torch.empty_like(kwargs["q"])
    s0, s1 = torch_ref.initial_state_for(kwargs, mode, out.device, init="randn")
    call = lambda: fn(q=kwargs["q"], k=kwargs["k"], v=kwargs["v"], g=kwargs["g"], beta=kwargs["beta"],
                      scale=kwargs["scale"], out=out, A_log=kwargs["A_log"], dt_bias=kwargs["dt_bias"],
                      initial_state=s0, final_state=s1, cu_seqlens=kwargs["cu_seqlens"])
    try:
        call()
    except TypeError:
        call = lambda: fn(q=kwargs["q"], k=kwargs["k"], v=kwargs["v"], g=kwargs["g"], beta=kwargs["beta"],
                          scale=kwargs["scale"], out=out)
    torch.cuda.synchronize()
    for _ in range(args.warmup):
        call()
    torch.cuda.synchronize()
    reps = [time_once(call, args.iters) for _ in range(args.repeats)]
    total_tokens = sum(seqlens)
    res = {"mode": mode, "chunk": chunk, "mean_ms": statistics.fmean(reps), "median_ms": statistics.median(reps),
           "min_ms": min(reps), "max_ms": max(reps), "us_per_token": statistics.median(reps) * 1e3 / total_tokens,
           "repeats_ms": [round(r, 4) for r in reps]}
    del out, s0, s1, kwargs
    torch.cuda.empty_cache()
    return res


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--impl", default="torch_ref", help="torch_ref | custom")
    p.add_argument("--module-path", default="flash_kda")
    p.add_argument("--cases", default="all", help="all | fixed | varlen | comma list of case names")
    p.add_argument("--modes", default=",".join(MODES))
    p.add_argument("--chunk", type=int, default=16)
    p.add_argument("--H", type=int, default=96)
    p.add_argument("--warmup", type=int, default=30)
    p.add_argument("--iters", type=int, default=200)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--report-json", default=None)
    args = p.parse_args()

    fn = torch_ref.fwd if args.impl == "torch_ref" else load_custom(args.module_path)
    cases = [("fixed_" + str(s[0]), s, True) for s in FIXED] + [("varlen_" + "_".join(map(str, s)), s, False) for s in VARLEN]
    if args.cases == "fixed":
        cases = cases[:len(FIXED)]
    elif args.cases == "varlen":
        cases = cases[len(FIXED):]
    elif args.cases != "all":
        cases = [c for c in cases if c[0] in args.cases.split(",")]

    report = {"op": "flash_kda", "impl": args.impl, "module": args.module_path, "torch": torch.__version__,
              "device": torch.cuda.get_device_name(0), "H": args.H, "D": 128,
              "warmup": args.warmup, "iters": args.iters, "repeats": args.repeats, "cases": []}
    for name, seqlens, fixed in cases:
        for mode in args.modes.split(","):
            r = run_case(fn, seqlens, fixed, mode, args.chunk, args)
            r.update({"case": name, "seqlens": seqlens, "T": sum(seqlens), "varlen": not fixed})
            report["cases"].append(r)
            print(f"[{name:>26} mode={mode:<4}] median={r['median_ms']:.4f} ms  min={r['min_ms']:.4f}  "
                  f"max={r['max_ms']:.4f}  ({r['us_per_token']:.2f} us/token)", flush=True)
            out_path = args.report_json or os.path.join(DEFAULT_OUT, f"flash_kda_{args.impl}.json")
            os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
            with open(out_path, "w") as f:
                json.dump(report, f, indent=2)
    print(f"report -> {out_path}")


if __name__ == "__main__":
    main()
