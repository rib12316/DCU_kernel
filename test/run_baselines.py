#!/usr/bin/env python3
"""Unified baseline runner: Group-GEMM, Flash-Grouped-MoE, Flash-KDA, in sequence.

Writes test/baselines/{group_gemm,moe,flash_kda}_baseline.json (written after every case by
the child scripts, so partial results survive an OOM / abort). Exit code is non-zero if any
stage fails its own pass criteria.

  python test/run_baselines.py                  # official-ish iteration counts (slow)
  python test/run_baselines.py --quick          # tiny iteration counts, ~minutes
  python test/run_baselines.py --skip moe --gg-impl vendor,custom --gg-custom src/group_gemm/bind.py
  python test/run_baselines.py --moe-impl submission --moe-submission src/flash_grouped_moe/submission.py
"""
import argparse
import os
import subprocess
import sys
import time

ROOT = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
BASE = os.path.join(ROOT, "baseline")
OUT = os.path.join(ROOT, "test", "baselines")
PY = sys.executable


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--quick", action="store_true", help="warmup=1, iters=3 (gg/moe), kda 1x2x1")
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--iters", type=int, default=20)
    p.add_argument("--kda-warmup", type=int, default=5)
    p.add_argument("--kda-iters", type=int, default=20)
    p.add_argument("--kda-repeats", type=int, default=3)
    p.add_argument("--gg-cases", default="official")
    p.add_argument("--gg-layouts", default="NT,NN,TN")
    p.add_argument("--gg-impl", default="loop,vendor")
    p.add_argument("--gg-custom", default=None)
    p.add_argument("--moe-case", default="all")
    p.add_argument("--moe-impl", default="baseline")
    p.add_argument("--moe-submission", default=None)
    p.add_argument("--kda-impl", default="torch_ref")
    p.add_argument("--kda-module", default="flash_kda")
    p.add_argument("--kda-cases", default="all")
    p.add_argument("--skip", default="", help="comma list of gg,moe,kda")
    args = p.parse_args()
    if args.quick:
        args.warmup, args.iters = 1, 3
        args.kda_warmup, args.kda_iters, args.kda_repeats = 1, 2, 1

    os.makedirs(OUT, exist_ok=True)
    stages = []
    gg = [PY, os.path.join(BASE, "GroupGemm", "grouped_gemm_ref.py"), "--cases", args.gg_cases,
          "--layouts", args.gg_layouts, "--impl", args.gg_impl, "--warmup", str(args.warmup), "--iters", str(args.iters),
          "--report-json", os.path.join(OUT, "group_gemm_baseline.json")]
    if args.gg_custom:
        gg += ["--custom-module", args.gg_custom]
    stages.append(("gg", "Group-GEMM", gg, False))
    moe = [PY, os.path.join(BASE, "Flash-Grouped-MoE", "benchmark_flash_grouped_moe.py"),
           "--moe-case", args.moe_case, "--impl", args.moe_impl, "--warmup-iters", str(args.warmup),
           "--bench-iters", str(args.iters), "--report-json", os.path.join(OUT, "moe_baseline.json")]
    if args.moe_submission:
        moe += ["--submission", args.moe_submission]
    stages.append(("moe", "Flash-Grouped-MoE", moe, False))
    kda = [PY, os.path.join(BASE, "FlashKDA", "benchmark.py"), "--impl", args.kda_impl, "--module-path", args.kda_module,
           "--cases", args.kda_cases, "--warmup", str(args.kda_warmup), "--iters", str(args.kda_iters),
           "--repeats", str(args.kda_repeats), "--report-json", os.path.join(OUT, "flash_kda_baseline.json")]
    stages.append(("kda", "Flash-KDA", kda, False))
    skip = set(filter(None, args.skip.split(",")))

    failed, summary = [], []
    for key, title, cmd, _ in stages:
        if key in skip:
            summary.append((title, "skipped"))
            continue
        print(f"\n{'=' * 20} {title} {'=' * 20}\n{' '.join(cmd)}", flush=True)
        t0 = time.time()
        rc = subprocess.call(cmd, cwd=ROOT)
        summary.append((title, f"rc={rc} ({time.time() - t0:.0f}s)"))
        if rc != 0:
            failed.append(title)
    print("\n===== summary =====")
    for title, status in summary:
        print(f"  {title:<20} {status}")
    print(f"results in {OUT}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
