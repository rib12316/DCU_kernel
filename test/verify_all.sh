#!/usr/bin/env bash
# test/verify_all.sh -- One-click compliance audit + correctness verification for all 3 operators.
#   ./test/verify_all.sh          # full verification suite (all 30 KDA + 36 GG + 12 MoE)
#   ./test/verify_all.sh --quick  # fast smoke verification across all 3 operators
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

QUICK=0
if [ "${1:-}" = "--quick" ]; then QUICK=1; fi

echo "=== [1/5] ELF Zero-Vendor-BLAS Compliance Audit ==="
for so in build/flash_kda.so build/group_gemm_ext.so build/flash_grouped_moe_ext.so; do
  [ -f "$so" ] || { echo "Missing $so -- run ./build.sh first" >&2; exit 1; }
  BAD="$(readelf -d "$so" | grep NEEDED | grep -iE 'rocblas|hipblas|miopen' || true)"
  if [ -n "$BAD" ]; then
    echo "ERROR: vendor BLAS linked in $so: $BAD" >&2
    exit 1
  fi
  echo "  PASS clean ELF: $so"
done

echo "=== [2/5] Native gfx936 v_mmac Smoke Test ==="
./build/test_mma_smoke

echo "=== [3/5] Flash-KDA V3 Correctness ==="
if [ "$QUICK" -eq 1 ]; then
  python3 baseline/FlashKDA/test_fwd.py --impl custom --module-path build/flash_kda.so \
    --cases fixed_T8192,varlen_8192 --modes bf16,none,fp32 --chunks 16
else
  python3 baseline/FlashKDA/test_fwd.py --impl custom --module-path build/flash_kda.so --chunks 16
fi

echo "=== [4/5] Group-GEMM V9 Correctness (NT / NN / TN) ==="
if [ "$QUICK" -eq 1 ]; then
  python3 baseline/GroupGemm/grouped_gemm_ref.py --impl custom \
    --custom-module src/group_gemm/wrapper.py --layouts NT,NN,TN --check-only \
    --cases gg1,gg10,empty_group,zipf_skew
else
  python3 baseline/GroupGemm/grouped_gemm_ref.py --impl custom \
    --custom-module src/group_gemm/wrapper.py --layouts NT --check-only \
    --cases gg1,gg2,gg3,gg4,gg5,gg6,gg7,gg8,gg9,gg10,gg11,gg12,gg13,gg14,empty_group,zipf_skew
  python3 baseline/GroupGemm/grouped_gemm_ref.py --impl custom \
    --custom-module src/group_gemm/wrapper.py --layouts NN,TN --check-only \
    --cases gg1,gg6,gg7,gg8,gg10,gg11,gg12,gg14,empty_group,zipf_skew
fi

echo "=== [5/5] Flash-Grouped-MoE V2 Correctness ==="
if [ "$QUICK" -eq 1 ]; then
  python3 baseline/Flash-Grouped-MoE/benchmark_flash_grouped_moe.py \
    --moe-case case06 --impl submission --submission src/flash_grouped_moe/submission.py --check-only
else
  python3 baseline/Flash-Grouped-MoE/benchmark_flash_grouped_moe.py \
    --moe-case all --impl submission --submission src/flash_grouped_moe/submission.py --check-only
fi

echo "=== ALL VERIFICATION CHECKS PASSED ==="
