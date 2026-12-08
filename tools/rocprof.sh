#!/usr/bin/env bash
# tools/rocprof.sh -- thin wrapper around /opt/dtk/rocprofiler/bin/rocprof.
#
# DTK 26.04's rocprof hardcodes /opt/dtk-26.04/bin/rocminfo in its post-processing
# step (libexec/rocprofiler/tblextr.py), but this image installs DTK at /opt/dtk,
# so collection succeeds and then the CSV conversion aborts with
#   "Could not run command: /opt/dtk-26.04/bin/rocminfo" / "Profiling data corrupted".
# The raw counters are already on disk at that point, so this wrapper re-runs the
# conversion with tools/rocprof_patch/tblextr.py (identical except that it calls
# `rocminfo` from PATH). Nothing under /opt is modified.
#
#   tools/rocprof.sh [--stats] -i metrics.txt -d <dir> -o <dir>/name.csv <app> [args...]
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
DTK_ROOT="${ROCM_PATH:-/opt/dtk}"
ROCPROF="$DTK_ROOT/rocprofiler/bin/rocprof"
export PATH="$DTK_ROOT/bin:$DTK_ROOT/rocprofiler/bin:$PATH"
export HSA_XNACK=0

if [ "$1" = "--stats" ]; then STATS=1; shift; fi
IN=""; OUT=""; DIR=""; APP=()
while [ $# -gt 0 ]; do
  case "$1" in
    -i) IN="$2"; shift 2 ;;
    -o) OUT="$2"; shift 2 ;;
    -d) DIR="$2"; shift 2 ;;
    *) APP=("$@"); break ;;
  esac
done
[ -n "$OUT" ] || { echo "usage: rocprof.sh [--stats] -i metrics.txt -d <dir> -o <out.csv> <app>" >&2; exit 2; }
mkdir -p "$DIR"
"$ROCPROF" ${STATS:+--stats} ${IN:+-i "$IN"} -d "$DIR" -o "$OUT" "${APP[@]}"
rc=$?
[ -f "$OUT" ] && exit $rc

# rocprof aborted before writing the CSV: finish the conversion ourselves.
ABS_OUT="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$OUT")"
ABS_DIR="$(python3 -c 'import os,sys; print(os.path.abspath(sys.argv[1]))' "$DIR")"
RES=$(ls -t "$ABS_DIR"/rpl_data_*/input*_results_*/results.txt 2>/dev/null | head -1)
[ -n "$RES" ] || { echo "[rocprof.sh] no results.txt produced" >&2; exit 1; }
arg="$ABS_OUT"; [ -n "$STATS" ] && arg="${ABS_OUT%.csv}.db"
( cd "$ROOT/tools/rocprof_patch" && python3 tblextr.py "$arg" "$RES" ) || exit 1
[ -n "$STATS" ] && [ ! -f "${ABS_OUT%.csv}.stats.csv" ] && exit 1
exit 0
