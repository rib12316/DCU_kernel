#!/usr/bin/env bash
# build.sh -- one-click configure + build of all C++/HIP tests and PyTorch extensions for gfx936.
#   ./build.sh            build CMake standalone tools + all 3 operator extensions + compliance check
#   ./build.sh reconfigure wipe build/ and do a clean full rebuild
#   ./build.sh test       full build, then run build/test_mma_smoke on the DCU
# Build dir is always <project>/build -- never under "/".
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD="$ROOT/build"
MODE="${1:-build}"

# --- DTK auto-detect -------------------------------------------------------
DTK_ROOT="${ROCM_PATH:-${HIP_PATH:-/opt/dtk}}"
[ -d "$DTK_ROOT" ] || DTK_ROOT=/opt/rocm
HIPCC="${HIPCC_PATH:-$(command -v hipcc || true)}"
[ -x "$HIPCC" ] || HIPCC="$DTK_ROOT/bin/hipcc"
[ -x "$HIPCC" ] || { echo "hipcc not found (DTK_ROOT=$DTK_ROOT)" >&2; exit 1; }
# CMake refuses the hipcc wrapper; drive the clang it wraps instead.
CLANG="${HIP_CLANG_PATH:-$DTK_ROOT/llvm/bin/clang++}"
[ -x "$CLANG" ] || CLANG="$(ls "$DTK_ROOT"/llvm/bin/clang++ "$DTK_ROOT"/bin/clang++ 2>/dev/null | head -1)"
[ -x "$CLANG" ] || { echo "clang++ not found under DTK_ROOT=$DTK_ROOT" >&2; exit 1; }
export ROCM_PATH="$DTK_ROOT"
export HIP_PLATFORM=amd
export PATH="$DTK_ROOT/bin:$DTK_ROOT/rocprofiler/bin:$PATH"
export HIPCC_COMPILE_VERBOSE_APPEND="-O2"
export HSA_XNACK=0

# --- Python / PyTorch ------------------------------------------------------
PYTHON="${PYTHON:-$(command -v python3)}"
[ -x "$PYTHON" ] || { echo "python3 not found" >&2; exit 1; }
TORCH_INC="$($PYTHON -c 'import torch,os; d=os.path.dirname(torch.__file__); print(d+"/include", d+"/include/torch/csrc/api/include")')"
TORCH_LIB="$($PYTHON -c 'import torch,os; print(os.path.join(os.path.dirname(torch.__file__),"lib"))')"
echo "[build.sh] DTK_ROOT=$DTK_ROOT"
echo "[build.sh] HIPCC    =$HIPCC"
echo "[build.sh] CLANG++  =$CLANG"
echo "[build.sh] PYTHON   =$PYTHON"
echo "[build.sh] TORCH_LIB=$TORCH_LIB"

# --- Configure & build CMake standalone HIP tools --------------------------
if [ "$MODE" = "reconfigure" ]; then rm -rf "$BUILD"; fi
case "$BUILD" in "$ROOT"/*) ;; *) echo "refusing build dir $BUILD" >&2; exit 1;; esac
mkdir -p "$BUILD"
if [ ! -f "$BUILD/CMakeCache.txt" ]; then
  cmake -S "$ROOT" -B "$BUILD" -G Ninja \
        -DCMAKE_HIP_COMPILER="$CLANG" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_HIP_ARCHITECTURES=gfx936 -DDTK_ROOT="$DTK_ROOT" \
        -DPython3_EXECUTABLE="$PYTHON" \
        -DTORCH_INCLUDE_DIRS="$TORCH_INC" -DTORCH_LIB_DIR="$TORCH_LIB"
fi
cmake --build "$BUILD" -j"$(nproc)"

# --- Build all 3 PyTorch C++/HIP operator extensions -----------------------
echo "[build.sh] === Building Group-GEMM extension (build/group_gemm_ext.so) ==="
bash "$ROOT/src/group_gemm/build_ext.sh"

echo "[build.sh] === Building Flash-Grouped-MoE extension (build/flash_grouped_moe_ext.so) ==="
bash "$ROOT/src/flash_grouped_moe/build_ext.sh"

echo "[build.sh] === Building Flash-KDA extension (build/flash_kda.so) ==="
bash "$ROOT/src/flash_kda/build_ext.sh"

# --- Compliance audit: zero vendor BLAS linkage ----------------------------
echo "[build.sh] === Running zero-vendor-BLAS ELF compliance check ==="
for so in "$BUILD/group_gemm_ext.so" "$BUILD/flash_grouped_moe_ext.so" "$BUILD/flash_kda.so"; do
  [ -f "$so" ] || { echo "[build.sh] ERROR: missing $so" >&2; exit 1; }
  BAD="$(readelf -d "$so" | grep NEEDED | grep -iE 'rocblas|hipblas|miopen' || true)"
  if [ -n "$BAD" ]; then
    echo "[build.sh] ERROR: forbidden vendor library linked in $so:" >&2
    echo "$BAD" >&2
    exit 1
  fi
  echo "[build.sh] PASS clean ELF: $(basename "$so")"
done

if [ "$MODE" = "test" ]; then
  echo "[build.sh] === Running build/test_mma_smoke ==="
  "$BUILD/test_mma_smoke"
fi
echo "[build.sh] ALL TARGETS BUILT SUCCESSFULLY"
