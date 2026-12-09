#!/usr/bin/env bash
# build_ext.sh -- compile src/flash_grouped_moe/{moe_kernels.hip,binding.cpp} straight into
#   <project>/build/flash_grouped_moe_ext.so
# kernels: `hipcc -O3 --offload-arch=gfx936 -fPIC -std=c++17` (device TU);
# binding.cpp: `g++ -O3 -fPIC -std=c++17` (host-only TU, no hipcc);
# linked with `hipcc -shared` against the torch libs Python already loads.
# No rocBLAS / hipBLASLt / MIOpen is linked.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
OUT="$ROOT/build/flash_grouped_moe_ext.so"

DTK_ROOT="${ROCM_PATH:-${HIP_PATH:-/opt/dtk}}"
[ -d "$DTK_ROOT" ] || DTK_ROOT=/opt/rocm
HIPCC="${HIPCC_PATH:-$(command -v hipcc || true)}"
[ -x "$HIPCC" ] || HIPCC="$DTK_ROOT/bin/hipcc"
[ -x "$HIPCC" ] || { echo "hipcc not found (DTK_ROOT=$DTK_ROOT)" >&2; exit 1; }
PYTHON="${PYTHON:-$(command -v python3)}"

TORCH_INFO="$("$PYTHON" -c 'import torch,os; d=os.path.dirname(torch.__file__); print(d+"/include", d+"/include/torch/csrc/api/include", d+"/lib", int(torch._C._GLIBCXX_USE_CXX11_ABI))')"
read -r TORCH_INC TORCH_API_INC TORCH_LIB TORCH_ABI <<< "$TORCH_INFO"
PY_INC="$("$PYTHON" -c 'import sysconfig; print(sysconfig.get_paths()["include"])')"

export ROCM_PATH="$DTK_ROOT"
export HIP_PLATFORM=amd
export HSA_XNACK=0

OBJDIR="$ROOT/build/flash_grouped_moe_obj"
mkdir -p "$OBJDIR"
echo "[build_ext.sh] HIPCC=$HIPCC  TORCH_INC=$TORCH_INC"

# 1) device TU (no torch headers in the gfx936 pass)
"$HIPCC" -O3 --offload-arch=gfx936 -fPIC -std=c++17 \
    -I"$HERE" -I"$ROOT/src" -c "$HERE/moe_kernels.hip" -o "$OBJDIR/moe_kernels.o"

# 2) pybind11 binding: host-only TU -> plain g++
g++ -O3 -fPIC -std=c++17 -Wall -Wextra -Wno-unused-parameter \
    -D__HIP_PLATFORM_AMD__ -D_GLIBCXX_USE_CXX11_ABI=$TORCH_ABI -DTORCH_API_INCLUDE_EXTENSION_H \
    -DTORCH_EXTENSION_NAME=flash_grouped_moe_ext \
    -I"$HERE" -I"$ROOT/src" -I"$TORCH_INC" -I"$TORCH_API_INC" -I"$PY_INC" -isystem "$DTK_ROOT/include" \
    -c "$HERE/binding.cpp" -o "$OBJDIR/binding.o"

# 3) link
"$HIPCC" -shared -fPIC "$OBJDIR/moe_kernels.o" "$OBJDIR/binding.o" \
  -L"$TORCH_LIB" -Wl,-rpath,"$TORCH_LIB" -lc10 -lc10_hip -ltorch_cpu -ltorch_python -o "$OUT"
echo "[build_ext.sh] built $OUT"

BLAS="$(readelf -d "$OUT" | grep NEEDED | grep -iE 'rocblas|hipblas|miopen' || true)"
if [ -n "$BLAS" ]; then
  echo "[build_ext.sh] ERROR: vendor BLAS linkage detected:" >&2
  echo "$BLAS" >&2
  exit 1
fi
echo "[build_ext.sh] no rocBLAS / hipBLASLt / MIOpen linkage"
"$PYTHON" "$ROOT/tools/audit_elf_spill.py" "$OUT"
