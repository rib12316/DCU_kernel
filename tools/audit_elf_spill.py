#!/usr/bin/env python3
"""Audit a compiled gfx936 HIP .so or .o for zero VGPR spill (private_segment_fixed_size == 0)
and print per-kernel VGPR/SGPR/LDS metadata from AMDHSA ELF notes."""
import os
import re
import subprocess
import sys
import tempfile


def audit_file(path: str) -> int:
    if not os.path.isfile(path):
        print(f"ERROR: file not found: {path}", file=sys.stderr)
        return 1

    dtk = os.environ.get("ROCM_PATH", os.environ.get("HIP_PATH", "/opt/dtk"))
    bundler = os.path.join(dtk, "llvm/bin/clang-offload-bundler")
    readelf = os.path.join(dtk, "llvm/bin/llvm-readelf")
    if not os.path.isfile(bundler):
        bundler = "clang-offload-bundler"
    if not os.path.isfile(readelf):
        readelf = "llvm-readelf"

    with tempfile.TemporaryDirectory(prefix="elf_audit_") as td:
        fb = os.path.join(td, "fatbin.bin")
        dev_o = os.path.join(td, "dev.o")
        r = subprocess.run(["objcopy", "--dump-section", f".hip_fatbin={fb}", path],
                           capture_output=True, text=True)
        if r.returncode != 0 or not os.path.isfile(fb) or os.path.getsize(fb) == 0:
            print(f"ERROR: failed to extract .hip_fatbin from {path}: {r.stderr.strip()}", file=sys.stderr)
            return 1
        r = subprocess.run([bundler, "--unbundle", "--type=o", f"--inputs={fb}",
                            "--targets=hipv4-amdgcn-amd-amdhsa--gfx936", f"--outputs={dev_o}"],
                           capture_output=True, text=True)
        if r.returncode != 0 or not os.path.isfile(dev_o):
            print(f"ERROR: failed to unbundle gfx936 device code from {path}: {r.stderr.strip()}", file=sys.stderr)
            return 1
        notes = subprocess.check_output([readelf, "--notes", dev_o], text=True)

    kernels = []
    cur = {}
    for line in notes.splitlines():
        s = line.strip()
        if s.startswith("- .agpr_count:") or s.startswith("- .args:"):
            if cur.get("name"):
                kernels.append(cur)
            cur = {}
        m = re.match(r"^\.?([a-z_]+):\s*(.+)$", s.lstrip("- "))
        if not m:
            continue
        k, v = m.group(1), m.group(2).strip().strip("'\"")
        if k in ("name", "vgpr_count", "sgpr_count", "agpr_count",
                 "private_segment_fixed_size", "group_segment_fixed_size",
                 "max_flat_workgroup_size"):
            cur[k] = v
    if cur.get("name"):
        kernels.append(cur)

    if not kernels:
        print(f"ERROR: no AMDHSA gfx936 kernels parsed from {path}", file=sys.stderr)
        return 1

    failed = 0
    max_vgpr = 0
    for k in kernels:
        name = k.get("name", "?")
        vg = int(k.get("vgpr_count", 0))
        sg = int(k.get("sgpr_count", 0))
        lds = int(k.get("group_segment_fixed_size", 0))
        priv = int(k.get("private_segment_fixed_size", 0))
        mwg = int(k.get("max_flat_workgroup_size", 0))
        max_vgpr = max(max_vgpr, vg)
        short = name if len(name) <= 68 else name[:65] + "..."
        status = "OK" if priv == 0 else "SPILL!"
        if priv != 0:
            failed += 1
        print(f"  [{status:6s}] vg={vg:3d} sg={sg:3d} lds={lds:5d} priv={priv:4d} mwg={mwg:4d}  {short}")

    if failed:
        print(f"FAIL {path}: {failed}/{len(kernels)} kernels have VGPR spill (private_segment_fixed_size > 0)!",
              file=sys.stderr)
        return 1
    print(f"PASS {path}: {len(kernels)}/{len(kernels)} kernels priv=0 (max_vgpr={max_vgpr})")
    return 0


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: audit_elf_spill.py <file.so|file.o> [...]", file=sys.stderr)
        return 2
    rc = 0
    for p in sys.argv[1:]:
        rc |= audit_file(p)
    return rc


if __name__ == "__main__":
    sys.exit(main())
