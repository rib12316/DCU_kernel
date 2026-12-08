import os
import sys
import torch

_BUILD_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "build"))
if _BUILD_DIR not in sys.path:
    sys.path.insert(0, _BUILD_DIR)

import group_gemm_ext


def grouped_gemm_forward(a: torch.Tensor, b: torch.Tensor, group_sizes: torch.Tensor, offs: torch.Tensor, layout: str = "NT") -> torch.Tensor:
    # A [G, N, K] / [G, K, N] tensor whose innermost dim is the other one (e.g. the
    # w.transpose(1, 2) view of a contiguous [G, K, N]) is taken zero-copy by the extension
    # (it flips NT <-> NN itself), so both B flavours of every layout go through here.
    M = a.shape[1] if layout == "TN" else a.shape[0]
    N = b.shape[1] if layout == "NT" else b.shape[2]
    c = torch.empty((M, N), dtype=a.dtype, device=a.device)
    group_gemm_ext.flash_group_gemm_forward(a, b, c, group_sizes, layout)
    return c
