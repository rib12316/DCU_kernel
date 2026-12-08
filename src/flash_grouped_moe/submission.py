"""Flash-Grouped-MoE submission (self-developed gfx936 v_mmac kernels, zero vendor BLAS)."""
import importlib.util
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.normpath(os.path.join(_HERE, "..", "..", "build", "flash_grouped_moe_ext.so"))

spec = importlib.util.spec_from_file_location("flash_grouped_moe_ext", _SO)
flash_grouped_moe_ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flash_grouped_moe_ext)


def preprocess_weights(gate_up_proj, down_proj):
    """Zero-copy view of [E, 2I, H] / [E, H, I] (4-D [G, P, ...] flattened); never modifies input."""
    if gate_up_proj.dim() == 4:
        gate_up_proj = gate_up_proj.view(gate_up_proj.shape[0] * gate_up_proj.shape[1],
                                         gate_up_proj.shape[2], gate_up_proj.shape[3])
    if down_proj.dim() == 4:
        down_proj = down_proj.view(down_proj.shape[0] * down_proj.shape[1],
                                   down_proj.shape[2], down_proj.shape[3])
    if not gate_up_proj.is_contiguous():
        gate_up_proj = gate_up_proj.contiguous()
    if not down_proj.is_contiguous():
        down_proj = down_proj.contiguous()
    return gate_up_proj, down_proj


def grouped_moe_forward(hidden_states, expert_idx, topk_weights, gate_up, down, inter_dim):
    return flash_grouped_moe_ext.grouped_moe_forward(hidden_states, expert_idx, topk_weights, gate_up, down,
                                                     inter_dim)
