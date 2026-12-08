"""Flash-Grouped-MoE V3 submission (self-developed gfx936 16x32 preshuffle v_mmac kernels, zero vendor BLAS)."""
import importlib.util
import os

_HERE = os.path.dirname(os.path.abspath(__file__))
_SO = os.path.normpath(os.path.join(_HERE, "..", "..", "build", "flash_grouped_moe_ext.so"))

spec = importlib.util.spec_from_file_location("flash_grouped_moe_ext", _SO)
flash_grouped_moe_ext = importlib.util.module_from_spec(spec)
spec.loader.exec_module(flash_grouped_moe_ext)


def preprocess_weights(gate_up_proj, down_proj):
    """Off-timer 16x32 Direct-to-Register MFMA preshuffle (Gate/Up interleaved + Down).

    Attaches packed buffers non-destructively onto the original tensor objects and returns
    the original `(gate_up_proj, down_proj)` references so:
      1. Original weights stay untouched (safe if golden runs after preprocess_weights).
      2. `gu is gate_up` and `dn is down` remain True (compatible with unmodified harness
         cleanup in baseline/Flash-Grouped-MoE/benchmark_flash_grouped_moe.py).
      3. Packed buffers are garbage-collected automatically when original weights are freed.
    """
    gu_p, dn_p, E, I, H = flash_grouped_moe_ext.preshuffle_weights(gate_up_proj, down_proj)
    gate_up_proj._moe_preshuffled = (gu_p, gate_up_proj.data_ptr(), E, I, H)
    down_proj._moe_preshuffled = (dn_p, down_proj.data_ptr(), E, I, H)
    return gate_up_proj, down_proj


def grouped_moe_forward(hidden_states, expert_idx, topk_weights, gate_up, down, inter_dim):
    gu_meta = getattr(gate_up, "_moe_preshuffled", None)
    dn_meta = getattr(down, "_moe_preshuffled", None)
    if (gu_meta is not None and dn_meta is not None
            and gu_meta[1] == gate_up.data_ptr() and dn_meta[1] == down.data_ptr()
            and gu_meta[3] == inter_dim and gu_meta[4] == hidden_states.shape[1]):
        return flash_grouped_moe_ext.grouped_moe_forward_packed(
            hidden_states, expert_idx, topk_weights, gu_meta[0], dn_meta[0], gu_meta[2], inter_dim
        )
    return flash_grouped_moe_ext.grouped_moe_forward(
        hidden_states, expert_idx, topk_weights, gate_up, down, inter_dim
    )
