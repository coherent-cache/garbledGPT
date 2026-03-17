import numpy as np

from garbledgpt.fixed_point import FixedPointConfig, _bounds
from garbledgpt.ops.matmul import matmul_fixed
from garbledgpt.ops.gelu import gelu_fixed


def _add_bias(x: np.ndarray, bias: np.ndarray, config: FixedPointConfig) -> np.ndarray:
    """Add bias with saturation."""
    result = x.astype(np.int64) + bias.astype(np.int64)
    min_f, max_f = _bounds(config)
    return np.clip(result, min_f, max_f)


def feedforward_fixed(
    x: np.ndarray,
    w_fc: np.ndarray,
    b_fc: np.ndarray,
    w_proj: np.ndarray,
    b_proj: np.ndarray,
    config: FixedPointConfig,
) -> np.ndarray:
    """Feed-forward MLP block in fixed-point.

    x: (L, D) int64
    w_fc: (D, 4*D) int64 — expansion weight
    b_fc: (4*D,) int64 — expansion bias
    w_proj: (4*D, D) int64 — projection weight
    b_proj: (D,) int64 — projection bias
    Returns: (L, D) int64
    """
    # Expand: (L, D) @ (D, 4D) -> (L, 4D)
    h = matmul_fixed(x, w_fc, config)
    h = _add_bias(h, b_fc, config)

    # GELU activation
    h = gelu_fixed(h, config)

    # Project back: (L, 4D) @ (4D, D) -> (L, D)
    h = matmul_fixed(h, w_proj, config)
    h = _add_bias(h, b_proj, config)

    return h
