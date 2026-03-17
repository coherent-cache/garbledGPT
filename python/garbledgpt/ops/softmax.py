import numpy as np

from garbledgpt.fixed_point import FixedPointConfig, _bounds


def softmax_fixed(x: np.ndarray, config: FixedPointConfig, axis: int = -1) -> np.ndarray:
    """Fixed-point softmax along specified axis.
    Reference implementation: convert to float, compute exact softmax, convert back.
    GC version will use Taylor exp + Newton reciprocal via proj gates.

    x: (...) int64 -> (...) int64
    Output values represent probabilities in fixed-point (0 to 1.0 range).
    """
    x = np.asarray(x, dtype=np.int64)
    scale = 1 << config.frac_bits
    min_f, max_f = _bounds(config)

    # Convert to float
    x_float = x.astype(np.float64) / float(scale)

    # Subtract max for numerical stability
    x_max = np.max(x_float, axis=axis, keepdims=True)
    x_shifted = x_float - x_max

    # Exp and normalize
    exp_x = np.exp(x_shifted)
    sum_exp = np.sum(exp_x, axis=axis, keepdims=True)
    softmax_float = exp_x / sum_exp

    # Convert back to fixed-point
    result_scaled = softmax_float * float(scale)
    result = np.where(
        result_scaled >= 0,
        np.floor(result_scaled + 0.5),
        np.ceil(result_scaled - 0.5),
    ).astype(np.int64)
    return np.clip(result, min_f, max_f)
