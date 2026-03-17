import numpy as np

from garbledgpt.fixed_point import FixedPointConfig, _bounds, quantize


def gelu_fixed(x: np.ndarray, config: FixedPointConfig) -> np.ndarray:
    """Fixed-point GELU approximation using tanh approximation.
    GELU(x) = 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))

    For fixed-point, we use the simpler piecewise linear + polynomial approach:
    - x < -3: 0
    - x > 3: x
    - -3 <= x <= 3: polynomial approximation

    Reference implementation converts to float for exact GELU, then back to fixed-point.
    GC version will use piecewise polynomial via proj gates.

    x: (...) int64 -> (...) int64
    """
    x = np.asarray(x, dtype=np.int64)
    min_f, max_f = _bounds(config)
    scale = 1 << config.frac_bits

    # Convert to float, apply exact GELU, convert back
    x_float = x.astype(np.float64) / float(scale)

    # Exact GELU: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
    sqrt_2_over_pi = np.sqrt(2.0 / np.pi)
    gelu_float = 0.5 * x_float * (1.0 + np.tanh(sqrt_2_over_pi * (x_float + 0.044715 * x_float**3)))

    # Convert back to fixed-point with round-half-away-from-zero
    result_scaled = gelu_float * float(scale)
    result = np.where(
        result_scaled >= 0,
        np.floor(result_scaled + 0.5),
        np.ceil(result_scaled - 0.5),
    ).astype(np.int64)
    return np.clip(result, min_f, max_f)
