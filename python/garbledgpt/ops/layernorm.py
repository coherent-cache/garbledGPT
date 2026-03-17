import numpy as np

from garbledgpt.fixed_point import FixedPointConfig, _bounds, quantize, dequantize


def _rescale_and_saturate(acc: np.ndarray, config: FixedPointConfig) -> np.ndarray:
    """Rescale int64 products (double precision) back to fixed-point with saturation."""
    scale = 1 << config.frac_bits
    result = np.where(
        acc >= 0,
        (acc + scale // 2) // scale,
        -(((-acc) + scale // 2) // scale),
    )
    min_f, max_f = _bounds(config)
    return np.clip(result, min_f, max_f)


def layernorm_fixed(
    x: np.ndarray,
    gamma: np.ndarray,
    beta: np.ndarray,
    config: FixedPointConfig,
    eps: float = 1e-5,
) -> np.ndarray:
    """Fixed-point LayerNorm over last dimension.
    x: (..., D) int64, gamma: (D,) int64, beta: (D,) int64.
    Returns: (..., D) int64.

    Strategy: compute mean/var in int64, convert to float for rsqrt
    (the GC version will use a lookup table), then apply affine in fixed-point.
    """
    x = np.asarray(x, dtype=np.int64)
    gamma = np.asarray(gamma, dtype=np.int64)
    beta = np.asarray(beta, dtype=np.int64)
    D = x.shape[-1]

    # Mean: sum along last axis, then divide by D
    # Work in fixed-point: mean has same scale as x
    x_sum = x.sum(axis=-1, keepdims=True)  # int64
    # Round-half-away-from-zero division by D
    mean = np.where(
        x_sum >= 0,
        (x_sum + D // 2) // D,
        -(((-x_sum) + D // 2) // D),
    )

    # Centered values
    centered = x - mean  # same scale as x

    # Variance: mean of centered^2
    # centered^2 is double-precision (needs rescale)
    sq = centered.astype(np.int64) * centered.astype(np.int64)
    sq_rescaled = _rescale_and_saturate(sq, config)
    var_sum = sq_rescaled.sum(axis=-1, keepdims=True)
    var = np.where(
        var_sum >= 0,
        (var_sum + D // 2) // D,
        -(((-var_sum) + D // 2) // D),
    )

    # rsqrt(var + eps): convert to float, compute, convert back
    # This is the reference implementation. GC version will use lookup table.
    var_float = var.astype(np.float64) / float(1 << config.frac_bits)
    rsqrt_float = 1.0 / np.sqrt(var_float + eps)
    scale_factor = np.round(rsqrt_float * (1 << config.frac_bits)).astype(np.int64)
    min_f, max_f = _bounds(config)
    scale_factor = np.clip(scale_factor, min_f, max_f)

    # Normalize: centered * rsqrt (fixed-point multiply, needs rescale)
    normalized = centered.astype(np.int64) * scale_factor
    normalized = _rescale_and_saturate(normalized, config)

    # Affine: gamma * normalized + beta
    scaled = normalized.astype(np.int64) * gamma.astype(np.int64)
    scaled = _rescale_and_saturate(scaled, config)

    result = scaled + beta.astype(np.int64)
    return np.clip(result, min_f, max_f)
