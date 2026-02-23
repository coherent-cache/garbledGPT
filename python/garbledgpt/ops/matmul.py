import numpy as np

from garbledgpt.fixed_point import FixedPointConfig


def matmul_fixed(a: np.ndarray, b: np.ndarray, config: FixedPointConfig) -> np.ndarray:
    """Fixed-point matrix multiply with deferred rescaling.
    a: (M, K) int64, b: (K, N) int64 -> (M, N) int64.
    """
    av = np.asarray(a, dtype=np.int64)
    bv = np.asarray(b, dtype=np.int64)

    if av.ndim != 2 or bv.ndim != 2:
        raise ValueError(f"Inputs must be 2D: got {av.ndim}D and {bv.ndim}D")
    if av.shape[1] != bv.shape[0]:
        raise ValueError(f"Shape mismatch: {av.shape} and {bv.shape}")

    m, k = av.shape
    _, n = bv.shape
    out = np.zeros((m, n), dtype=np.int64)

    scale = 1 << config.frac_bits
    min_fixed = -(1 << (config.total_bits - 1))
    max_fixed = (1 << (config.total_bits - 1)) - 1

    for i in range(m):
        for j in range(n):
            acc = int(np.dot(av[i, :], bv[:, j]))
            if acc >= 0:
                rescaled = (acc + (scale // 2)) // scale
            else:
                rescaled = -(((-acc) + (scale // 2)) // scale)
            out[i, j] = min(max(rescaled, min_fixed), max_fixed)

    return out
