from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class FixedPointConfig:
    frac_bits: int
    total_bits: int


Q8_8 = FixedPointConfig(frac_bits=8, total_bits=16)
Q16_16 = FixedPointConfig(frac_bits=16, total_bits=32)


def _bounds(config: FixedPointConfig) -> tuple[int, int]:
    max_fixed = (1 << (config.total_bits - 1)) - 1
    min_fixed = -(1 << (config.total_bits - 1))
    return min_fixed, max_fixed


def _round_half_away_from_zero(x: float) -> int:
    if x >= 0:
        return int(np.floor(x + 0.5))
    return int(np.ceil(x - 0.5))


def _saturate(v: int, config: FixedPointConfig) -> int:
    min_fixed, max_fixed = _bounds(config)
    return min(max(v, min_fixed), max_fixed)


def quantize(value: float, config: FixedPointConfig) -> int:
    scaled = value * float(1 << config.frac_bits)
    return _saturate(_round_half_away_from_zero(scaled), config)


def dequantize(fixed: int, config: FixedPointConfig) -> float:
    return float(fixed) / float(1 << config.frac_bits)


def quantize_array(arr: np.ndarray, config: FixedPointConfig) -> np.ndarray:
    scaled = np.asarray(arr, dtype=np.float64) * float(1 << config.frac_bits)
    rounded = np.where(scaled >= 0.0, np.floor(scaled + 0.5), np.ceil(scaled - 0.5))
    min_fixed, max_fixed = _bounds(config)
    saturated = np.clip(rounded, min_fixed, max_fixed)
    return saturated.astype(np.int64)


def dequantize_array(arr: np.ndarray, config: FixedPointConfig) -> np.ndarray:
    return np.asarray(arr, dtype=np.int64).astype(np.float64) / float(1 << config.frac_bits)


def fixed_mul(a: int, b: int, config: FixedPointConfig) -> int:
    product = int(a) * int(b)
    scale = 1 << config.frac_bits
    if product >= 0:
        rescaled = (product + (scale // 2)) // scale
    else:
        rescaled = -(((-product) + (scale // 2)) // scale)
    return _saturate(int(rescaled), config)


def fixed_add(a: int, b: int, config: FixedPointConfig) -> int:
    summed = int(a) + int(b)
    return _saturate(summed, config)


def fixed_dot(a: np.ndarray, b: np.ndarray, config: FixedPointConfig) -> int:
    av = np.asarray(a, dtype=np.int64)
    bv = np.asarray(b, dtype=np.int64)
    if av.shape != bv.shape:
        raise ValueError(f"Shape mismatch: {av.shape} vs {bv.shape}")

    acc = int(np.dot(av, bv))
    scale = 1 << config.frac_bits
    if acc >= 0:
        rescaled = (acc + (scale // 2)) // scale
    else:
        rescaled = -(((-acc) + (scale // 2)) // scale)
    return _saturate(int(rescaled), config)
