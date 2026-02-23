#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from garbledgpt.fixed_point import (
    Q8_8,
    Q16_16,
    FixedPointConfig,
    _bounds,
    dequantize_array,
    fixed_mul,
    quantize_array,
)
from garbledgpt.weights import load_gpt2_weights


def _cpu_name() -> str:
    return platform.processor().strip() or platform.machine()


def _error_metrics(reference: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    err = observed - reference
    return {
        "err_max_abs": float(np.max(np.abs(err))),
        "err_mean_abs": float(np.mean(np.abs(err))),
        "err_rmse": float(np.sqrt(np.mean(err**2))),
    }


def _quantization_section(weights: dict[str, np.ndarray]) -> dict:
    per_tensor: list[dict] = []

    def one_precision(name: str, cfg: FixedPointConfig, arr: np.ndarray) -> dict:
        q = quantize_array(arr, cfg)
        dq = dequantize_array(q, cfg).astype(np.float32)
        min_fixed, max_fixed = _bounds(cfg)
        saturation = int(np.count_nonzero((q == min_fixed) | (q == max_fixed)))
        scale = float(1 << cfg.frac_bits)
        min_float = min_fixed / scale
        max_float = max_fixed / scale
        in_range = (arr >= min_float) & (arr <= max_float)
        return {
            "precision": name,
            **_error_metrics(arr, dq),
            "saturation_count": saturation,
            "in_range_pct": float(np.mean(in_range) * 100.0),
        }

    for tensor_name, arr in sorted(weights.items()):
        arr32 = arr.astype(np.float32, copy=False)
        per_tensor.append(
            {
                "tensor": tensor_name,
                "shape": list(arr32.shape),
                "q8_8": one_precision("Q8.8", Q8_8, arr32),
                "q16_16": one_precision("Q16.16", Q16_16, arr32),
            }
        )

    def summarize(precision_key: str) -> dict:
        max_abs = [t[precision_key]["err_max_abs"] for t in per_tensor]
        rmse = [t[precision_key]["err_rmse"] for t in per_tensor]
        sat = [t[precision_key]["saturation_count"] for t in per_tensor]
        in_range = [t[precision_key]["in_range_pct"] for t in per_tensor]
        return {
            "max_err_max_abs": float(max(max_abs)),
            "mean_err_rmse": float(np.mean(rmse)),
            "total_saturation_count": int(sum(sat)),
            "mean_in_range_pct": float(np.mean(in_range)),
        }

    return {
        "per_tensor": per_tensor,
        "summary": {
            "q8_8": summarize("q8_8"),
            "q16_16": summarize("q16_16"),
        },
    }


def _distribution_section(weights: dict[str, np.ndarray]) -> dict:
    per_tensor: list[dict] = []
    all_values: list[np.ndarray] = []

    for tensor_name, arr in sorted(weights.items()):
        arr32 = arr.astype(np.float32, copy=False)
        flat = arr32.reshape(-1)
        all_values.append(flat)
        per_tensor.append(
            {
                "tensor": tensor_name,
                "shape": list(arr32.shape),
                "min": float(np.min(flat)),
                "max": float(np.max(flat)),
                "mean": float(np.mean(flat)),
                "std": float(np.std(flat)),
                "p01": float(np.percentile(flat, 1)),
                "p05": float(np.percentile(flat, 5)),
                "p25": float(np.percentile(flat, 25)),
                "p50": float(np.percentile(flat, 50)),
                "p75": float(np.percentile(flat, 75)),
                "p95": float(np.percentile(flat, 95)),
                "p99": float(np.percentile(flat, 99)),
            }
        )

    cat = np.concatenate(all_values)
    overall = {
        "min": float(np.min(cat)),
        "max": float(np.max(cat)),
        "mean": float(np.mean(cat)),
        "std": float(np.std(cat)),
    }
    return {"per_tensor": per_tensor, "overall": overall}


def _timed_ms(fn, iterations: int = 10) -> tuple[float, float]:
    samples: list[float] = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        samples.append((time.perf_counter() - start) * 1000.0)
    return float(statistics.median(samples)), float(min(samples))


def _elemwise_timing_section(seed: int) -> dict:
    rng = np.random.default_rng(seed)
    quant_results: list[dict] = []

    for size in [768, 3072, 50257]:
        arr = rng.uniform(-2.0, 2.0, size=size).astype(np.float32)
        _ = quantize_array(arr, Q8_8)
        q_med, q_min = _timed_ms(lambda: quantize_array(arr, Q8_8), iterations=10)

        _ = arr * np.float32(1.0)
        f_med, f_min = _timed_ms(lambda: arr * np.float32(1.0), iterations=10)

        quant_results.append(
            {
                "size": size,
                "fixedpoint_quantize_median_ms": q_med,
                "fixedpoint_quantize_min_ms": q_min,
                "numpy_float32_median_ms": f_med,
                "numpy_float32_min_ms": f_min,
                "overhead_ratio": float(q_med / f_med) if f_med > 0 else float("inf"),
            }
        )

    size = 768
    a = quantize_array(rng.uniform(-2.0, 2.0, size=size), Q8_8)
    b = quantize_array(rng.uniform(-2.0, 2.0, size=size), Q8_8)
    af = dequantize_array(a, Q8_8).astype(np.float32)
    bf = dequantize_array(b, Q8_8).astype(np.float32)

    def fixed_mul_vec() -> np.ndarray:
        return np.fromiter((fixed_mul(int(x), int(y), Q8_8) for x, y in zip(a, b)), dtype=np.int64, count=size)

    _ = fixed_mul_vec()
    mul_med, mul_min = _timed_ms(fixed_mul_vec, iterations=10)

    _ = af * bf
    mulf_med, mulf_min = _timed_ms(lambda: af * bf, iterations=10)

    def fixed_add_vec() -> np.ndarray:
        min_fixed, max_fixed = _bounds(Q8_8)
        return np.clip(a + b, min_fixed, max_fixed).astype(np.int64)

    _ = fixed_add_vec()
    add_med, add_min = _timed_ms(fixed_add_vec, iterations=10)

    _ = af + bf
    addf_med, addf_min = _timed_ms(lambda: af + bf, iterations=10)

    return {
        "quantize_array": quant_results,
        "fixed_mul_size_768": {
            "fixedpoint_median_ms": mul_med,
            "fixedpoint_min_ms": mul_min,
            "numpy_float32_median_ms": mulf_med,
            "numpy_float32_min_ms": mulf_min,
            "overhead_ratio": float(mul_med / mulf_med) if mulf_med > 0 else float("inf"),
        },
        "fixed_add_size_768": {
            "fixedpoint_median_ms": add_med,
            "fixedpoint_min_ms": add_min,
            "numpy_float32_median_ms": addf_med,
            "numpy_float32_min_ms": addf_min,
            "overhead_ratio": float(add_med / addf_med) if addf_med > 0 else float("inf"),
        },
    }


def run(model_dir: str, seed: int) -> dict:
    weights = load_gpt2_weights(model_dir)
    return {
        "phase": 0,
        "operation": "quantization_analysis",
        "seed": seed,
        "quantization_accuracy": _quantization_section(weights),
        "weight_distribution": _distribution_section(weights),
        "elementwise_timing": _elemwise_timing_section(seed),
        "system": {
            "cpu": _cpu_name(),
            "python_version": platform.python_version(),
            "numpy_version": np.__version__,
        },
        "timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
    }


def _print_summary(report: dict) -> None:
    summary = report["quantization_accuracy"]["summary"]
    overall = report["weight_distribution"]["overall"]
    print("Quantization summary")
    print(
        f"Q8.8 mean RMSE={summary['q8_8']['mean_err_rmse']:.6f}, "
        f"sat={summary['q8_8']['total_saturation_count']}, "
        f"in-range={summary['q8_8']['mean_in_range_pct']:.2f}%"
    )
    print(
        f"Q16.16 mean RMSE={summary['q16_16']['mean_err_rmse']:.6f}, "
        f"sat={summary['q16_16']['total_saturation_count']}, "
        f"in-range={summary['q16_16']['mean_in_range_pct']:.2f}%"
    )
    print(
        f"Overall weights: min={overall['min']:.6f}, max={overall['max']:.6f}, "
        f"mean={overall['mean']:.6f}, std={overall['std']:.6f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 0 quantization and distribution benchmarks")
    parser.add_argument("--model-dir", default="../weights/gpt2")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    report = run(model_dir=args.model_dir, seed=args.seed)
    _print_summary(report)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
