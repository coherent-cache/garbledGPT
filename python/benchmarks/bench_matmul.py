#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import platform
import statistics
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from garbledgpt.fixed_point import Q8_8, Q16_16, FixedPointConfig, dequantize_array, quantize_array
from garbledgpt.ops.matmul import matmul_fixed

DEFAULT_DIMS: list[tuple[int, int, int]] = [
    (1, 768, 768),
    (1, 768, 2304),
    (1, 768, 3072),
    (1, 3072, 768),
]


@dataclass(frozen=True)
class PrecisionSpec:
    name: str
    config: FixedPointConfig


PRECISIONS: dict[str, PrecisionSpec] = {
    "q8.8": PrecisionSpec(name="Q8.8", config=Q8_8),
    "q16.16": PrecisionSpec(name="Q16.16", config=Q16_16),
}


def _parse_dims(dims_args: list[str] | None) -> list[tuple[int, int, int]]:
    if not dims_args:
        return list(DEFAULT_DIMS)

    dims: list[tuple[int, int, int]] = []
    for raw in dims_args:
        parts = raw.split(",")
        if len(parts) != 3:
            raise ValueError(f"Invalid --dims '{raw}', expected M,K,N")
        m, k, n = (int(p.strip()) for p in parts)
        if m <= 0 or k <= 0 or n <= 0:
            raise ValueError(f"Dimensions must be > 0, got {raw}")
        dims.append((m, k, n))
    return dims


def _select_precisions(flag: str) -> list[PrecisionSpec]:
    if flag == "both":
        return [PRECISIONS["q8.8"], PRECISIONS["q16.16"]]
    return [PRECISIONS[flag]]


def _rng_for_dims(seed: int, m: int, k: int, n: int) -> np.random.Generator:
    mixed_seed = int(seed) ^ (m * 73856093) ^ (k * 19349663) ^ (n * 83492791)
    return np.random.default_rng(mixed_seed & 0xFFFF_FFFF)


def _timed_ms(fn, iterations: int) -> tuple[float, float]:
    samples_ms: list[float] = []
    for _ in range(iterations):
        start = time.perf_counter()
        fn()
        elapsed_ms = (time.perf_counter() - start) * 1000.0
        samples_ms.append(elapsed_ms)
    return float(statistics.median(samples_ms)), float(min(samples_ms))


def _accuracy_metrics(reference: np.ndarray, observed: np.ndarray) -> dict[str, float]:
    err = np.abs(observed - reference)
    rel_mask = np.abs(reference) >= 1e-6
    if np.any(rel_mask):
        max_rel = float(np.max(np.abs((observed[rel_mask] - reference[rel_mask]) / reference[rel_mask])))
    else:
        max_rel = 0.0

    return {
        "max_abs_error": float(np.max(err)),
        "mean_abs_error": float(np.mean(err)),
        "max_rel_error": max_rel,
        "rmse": float(np.sqrt(np.mean((observed - reference) ** 2))),
    }


def _cpu_name() -> str:
    cpu = platform.processor().strip()
    if cpu:
        return cpu
    return platform.machine()


def run_benchmarks(
    dims: list[tuple[int, int, int]],
    precisions: list[PrecisionSpec],
    iterations: int,
    seed: int,
) -> list[dict]:
    results: list[dict] = []

    for (m, k, n) in dims:
        rng = _rng_for_dims(seed, m, k, n)
        a = rng.uniform(-2.0, 2.0, size=(m, k)).astype(np.float32)
        b = rng.uniform(-2.0, 2.0, size=(k, n)).astype(np.float32)

        float_warmup = a @ b
        del float_warmup

        numpy_f32_median, numpy_f32_min = _timed_ms(lambda: a @ b, iterations=iterations)

        reference = a @ b

        for spec in precisions:
            aq = quantize_array(a, spec.config)
            bq = quantize_array(b, spec.config)

            fixed_warmup = matmul_fixed(aq, bq, spec.config)
            del fixed_warmup

            fixed_median, fixed_min = _timed_ms(lambda: matmul_fixed(aq, bq, spec.config), iterations=iterations)
            fixed_out = matmul_fixed(aq, bq, spec.config)
            fixed_deq = dequantize_array(fixed_out, spec.config).astype(np.float32)

            timing = {
                "numpy_float32_median": numpy_f32_median,
                "numpy_float32_min": numpy_f32_min,
                "numpy_fixedpoint_median": fixed_median,
                "numpy_fixedpoint_min": fixed_min,
                "overhead_ratio": float(fixed_median / numpy_f32_median) if numpy_f32_median > 0 else float("inf"),
            }

            result = {
                "phase": 1,
                "operation": "matmul",
                "dimensions": {"M": m, "K": k, "N": n},
                "precision": spec.name,
                "seed": seed,
                "iterations": iterations,
                "timing_ms": timing,
                "accuracy": _accuracy_metrics(reference.astype(np.float32), fixed_deq),
                "system": {
                    "cpu": _cpu_name(),
                    "python_version": platform.python_version(),
                    "numpy_version": np.__version__,
                },
                "timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
            }
            results.append(result)

    return results


def _print_table(results: list[dict]) -> None:
    print(
        "Dimension      Precision  NumPy f32 (med)  NumPy fixed (med)  Overhead  RMSE\n"
        "----------------------------------------------------------------------------"
    )
    for item in results:
        dims = item["dimensions"]
        timing = item["timing_ms"]
        acc = item["accuracy"]
        dim_text = f"({dims['M']},{dims['K']},{dims['N']})"
        print(
            f"{dim_text:<14} {item['precision']:<9} "
            f"{timing['numpy_float32_median']:>15.3f}  "
            f"{timing['numpy_fixedpoint_median']:>17.3f}  "
            f"{timing['overhead_ratio']:>8.2f}x  "
            f"{acc['rmse']:.6f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark fixed-point matmul timing and accuracy")
    parser.add_argument("--dims", action="append", help="Matrix dimensions M,K,N. Repeatable.")
    parser.add_argument("--precision", choices=["q8.8", "q16.16", "both"], default="both")
    parser.add_argument("--iterations", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    if args.iterations <= 0:
        raise SystemExit("--iterations must be > 0")

    dims = _parse_dims(args.dims)
    precisions = _select_precisions(args.precision)
    results = run_benchmarks(dims=dims, precisions=precisions, iterations=args.iterations, seed=args.seed)

    _print_table(results)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
