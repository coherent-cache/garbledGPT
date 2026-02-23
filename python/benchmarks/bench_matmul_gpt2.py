#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
PYTHON_ROOT = REPO_ROOT / "python"
if str(PYTHON_ROOT) not in sys.path:
    sys.path.insert(0, str(PYTHON_ROOT))

from garbledgpt.fixed_point import Q8_8, Q16_16, FixedPointConfig, dequantize_array, quantize_array
from garbledgpt.ops.matmul import matmul_fixed
from garbledgpt.weights import load_gpt2_weights


def _cpu_name() -> str:
    return platform.processor().strip() or platform.machine()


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


def _precision_map(flag: str) -> list[tuple[str, FixedPointConfig]]:
    if flag == "both":
        return [("Q8.8", Q8_8), ("Q16.16", Q16_16)]
    if flag == "q8.8":
        return [("Q8.8", Q8_8)]
    return [("Q16.16", Q16_16)]


def _linear_layers(weights: dict[str, np.ndarray]) -> list[tuple[str, np.ndarray]]:
    layers: list[tuple[str, np.ndarray]] = []
    for name, arr in sorted(weights.items()):
        if arr.ndim == 2 and name.endswith(".w") and not name.startswith("embed."):
            layers.append((name, arr.astype(np.float32, copy=False)))
    return layers


def run(model_dir: str, precision: str, seed: int) -> list[dict]:
    weights = load_gpt2_weights(model_dir)
    layers = _linear_layers(weights)
    results: list[dict] = []

    for p_name, p_cfg in _precision_map(precision):
        for idx, (layer_name, w) in enumerate(layers):
            k, n = w.shape
            rng = np.random.default_rng(seed + idx)
            x = rng.uniform(-2.0, 2.0, size=(1, k)).astype(np.float32)

            xq = quantize_array(x, p_cfg)
            wq = quantize_array(w, p_cfg)

            y_fixed = matmul_fixed(xq, wq, p_cfg)
            y_deq = dequantize_array(y_fixed, p_cfg).astype(np.float32)
            y_ref = x @ w

            results.append(
                {
                    "phase": 1,
                    "operation": "matmul_gpt2",
                    "layer": layer_name,
                    "dimensions": {"M": 1, "K": int(k), "N": int(n)},
                    "precision": p_name,
                    "seed": seed,
                    "accuracy": _accuracy_metrics(y_ref, y_deq),
                    "system": {
                        "cpu": _cpu_name(),
                        "python_version": platform.python_version(),
                        "numpy_version": np.__version__,
                    },
                    "timestamp": datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
                }
            )

    return results


def _print_summary(results: list[dict]) -> None:
    print("Layer                          Precision  MaxAbsErr  RMSE")
    print("----------------------------------------------------------")
    for item in results:
        print(
            f"{item['layer']:<30} {item['precision']:<9} "
            f"{item['accuracy']['max_abs_error']:>9.6f}  {item['accuracy']['rmse']:.6f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark fixed-point matmul accuracy using GPT-2 weights")
    parser.add_argument("--model-dir", default="../weights/gpt2")
    parser.add_argument("--precision", choices=["q8.8", "q16.16", "both"], default="both")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    results = run(model_dir=args.model_dir, precision=args.precision, seed=args.seed)
    _print_summary(results)

    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
