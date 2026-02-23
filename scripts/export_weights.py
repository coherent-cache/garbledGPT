#!/usr/bin/env python3

"""Export GPT-2 weights as fixed-point .npy files."""

import argparse
import sys
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PYTHON_DIR = REPO_ROOT / "python"
if str(PYTHON_DIR) not in sys.path:
    sys.path.insert(0, str(PYTHON_DIR))

from garbledgpt.fixed_point import Q16_16, Q8_8
from garbledgpt.weights import load_gpt2_weights, quantize_weights


def _save_quantized(weights: dict[str, np.ndarray], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for name, arr in weights.items():
        path = output_dir / f"{name}.npy"
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, arr)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model-dir",
        default="weights/gpt2",
        help="Local HuggingFace model directory.",
    )
    parser.add_argument(
        "--output-dir",
        default="weights/quantized",
        help="Output root directory for quantized arrays.",
    )
    args = parser.parse_args()

    weights = load_gpt2_weights(args.model_dir)
    q88 = quantize_weights(weights, Q8_8)
    q1616 = quantize_weights(weights, Q16_16)

    out_root = Path(args.output_dir)
    _save_quantized(q88, out_root / "q8_8")
    _save_quantized(q1616, out_root / "q16_16")
    print(f"Exported {len(weights)} tensors to {out_root.resolve()}")


if __name__ == "__main__":
    main()
