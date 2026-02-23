from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from garbledgpt.fixed_point import Q8_8, Q16_16, dequantize_array
from garbledgpt.weights import load_gpt2_weights


@pytest.mark.skipif(
    not (Path(__file__).resolve().parents[2] / "weights" / "gpt2" / "model.safetensors").exists(),
    reason="Local GPT-2 weights are required",
)
def test_export_weights_round_trip(tmp_path: Path):
    pytest.importorskip("transformers")
    pytest.importorskip("torch")

    root = Path(__file__).resolve().parents[2]
    model_dir = root / "weights" / "gpt2"
    out_dir = tmp_path / "quantized"

    cmd = [
        sys.executable,
        str(root / "scripts" / "export_weights.py"),
        "--model-dir",
        str(model_dir),
        "--output-dir",
        str(out_dir),
    ]
    subprocess.run(cmd, check=True, cwd=str(root))

    originals = load_gpt2_weights(str(model_dir))

    q8_files = sorted((out_dir / "q8_8").glob("*.npy"))
    q16_files = sorted((out_dir / "q16_16").glob("*.npy"))
    assert len(q8_files) == len(originals)
    assert len(q16_files) == len(originals)

    for name, original in originals.items():
        q8_path = out_dir / "q8_8" / f"{name}.npy"
        q16_path = out_dir / "q16_16" / f"{name}.npy"
        assert q8_path.exists()
        assert q16_path.exists()

        q8 = np.load(q8_path)
        q16 = np.load(q16_path)

        assert q8.shape == original.shape
        assert q16.shape == original.shape

        dq8 = dequantize_array(q8, Q8_8).astype(np.float32)
        dq16 = dequantize_array(q16, Q16_16).astype(np.float32)

        rmse8 = float(np.sqrt(np.mean((dq8 - original.astype(np.float32)) ** 2)))
        rmse16 = float(np.sqrt(np.mean((dq16 - original.astype(np.float32)) ** 2)))

        assert rmse8 <= 0.05
        assert rmse16 <= 0.005
