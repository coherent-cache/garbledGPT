from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path


def _run_bench(output: Path) -> list[dict]:
    root = Path(__file__).resolve().parents[2]
    script = root / "python" / "benchmarks" / "bench_matmul.py"
    cmd = [
        sys.executable,
        str(script),
        "--dims",
        "2,3,4",
        "--precision",
        "both",
        "--iterations",
        "2",
        "--seed",
        "42",
        "--output",
        str(output),
    ]
    subprocess.run(cmd, check=True, cwd=str(root / "python"))
    return json.loads(output.read_text(encoding="utf-8"))


def test_bench_matmul_runs_and_emits_schema(tmp_path: Path):
    out = tmp_path / "bench.json"
    data = _run_bench(out)

    assert isinstance(data, list)
    assert len(data) == 2

    for item in data:
        assert item["phase"] == 1
        assert item["operation"] == "matmul"
        assert item["dimensions"] == {"M": 2, "K": 3, "N": 4}
        assert item["precision"] in {"Q8.8", "Q16.16"}
        assert item["seed"] == 42
        assert item["iterations"] == 2
        assert "timing_ms" in item
        assert "accuracy" in item


def test_bench_matmul_reproducible_accuracy(tmp_path: Path):
    out1 = tmp_path / "bench1.json"
    out2 = tmp_path / "bench2.json"
    d1 = _run_bench(out1)
    d2 = _run_bench(out2)

    by_prec_1 = {x["precision"]: x for x in d1}
    by_prec_2 = {x["precision"]: x for x in d2}

    for precision in ["Q8.8", "Q16.16"]:
        assert by_prec_1[precision]["accuracy"] == by_prec_2[precision]["accuracy"]


def test_q16_16_has_lower_rmse_than_q8_8(tmp_path: Path):
    out = tmp_path / "bench.json"
    data = _run_bench(out)
    by_prec = {x["precision"]: x for x in data}

    assert by_prec["Q16.16"]["accuracy"]["rmse"] < by_prec["Q8.8"]["accuracy"]["rmse"]
