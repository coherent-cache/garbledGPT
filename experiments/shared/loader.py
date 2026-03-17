"""Load and merge benchmark JSON results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Optional, Union


def load_results(path: Union[str, Path]) -> list[dict]:
    """Load a JSON results file (may be a list or a single object)."""
    path = Path(path)
    with open(path) as f:
        data = json.load(f)
    if isinstance(data, list):
        return data
    return [data]


def merge_results(results_dir: Union[str, Path], pattern: str = "*.json") -> list[dict]:
    """Load and merge all JSON files matching pattern in a directory."""
    results_dir = Path(results_dir)
    all_results = []
    for p in sorted(results_dir.glob(pattern)):
        all_results.extend(load_results(p))
    return all_results


def filter_results(
    results: list[dict],
    operation: Optional[str] = None,
    mode: Optional[str] = None,
    precision: Optional[str] = None,
) -> list[dict]:
    """Filter results by operation, mode, and/or precision."""
    filtered = results
    if operation:
        filtered = [r for r in filtered if r.get("operation") == operation]
    if mode:
        filtered = [r for r in filtered if r.get("mode") == mode]
    if precision:
        filtered = [r for r in filtered if r.get("precision") == precision]
    return filtered


def dim_label(r: dict) -> str:
    """Format dimensions as a readable label like '(1,768,768)'."""
    d = r["dimensions"]
    return f"({d['M']},{d['K']},{d['N']})"


def dim_product(r: dict) -> int:
    """Return K*N from a result's dimensions."""
    d = r["dimensions"]
    return d["K"] * d["N"]
