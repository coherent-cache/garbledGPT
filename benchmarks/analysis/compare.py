#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


def _load(path: Path) -> list[dict]:
    data = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(data, dict):
        return [data]
    if not isinstance(data, list):
        raise ValueError(f"Expected list/dict JSON at {path}")
    return data


def _key(item: dict) -> tuple[int, int, int, str]:
    d = item["dimensions"]
    return (int(d["M"]), int(d["K"]), int(d["N"]), str(item["precision"]))


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare Python and Rust matmul benchmark outputs")
    parser.add_argument("--python", required=True, type=Path, help="Python benchmark JSON")
    parser.add_argument("--rust", required=True, type=Path, help="Rust benchmark JSON")
    parser.add_argument("--rmse-tol", type=float, default=0.5, help="Max allowed RMSE delta")
    args = parser.parse_args()

    py = {_key(x): x for x in _load(args.python)}
    rs = {_key(x): x for x in _load(args.rust)}

    shared = sorted(set(py.keys()) & set(rs.keys()))
    if not shared:
        raise SystemExit("No overlapping (dimensions, precision) entries found.")

    print("Dimension      Precision  NumPy f32   NumPy fixed   Rust i64    Overhead(Rust/NumPy)")
    print("-------------------------------------------------------------------------------")

    failures: list[str] = []
    for k in shared:
        p = py[k]
        r = rs[k]

        dims = f"({k[0]},{k[1]},{k[2]})"
        p_f32 = p["timing_ms"].get("numpy_float32_median")
        p_fix = p["timing_ms"].get("numpy_fixedpoint_median")
        r_fix = r["timing_ms"].get("rust_plaintext_median")

        if p_fix is None or r_fix is None or p_f32 is None:
            continue

        overhead = (r_fix / p_fix) if p_fix > 0 else float("inf")
        print(
            f"{dims:<14} {k[3]:<9} {p_f32:>8.3f}ms   {p_fix:>10.3f}ms   {r_fix:>8.3f}ms   {overhead:>8.2f}x"
        )

        rmse_py = float(p["accuracy"]["rmse"])
        rmse_rs = float(r["accuracy"]["rmse"])
        delta = abs(rmse_py - rmse_rs)
        if delta > args.rmse_tol:
            failures.append(
                f"RMSE mismatch for {dims} {k[3]}: python={rmse_py:.6f}, rust={rmse_rs:.6f}, delta={delta:.6f} > {args.rmse_tol}"
            )

    if failures:
        print("\nAccuracy consistency check FAILED:")
        for fail in failures:
            print(f"- {fail}")
        raise SystemExit(1)

    print("\nAccuracy consistency check passed.")


if __name__ == "__main__":
    main()
