# garbledGPT Sprint Log

## Phase 0: Project Setup + Fixed-Point Arithmetic

### Sprint 0.1 — Status: COMPLETED
- **Objective**: Project structure, fixed-point Python + Rust, weight loading
- **Started**: 2026-02-23
- **Completed**: 2026-02-23
- **Results**:
  - Implemented fixed-point arithmetic in Python and Rust with saturation and round-half-away-from-zero behavior.
  - Added fixed-point test suites in Python and Rust (including cross-language known-value consistency checks).
  - Added GPT-2 weight tooling: download script, weight loader/mapping, and quantized export script.
  - Configured Python workflow with `uv` (`.python-version`, `python/pyproject.toml`, `python/.venv`).
  - Downloaded GPT-2 small weights to `weights/gpt2` and added `weights/` to `.gitignore`.
- **Validation**:
  - `cd python && PYTHONPATH=. uv run pytest tests/ -v` -> 7 passed
  - `cd rust && cargo test -p garbledgpt-core` -> 7 passed

### Developer Notes (uv workflow)
- **Simple default flow (from repo root)**:
  - `cd /Users/rbkv2/src/garbledGPT/python`
  - `uv sync --all-groups`
  - `uv run pytest -v`
  - `uv run ../scripts/download_weights.py`
  - `uv run ../scripts/export_weights.py`
- **Optional activated venv flow**:
  - `cd /Users/rbkv2/src/garbledGPT/python`
  - `source .venv/bin/activate`
  - `uv run pytest -v`
  - `uv run ../scripts/download_weights.py`
  - `uv run ../scripts/export_weights.py`

## Phase 1: Matrix Multiplication

### Sprint 1.1 — Status: COMPLETED
- **Objective**: Plaintext fixed-point matmul in Python (NumPy) and Rust (i64)
- **Completed**: 2026-02-23
- **Results**:
  - `matmul_fixed` in Python and Rust with deferred rescaling, round-half-away-from-zero
  - Cross-language bit-exact test with hardcoded int64 inputs
  - GPT-2 dimension tests: (1,768,768), (1,768,2304), (1,768,3072)
- **Validation**: 16 Python tests, 11 Rust tests — all pass

### Sprint 1.2 — Status: COMPLETED
- **Objective**: Benchmarking infrastructure + Phase 0 debt (weight analysis)
- **Completed**: 2026-02-23
- **Results**:
  - `bench_matmul.py` — CLI matmul benchmark with timing + accuracy, JSON output
  - `bench_matmul_gpt2.py` — per-layer accuracy on real GPT-2 weights
  - `bench_quantization.py` — weight distribution analysis, quantization accuracy, element-wise timing
  - `garbledgpt-bench` Rust crate — CLI benchmark binary
  - `compare.py` — cross-language comparison script
  - Export pipeline verified: `.npy` round-trip test
- **Key findings**:
  - Q8.8 matmul (1,768,768): max_abs_error=13.9, RMSE=0.51
  - Q16.16 matmul (1,768,768): max_abs_error=0.0007, RMSE=0.0002
  - Rust plaintext matmul: ~0.65ms for (1,768,768)
- **Validation**: 20 Python tests, 13 Rust tests — all pass

### Sprint 1.3 — Status: PENDING
- **Objective**: GC matmul via swanky/fancy-garbling — the core Phase 1 research deliverable
- See `AGENTS.md` for full spec
