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
