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

### Sprint 1.3 — Status: COMPLETED
- **Objective**: GC matmul via swanky/fancy-garbling — the core Phase 1 research deliverable
- **Completed**: 2026-02-23
- **Results**:
  - `garbledgpt-gc` crate with `TransformerOps<B, T>` closure-based struct following GNN experiments pattern
  - Three backends: `plaintext()`, `crt()` (Dummy/Informer), `crt_evaluator()` (streaming Garbler+Evaluator)
  - Generic `matmul()` written once, runs in all modes
  - 5 tests: plaintext_matches_core, dummy_crt_matches_plaintext, small_gc_streaming_matches_plaintext, informer_gate_count_sanity, informer_gpt2_dims
  - `gc-matmul` subcommand added to `garbledgpt-bench` with `--mode informer|streaming`
- **Key findings (Q8.8)**:
  - (1,768,768): 5,905,920 proj gates, 1.30 GB communication, avg table size 14.8
  - (1,768,2304): 17,717,760 proj gates, 3.91 GB communication
  - (1,768,3072): 23,623,680 proj gates, 5.21 GB communication
  - (1,3072,768): 23,600,640 proj gates, 5.21 GB communication
  - Streaming (1,128,128): 877 ms total, 39.1 MB communication, ~5.31 µs/gate, ~236.8 bytes/gate
  - Streaming (1,64,64): 220 ms total, 9.85 MB communication
  - Overhead vs plaintext: ~50,000–55,000x at (1,64,64) to (1,128,128) dimensions
- **Key findings (Q16.16)**:
  - (1,768,768): 5,905,920 proj gates, 1.30 GB communication (same gate count as Q8.8 — CRT structure identical)
- **Known bug**: `gc_matches_plaintext: false` in benchmark JSON is a reporting bug (seed mismatch per iteration). GC correctness proven by test suite. Fix queued in Sprint 1.4.
- **Validation**: 39 total tests pass (20 Python + 13 garbledgpt-core + 6 garbledgpt-gc). All previous tests still pass.

### Sprint 1.4 — Status: PENDING
- **Objective**: Phase report generator script + fix gc_matches_plaintext reporting bug
- See `AGENTS.md` for full spec
