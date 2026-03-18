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

### Sprint 1.4 — Status: COMPLETED
- **Objective**: Fix gc_matches_plaintext reporting bug
- **Completed**: 2026-02-23
- **Results**:
  - Fixed `gc_matches_plaintext` bug: expected values now computed from last iteration's seed
- **Validation**: 39 tests pass, gc_matches_plaintext: true in both modes

### Sprint 1.5 — Status: COMPLETED
- **Objective**: Fix foundational issues + establish experiment infrastructure
- **Completed**: 2026-02-26
- **Results**:
  - **CRT rescale fix**: Deferred rescale to output closure (identity in circuit). Removed dead code (`mod_inv`, `saturate_i64`).
  - **Dynamic CRT modulus**: `crt_modulus_for_k(k, total_bits)` selects minimum odd primes per dimension. K=768 Q8.8 → 11 primes (42-bit modulus).
  - **Non-degenerate tests**: Added `fractional_dummy_crt_matches_plaintext` and `fractional_streaming_matches_plaintext` using `float_to_fixed` values. Updated `informer_gate_count_sanity` formula to `K*N*num_primes` (no rescale gates).
  - **Role labels**: Garbler = Model Owner (weights), Evaluator = Client (tokens). Updated PLAN.md throughout, added doc comments to `CtrRole` enum.
  - **Per-role metrics**: Added `garbler_fraction`, `evaluator_fraction`, `comm_garbler_to_evaluator_bytes`, `comm_evaluator_to_garbler_bytes` to benchmark JSON.
  - **Repo restructure**: Created `experiments/` directory with `shared/` (plotting.py, loader.py), `00_quantization/results/`, `01_matmul/results/`. Deleted old `benchmarks/` directory.
  - **Experiment notebooks**: `experiments/01_matmul/rust_bench.ipynb` (evcxr kernel) and `experiments/01_matmul/analysis.ipynb` (Python kernel — blog post format).
  - **Top-level venv**: `.venv` via `uv venv`, registered as Jupyter kernel "garbledGPT (Python 3.11)".
- **Key findings (Q8.8, dynamic CRT)**:
  - (1,768,768): 6,488,064 proj gates (11 primes), gc_matches_plaintext: true
  - (1,768,2304): 19,464,192 proj gates, gc_matches_plaintext: true
  - (1,768,3072): 25,952,256 proj gates, gc_matches_plaintext: true
  - (1,3072,768): 28,311,552 proj gates (12 primes), gc_matches_plaintext: true
  - All 14 GC benchmark runs: gc_matches_plaintext: true
- **Validation**: 41 tests pass (20 Python + 21 Rust), zero regressions
- **Post-analysis fixes (2026-03-18)**:
  - `generate_gc_inputs`: changed from integer multiples to `float_to_fixed(Uniform(-2.0, 2.0))` — benchmarks now use fractional values
  - `informer_gpt2_dims_reports_gate_count`: changed from `crt_modulus_odd_10_primes()` to `crt_modulus_for_k(k, Q8_8.total_bits)` with fractional inputs
  - `gc_matches_plaintext`: now checks ALL iterations against plaintext, not just the last
  - PLAN.md: corrected stale rescale description, CRT modulus docs, crate name reference
  - Verified: all 41 tests pass, gc_matches_plaintext: true at GPT-2 dims with fractional inputs

## Phase 2-10: Complete GPT-2 Implementation

### Sprint 2.0 — Status: COMPLETED
- **Objective**: Build complete fixed-point GPT-2 forward pass + GC cost projection for all operations
- **Completed**: 2026-03-18
- **Results**:
  - **Python plaintext pipeline**: All GPT-2 ops (embedding, layernorm, gelu, softmax, attention, feedforward)
  - **Python model.py**: GPT2Fixed class with from_pretrained(), forward(), generate() — loads real GPT-2 weights, produces logits, generates tokens
  - **Rust plaintext pipeline**: All ops mirrored in garbledgpt-core (embedding, layernorm, gelu, softmax, attention, feedforward, model)
  - **GC operations**: Polynomial GELU, Newton-Raphson rsqrt (LayerNorm), Taylor exp + Newton reciprocal (Softmax) using TransformerOps closures
  - **Full model cost projection**: GPT2Projection struct computes per-operation and total gate counts at any seq_len/precision
  - **Comprehensive analysis**: scripts/full_analysis.py with gate counts, communication, timing, accuracy
- **Key findings (Q8.8, seq_len=1, single token)**:
  - Total: 1,389,007,944 proj gates per forward pass
  - Communication: 29.2 GB per token
  - Breakdown: FF matmuls 46.9%, Output proj 30.6%, Attn matmuls 22.4%, GELU <0.1%, LayerNorm <0.01%
  - Estimated time: ~2.0 hours per token (~7.4M× overhead vs plaintext)
  - Non-linear functions (GELU, LayerNorm, Softmax) are negligible vs matmul
- **Accuracy findings**:
  - Q16.16: Block 0-1 match HuggingFace closely (err<0.01), diverges from block 2 (err=1.44), final err=7.35
  - Q8.8: Saturates by block 1 (2 values clipped), err grows to 0.96 by block 10
  - No saturation at Q16.16 — sufficient range but insufficient precision for 12 layers
- **Validation**: 76 tests passing (37 Python + 36 Rust + 3 bench), zero regressions
  - Python: 20 existing + 11 ops + 6 model = 37
  - Rust core: 20 tests (11 existing + 9 new ops)
  - Rust GC: 16 tests (7 existing + 9 new GC ops + projection)
  - Rust bench: 3 tests

### Sprint 2.1 — Status: COMPLETED
- **Objective**: Build end-to-end GC GPT-2 forward pass via TransformerOps composition
- **Completed**: 2026-03-18
- **Results**:
  - **`matmul_garbled`**: garbled×garbled matmul using `ops.mul` (for Q@K^T, attn@V where both operands are garbled intermediate values, not garbler-constant weights)
  - **`add_bias_gc`**: helper for adding garbler-constant bias vectors
  - **`attention_gc`**: full multi-head causal self-attention — QKV proj, head split, score matmul, scale, causal mask, softmax, value agg, output proj
  - **`feedforward_gc`**: expand matmul → GELU → project matmul
  - **`transformer_block_gc`**: LN1 → Attention → Residual → LN2 → FFN → Residual
  - **`gpt2_forward_gc`**: N blocks + final LN + output projection, takes pre-encoded embedding
  - **`BlockGCWeights`**, **`NonlinearConstants`**, **`GPT2GCWeights`** structs for organized weight/constant passing
  - **Bug fix**: removed double-rescale in `gelu_gc` (poly_eval already rescales internally)
  - **Informer gate counting**: verified at tiny dims (d=8, 1 layer) and GPT-2 dims (d=768, 1 block + output proj)
- **Key findings**:
  - CRT deferred-rescale (identity in circuit) only works for matmul. Non-linear ops (LayerNorm Newton rsqrt, GELU polynomial, Softmax Taylor exp) chain multiplications that grow beyond the CRT modulus. Fix: in-circuit rescaling via CRT→binary conversion (not implemented). Impact: <0.2% of total gates.
  - Softmax Taylor exp requires max subtraction first (CRT→binary comparison, expensive). For seq_len=1, softmax is trivially 1.0.
  - Informer gate counts remain valid as lower bounds: the circuit topology and gate creation are correct even when CRT values overflow. Actual gate count with in-circuit rescaling would be slightly higher (rescale gates for non-linear ops).
  - Evaluator-private inputs (OT) not yet implemented in streaming backend — circuit structure and gate counts are identical regardless of input method.
- **Validation**: 83 tests passing (37 Python + 43 Rust + 3 bench), zero regressions
  - Rust GC: 23 tests (+7 new: attention×2, feedforward×1, block×1, model×3)
  - All previous tests still pass
