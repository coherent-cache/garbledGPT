# Sprint 1.3: TransformerOps Trait + GC Matmul

## Status: COMPLETED

## Objective

Implement garbled circuit matrix multiplication — the core research deliverable of Phase 1. Write matmul once against a polymorphic `TransformerOps` interface, then run it in three modes: plaintext (i64), informer (gate counting), and streaming (real GC). Measure the actual cost of weight privacy for matmul.

This sprint produces the headline number: **"one 768×768 matmul with secret weights costs X bytes / Y seconds / Z gates in garbled circuits."**

## Prerequisites

- Sprint 1.1 + 1.2 complete. Plaintext matmul + benchmarks working.
- Read `PLAN.md` Phase 1 section for full context.
- Study the swanky repo: `https://github.com/GaloisInc/swanky` (branch: `dev`, crate: `fancy-garbling`)
- Study the GNN experiments: `https://github.com/GaloisInc/garbled-neural-network-experiments`

## Background: What swanky provides

`fancy-garbling` exposes:
- **Traits**: `Fancy`, `FancyArithmetic`, `FancyBinary`, `FancyInput`, `FancyReveal`
- **CRT arithmetic**: `CrtBundle<W>` — addition/subtraction/cmul are FREE (no garbled tables). Multiplication and `proj` are NON-FREE.
- **Extension traits**: `CrtGadgets` (blanket impl) — `crt_add`, `crt_sub`, `crt_cmul` (free), `crt_mul`, `crt_sign`, `crt_lt` (non-free)
- **Evaluators**:
  - `Dummy` — plaintext u16 modular arithmetic, implements all traits
  - `Informer` — counts gates and ciphertexts, no crypto overhead
  - `Garbler` + `Evaluator` — real garbled circuit protocol over channels

The GNN experiments use a closure-based `NeuralNetOps<B, T>` struct to write operations once, then instantiate for plaintext, CRT, or binary backends. We follow the same pattern adapted for transformer operations.

## Approach

### CRT Matmul with Secret Weights

For matmul `y = x @ W` where `x` is garbler's input (activations) and `W` is evaluator's secret (weights):

1. **Encode inputs**: garbler encodes `x[k]` as `CrtBundle` via `crt_encode`. Evaluator provides `W[k][j]` via `crt_receive` (triggers OT — evaluator's values stay secret).
2. **Multiply**: Each `x[k] * W[k][j]` is a `proj` gate (one per CRT prime). The proj gate maps `(x_residue) → (x_residue * w_residue) mod p` using a truth table that the evaluator constructs from its secret weight.
3. **Accumulate**: Sum products across K — `crt_add` is FREE. No communication needed.
4. **Rescale**: After accumulating K products, the result is at double precision (2×frac_bits). Rescale via a `proj` gate lookup table: `x → floor(x / 2^frac_bits) mod p` per CRT prime.
5. **Output**: `crt_output` reveals the final value (or keep garbled for next layer).

**CRT modulus sizing**: For Q8.8 with K=768, each product ≤ 32767², sum of 768 terms ≤ 768 × 32767² ≈ 2^30. Need CRT modulus M > 2^31 (signed). Using primes [2,3,5,7,11,13,17,19,23,29] gives M = 6,469,693,230 > 2^32. That's sufficient.

### TransformerOps Pattern

Follow the GNN experiments closure-struct approach:

```rust
struct TransformerOps<B, T> {
    // Encode a public constant
    enc: Box<dyn Fn(&mut B, i64, &mut Channel) -> Result<T>>,
    // Encode garbler's secret input
    garbler_input: Box<dyn Fn(&mut B, i64, &mut Channel) -> Result<T>>,
    // Receive evaluator's secret input (triggers OT)
    evaluator_input: Box<dyn Fn(&mut B, Option<i64>, &mut Channel) -> Result<T>>,
    // Addition (FREE in CRT)
    add: Box<dyn Fn(&mut B, &T, &T, &mut Channel) -> Result<T>>,
    // Constant multiplication (FREE in CRT)
    cmul: Box<dyn Fn(&mut B, &T, i64, &mut Channel) -> Result<T>>,
    // Secret weight multiplication via proj gate (NON-FREE)
    proj: Box<dyn Fn(&mut B, &T, Option<i64>, &mut Channel) -> Result<T>>,
    // Full multiplication of two garbled values (NON-FREE)
    mul: Box<dyn Fn(&mut B, &T, &T, &mut Channel) -> Result<T>>,
    // Output / reveal
    output: Box<dyn Fn(&mut B, &T, &mut Channel) -> Result<Option<i64>>>,
}
```

Three constructors:
- `TransformerOps::plaintext()` — `B = ()`, `T = i64`, pure arithmetic
- `TransformerOps::crt(modulus)` — `B = F: Fancy`, `T = CrtBundle<W>`, uses swanky
- (future) `TransformerOps::binary()` — `T = BinaryBundle<W>`

### Matmul Function

```rust
fn matmul<B, T>(
    ops: &TransformerOps<B, T>,
    b: &mut B,
    x: &[T],           // (M*K) garbler inputs (activations)
    w: &[Option<i64>],  // (K*N) evaluator secret weights (None = evaluator provides via OT)
    m: usize, k: usize, n: usize,
    channel: &mut Channel,
) -> Result<Vec<T>> {
    // For each output element (i,j):
    //   acc = 0
    //   for kk in 0..k:
    //     prod = (ops.proj)(b, &x[i*k+kk], w[kk*n+j], channel)?
    //     acc = (ops.add)(b, &acc, &prod, channel)?
    //   output[i*n+j] = rescale(acc)  // via proj gate
}
```

## Test Specifications (write these FIRST)

### `rust/crates/garbledgpt-gc/src/matmul.rs` tests

1. **Plaintext mode matches garbledgpt-core**: Run `TransformerOps::plaintext()` matmul on the same hardcoded inputs from Sprint 1.1's cross-language test. Output must match `garbledgpt_core::matmul::matmul_fixed` bit-for-bit.

2. **Dummy (CRT plaintext) matches plaintext**: Run with `Dummy` evaluator via `TransformerOps::crt()`. After CRT decode, output must match plaintext mode exactly.

3. **Small GC streaming test**: Run garbler+evaluator over `local_channel_pair` for a (2,3,4) matmul. Verify output matches plaintext.

4. **Informer gate count sanity**: For (1,4,4) matmul with Q8.8 and 10 CRT primes:
   - Expected proj gates = K × N × num_primes (for weight multiply) + N × num_primes (for rescale)
   - Verify `Informer` reports this count (within reason — exact count depends on implementation)

5. **GPT-2 dimension test (Informer only)**: Run (1,768,768) through Informer. Report gate count, estimated communication. This is the key data point. Don't need to run real GC at this size initially — it may be too slow.

### Benchmark integration

Add a `gc` subcommand to `garbledgpt-bench`:
```
cargo run -p garbledgpt-bench --release -- gc-matmul [--dims M,K,N] [--precision q8.8|q16.16] [--mode informer|streaming] [--iterations 10] [--output results.json]
```

Output JSON with the full metric suite from `PLAN.md`:
- `timing_ms`: `t_ot`, `t_garble`, `t_eval`, `t_total`
- `communication_bytes`: `comm_ot_bytes`, `comm_garbled_tables_bytes`, `comm_total_bytes`
- `gate_counts`: `gates_proj`, `proj_avg_table_size`, `gates_total_non_free`
- `accuracy`: `gc_matches_plaintext` (must be true)

## Implementation Instructions

### Crate setup: `rust/crates/garbledgpt-gc/`

```toml
[package]
name = "garbledgpt-gc"
version = "0.1.0"
edition = "2021"

[dependencies]
garbledgpt-core = { path = "../garbledgpt-core" }
fancy-garbling = { git = "https://github.com/GaloisInc/swanky.git", branch = "dev" }
# Also need: swanky-channel, swanky-field (check what fancy-garbling re-exports)
```

Add to workspace `rust/Cargo.toml`:
```toml
members = ["crates/garbledgpt-core", "crates/garbledgpt-gc", "crates/garbledgpt-bench"]
```

### Files to create

- `rust/crates/garbledgpt-gc/Cargo.toml`
- `rust/crates/garbledgpt-gc/src/lib.rs` — `pub mod ops; pub mod matmul;`
- `rust/crates/garbledgpt-gc/src/ops.rs` — `TransformerOps` struct + constructors
- `rust/crates/garbledgpt-gc/src/matmul.rs` — generic matmul + tests
- `rust/crates/garbledgpt-bench/src/main.rs` — add `gc-matmul` subcommand

### Important notes

- The swanky repo is large. You only need the `fancy-garbling` crate and its dependencies. Check if it compiles as a git dependency — if not, you may need to clone and use a path dependency.
- The `Channel` type is threaded through all operations. For `Dummy`, use `Channel::with(std::io::empty(), ...)`. For streaming, use `swanky_channel::local_channel_pair()`.
- CRT primes are hardcoded in `fancy-garbling`: `[2,3,5,7,11,13,17,19,23,29,...]`. Use `util::modulus_with_width(bits)` to get a suitable CRT modulus.
- Start with small dimensions for streaming tests. A (1,768,768) streaming GC matmul will be very slow — use Informer mode for large dimensions.

## Acceptance Criteria

1. `cargo test -p garbledgpt-gc` — all tests pass
2. Plaintext TransformerOps output matches `garbledgpt-core::matmul_fixed` bit-for-bit
3. Dummy CRT output matches plaintext output
4. Streaming GC output matches plaintext output (small dims)
5. Informer reports gate counts for GPT-2 dims
6. `cargo run -p garbledgpt-bench --release -- gc-matmul --mode informer` produces JSON with gate counts and estimated communication
7. All previous tests still pass
8. `gc_matches_plaintext == true` in all benchmark outputs

## Files to Create/Modify

- `rust/Cargo.toml` (add garbledgpt-gc to workspace)
- `rust/crates/garbledgpt-gc/Cargo.toml` (new)
- `rust/crates/garbledgpt-gc/src/lib.rs` (new)
- `rust/crates/garbledgpt-gc/src/ops.rs` (new)
- `rust/crates/garbledgpt-gc/src/matmul.rs` (new)
- `rust/crates/garbledgpt-bench/Cargo.toml` (add garbledgpt-gc dep)
- `rust/crates/garbledgpt-bench/src/main.rs` (add gc-matmul subcommand)

---

## Known Bug

`gc_matches_plaintext: false` in benchmark output is a **reporting bug**. The benchmark varies the seed per iteration (`seed + iteration`) but compares the last iteration's output against expected values from the original seed. The GC computation is correct — proven by the test suite where `small_gc_streaming_matches_plaintext` passes with `assert_eq!`. Fix: compute expected from the same seed as the last iteration, or use a fixed seed across iterations.

---

## Sprint 1.4: Phase Report Generator (do this before moving to Phase 2)

Every phase needs a reproducible report script that reads the benchmark JSON files and produces a summary with overhead multipliers. This script should be reusable across phases — each phase just adds its operation to the report.

### `benchmarks/analysis/phase_report.py`

Runnable as: `cd python && uv run ../benchmarks/analysis/phase_report.py --phase 1 --results-dir ../benchmarks/results/ [--output report.json]`

For each operation in the phase, reads the relevant JSON files and computes:

**Per-dimension table** (printed to stdout and saved to JSON):

| Metric | Plaintext | GC Informer | GC Streaming | GC / Plaintext |
|--------|-----------|-------------|--------------|----------------|
| Time (ms) | from matmul results | from informer | from streaming | ratio |
| Communication (bytes) | 0 | from informer | from streaming | — |
| Proj gates | 0 | from informer | from informer | — |
| Bytes per gate | — | computed | computed | — |
| µs per gate | — | — | computed | — |

**Cross-precision comparison** (Q8.8 vs Q16.16):

| Metric | Q8.8 | Q16.16 | Ratio |
|--------|------|--------|-------|
| Gates | from informer | from informer | Q16/Q8 |
| Comm | from informer | from informer | Q16/Q8 |
| RMSE | from matmul accuracy | from matmul accuracy | Q8/Q16 |

**Scaling analysis** (from streaming data at multiple dimensions):
- Time vs dimension (does it scale linearly with K*N?)
- Communication vs dimension (should be exactly linear with gate count)
- µs/gate across dimensions (should stabilize — report mean and stddev)

The script should:
- Auto-discover JSON files in `--results-dir` matching the phase
- Be extensible: Phase 2 adds embedding, Phase 3 adds layernorm, etc.
- NOT extrapolate to later phases or the full model — stay within scope
- Output raw numbers with multipliers, no editorial conclusions

Also fix the `gc_matches_plaintext` reporting bug in `garbledgpt-bench`.

### Files to Create/Modify

- `benchmarks/analysis/phase_report.py` (new)
- `rust/crates/garbledgpt-bench/src/main.rs` (fix gc_matches_plaintext bug)

---

## Up Next (do NOT implement yet)

### Sprint 2.1: Embedding Lookup (Phase 2)

Embedding via proj gates with 50257-entry truth tables. Same `TransformerOps` pattern — write once, runs in all three modes.

### Sprint 3.1: LayerNorm (Phase 3)

Add to `TransformerOps`: mean (free adds + cmul), variance (crt_mul + free adds + cmul), rsqrt (proj LUT or Newton-Raphson), affine (cmul + add).

### Phases 4–10

See `PLAN.md`. Each phase adds operations to `TransformerOps`.
