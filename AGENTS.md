# Sprint 1.5: Foundations Fix + Experiment Infrastructure

## Status: COMPLETED

## Summary

Fixed foundational issues from Phase 1 and established experiment infrastructure:

1. **CRT rescale fix** — deferred rescale to output (identity in circuit, `rescale_and_saturate` on decode)
2. **Dynamic CRT modulus** — `crt_modulus_for_k(k, total_bits)` selects minimum primes per dimension
3. **Non-degenerate tests** — fractional input tests (`float_to_fixed` values, not multiples of 256)
4. **Role labels** — Garbler = Model Owner (weights), Evaluator = Client (tokens)
5. **Per-role benchmark metrics** — `garbler_fraction`, `evaluator_fraction`, directional communication
6. **Repo restructure** — `experiments/` directory with per-phase notebooks + results
7. **Experiment notebooks** — `rust_bench.ipynb` (evcxr) + `analysis.ipynb` (Python blog post)

## Post-Analysis Fixes (2026-03-18)

- **Fractional benchmark inputs**: `generate_gc_inputs` now uses `float_to_fixed(Uniform(-2.0, 2.0))` instead of integer multiples of scale
- **Dynamic modulus in GPT-2 test**: `informer_gpt2_dims_reports_gate_count` now uses `crt_modulus_for_k(k, Q8_8.total_bits)` with fractional inputs
- **All-iteration correctness**: `gc_matches_plaintext` now checks ALL iterations, not just the last
- **PLAN.md fixes**: Corrected stale rescale description, CRT modulus docs, crate name reference

## Key Results

- 41 tests passing (21 Rust + 20 Python)
- All GC benchmarks: `gc_matches_plaintext: true` (with fractional inputs, all iterations checked)
- `crt_modulus_for_k(768, 16)` → 11 primes (42-bit modulus)

## Known Limitations (documented, not bugs)

- Per-role timing is lock-stepped (t_garble ≈ t_eval ≈ t_total) — inherent to local_channel_pair
- Garbler provides activations via `garbler_input` (should be evaluator via OT) — OT cost negligible (~0.4 MB vs ~94 MB tables), proper integration deferred to Phase 2
- Q16.16 CRT cost unexplored (~16-17 primes for K=768)

---

## Up Next (do NOT implement yet)

### Sprint 2.1: Embedding Lookup (Phase 2)

Embedding via proj gates with 50257-entry truth tables. Same `TransformerOps` pattern.

### Sprint 3.1: LayerNorm (Phase 3)

Add to `TransformerOps`: mean, variance, rsqrt (proj LUT or Newton-Raphson), affine.

### Phases 4–10

See `PLAN.md`.
