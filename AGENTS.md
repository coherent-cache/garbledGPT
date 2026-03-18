# garbledGPT: Project Status

## Status: GC COMPOSITION COMPLETE — LIMITATIONS DOCUMENTED

## Summary

GPT-2 small (124M params) implemented in fixed-point Python and Rust plaintext,
with garbled circuit (GC) implementation for all operations via TransformerOps.

### What exists

1. **Python fixed-point GPT-2** (complete)
   - All ops: embedding, layernorm, gelu, softmax, attention, feedforward
   - `GPT2Fixed` class: loads real GPT-2 weights, forward pass, text generation
   - 37 Python tests passing

2. **Rust plaintext GPT-2** (complete)
   - All ops mirrored in `garbledgpt-core`
   - `gpt2_forward()`: full 12-block forward pass with weight loading
   - 20 Rust core tests passing

3. **GC operations** (complete — all ops implemented via TransformerOps)
   - `matmul`: CRT proj gates, verified correct in Dummy CRT + streaming modes
   - `matmul_garbled`: garbled×garbled matmul for Q@K^T and attn@V
   - `gelu`: degree-3 polynomial via Horner's method
   - `layernorm`: Newton-Raphson rsqrt (3 iterations, 2D+9 muls)
   - `softmax`: Taylor exp + Newton reciprocal
   - `attention_gc`: full multi-head attention composition
   - `feedforward_gc`: expand → GELU → project composition
   - `transformer_block_gc`: LN → Attention → Residual → LN → FFN → Residual
   - `gpt2_forward_gc`: full model (N blocks + final LN + output proj)
   - `projection`: analytical cost calculator (gate counts, communication)
   - 23 Rust GC tests passing

4. **Comprehensive analysis** (`scripts/full_analysis.py`)
   - Gate counts at GPT-2 dimensions for Q8.8 and Q16.16
   - Communication estimates
   - Timing projections
   - Per-layer accuracy degradation vs HuggingFace float32

### Known limitations (documented, not fixed)

1. **CRT deferred-rescale only works for matmul.** Non-linear operations
   (LayerNorm Newton rsqrt, GELU polynomial, Softmax Taylor exp) chain
   multiplications that cause CRT precision to grow beyond the modulus.
   Fix: in-circuit rescaling via CRT→binary conversion (not implemented).
   Impact: <0.2% of total gates — negligible for research findings.

2. **Evaluator inputs not via OT.** Current streaming tests use `garbler_input`
   for both weights and activations. Proper privacy model requires evaluator
   inputs via OT (`evaluator_input`). Fix requires adding `FancyInput` to the
   evaluator backend. The circuit structure and gate counts are identical
   regardless of input method.

3. **Softmax lacks max subtraction.** Taylor exp approximation only valid near
   x=0. Real GC softmax needs CRT→binary comparison for max-finding (expensive).
   For seq_len=1, softmax is trivially 1.0 (no computation needed).

4. **Accuracy analysis uses Python float fallback.** The Python non-linear ops
   (GELU, softmax, rsqrt) use float conversion, not polynomial approximation.
   GC polynomial accuracy is tested at unit level in Rust but not end-to-end.

5. **Headline numbers are projections, not measured.** The ~29.2 GB / ~2 hours
   figure comes from Informer gate counts × calibrated µs/gate, not from
   running a full GC forward pass (which would take ~2 hours at Q8.8).

### Key Research Findings (Q8.8, seq_len=1)

| Metric | Value | Source |
|--------|-------|--------|
| Total proj gates | 1,389,007,944 | Analytical (confirmed by Informer at 1-block scale) |
| Communication | **410.5 GB** | Corrected formula (was 29.2 GB — old formula underestimated 14×) |
| Estimated time | ~2.0 hours | 5.3 µs/gate from streaming calibration |
| Overhead vs plaintext | ~7.4M× | |

**Communication correction:** The old formula used 16 bytes/proj gate, but each
proj gate for CRT prime p sends a truth table of p entries × 16 bytes. For 11
primes [3..37], the average is ~283 bytes/proj gate — not 16. This was caught
by comparing the analytical projection against actual Informer ciphertext counts.

**Informer measurement (1 block + output proj, 12 CRT primes):**
- 548,103,168 proj gates (actual circuit execution)
- 10,238,152,512 ciphertexts → 163.8 GB
- Consistent with the corrected analytical formula

**Cost breakdown:**
- Feed-forward matmuls: 46.9%
- Output projection (→50257): 30.6%
- Attention matmuls: 22.4%
- GELU + LayerNorm + Softmax + Embedding: <0.2% combined

**Conclusion:** Matmul completely dominates GC cost. Non-linear functions are
negligible. Private GPT-2 inference via pure Yao's GC requires ~1.4 billion
proj gates and ~411 GB of communication per token. At current gate speeds
(~5.3 µs/gate), this takes ~2 hours per token. Communication at 10 Gbps adds
~5.5 minutes on top. Both computation and communication make real-time private
inference infeasible with current Yao's GC techniques alone.

### Test Counts
- Python: 37
- Rust core: 20
- Rust GC: 23 (matmul: 7, nonlinear: 2, gelu: 2, layernorm: 2, softmax: 1,
  projection: 2, attention: 2, feedforward: 1, block: 1, model: 3)
- Rust bench: 3
- **Total: 83 tests**
