# garbledGPT: Implementation Plan

## Context

This project investigates the feasibility of running GPT-2 small inference using garbled circuits (GC) for privacy-preserving machine learning. The **garbler owns the model weights** and the **evaluator owns the input tokens** — enabling private outsourced inference where neither party learns the other's secrets. We build on `fancy-garbling` (Galois Inc / swanky) for the GC backend and use nanoGPT as the architectural reference for GPT-2 small (~124M params, 12 layers, 12 heads, 768 embed dim).

The goal is to quantify the exact overhead (CPU time, memory, communication bytes) and accuracy (vs float32 baseline) of garbled circuit inference, broken down per operation and per layer. Results will be documented in a series of blog posts.

---

## Privacy Model

**Threat model:** Semi-honest (honest-but-curious) two-party computation.

**Roles:**
- **Garbler (Model Owner / Server):** Holds secret model weights. Generates garbled tables and streams them to the evaluator.
- **Evaluator (Client):** Holds secret input tokens. Evaluates the garbled circuit to obtain inference output (logits/generated text).
- **Public:** Model architecture (layer sizes, structure, hyperparameters).

**Guarantees (provable via Lindell's simulation-based proof of Yao's protocol):**

| Property | What's Protected | Mechanism |
|----------|-----------------|-----------|
| Token privacy | Garbler cannot learn evaluator's input tokens | Evaluator's inputs are received via OT; garbler cannot distinguish which wire labels the evaluator holds |
| Weight privacy | Evaluator cannot learn individual model weights | Garbler's proj gate tables encrypt weight-dependent truth tables; evaluator only sees garbled output |
| Intermediate privacy | Neither party sees activations, attention scores, etc. | All values stay as garbled wire labels until final output |
| Access pattern privacy | Garbler can't infer tokens from computation pattern | GC evaluates ALL gates unconditionally — no branching on secret values |
| Output | Only final logits are revealed (to evaluator / client) | Decoding table published only for output wires |

**Key insight for embedding:** The output of `E[i]` is never decoded — it flows as garbled wire labels into LayerNorm. The garbler (model owner) cannot learn the token index because it never sees which wire labels the evaluator selected via OT. The evaluator (client) cannot learn the embedding weights because they are encrypted inside the garbler's proj gate truth tables.

**Caveat — output leakage:** The final logits do leak information about model weights (model extraction attacks via repeated queries). This is inherent to any inference-as-a-service and is outside the cryptographic protocol's scope. Defenses (rate limiting, differential privacy on outputs) are orthogonal.

**References:**
- Lindell, "A Proof of Security of Yao's Protocol" (2004): https://eprint.iacr.org/2004/175.pdf
- Yakoubov, "A Gentle Introduction to Yao's Garbled Circuits": https://web.mit.edu/sonka89/www/papers/2017ygc.pdf

---

## Project Structure

```
garbledGPT/
├── python/
│   ├── requirements.txt              # numpy, safetensors, transformers (weight loading only)
│   ├── garbledgpt/
│   │   ├── __init__.py
│   │   ├── fixed_point.py            # Q8.8 / Q16.16 fixed-point arithmetic
│   │   ├── weights.py                # Load GPT-2 weights from HuggingFace, quantize
│   │   ├── ops/
│   │   │   ├── __init__.py
│   │   │   ├── matmul.py             # Fixed-point matrix multiply
│   │   │   ├── embedding.py          # Token + positional embedding
│   │   │   ├── layernorm.py          # LayerNorm (mean, var, rsqrt, affine)
│   │   │   ├── gelu.py               # GELU + polynomial approximations
│   │   │   ├── softmax.py            # Softmax (exp approx + division)
│   │   │   ├── attention.py          # Multi-head causal self-attention
│   │   │   └── feedforward.py        # MLP block
│   │   ├── model.py                  # Full GPT-2 small forward pass
│   │   └── generate.py               # Token generation loop
│   ├── tests/                        # Per-operation + end-to-end tests
│   └── benchmarks/                   # Per-operation + model timing
│
├── rust/
│   ├── Cargo.toml                    # Workspace root
│   ├── crates/
│   │   ├── garbledgpt-core/          # Fixed-point types, config, weight I/O
│   │   ├── garbledgpt-plaintext/     # i64 plaintext reference (same ops, no crypto)
│   │   ├── garbledgpt-gc/            # Garbled circuit implementation
│   │   └── garbledgpt-bench/         # CLI benchmark harness (Direct/Informer/Streaming)
│   └── tests/
│
├── benchmarks/
│   ├── results/                      # JSON output per benchmark run
│   └── analysis/
│       ├── compare.py                # Python vs Rust comparison
│       └── plots.py                  # Charts for blog posts
│
├── experiments/                      # Per-phase experiment notebooks + results
│   ├── shared/                       # Shared plotting helpers, JSON loaders
│   ├── 00_quantization/              # Phase 0: fixed-point + weight analysis
│   ├── 01_matmul/                    # Phase 1: matrix multiplication
│   └── ...                           # Future phases
│
├── scripts/
│   ├── download_weights.py           # Download GPT-2 weights
│   └── export_weights.py             # Convert to fixed-point numpy arrays
│
└── blog/                             # One markdown per phase
```

### Rust Workspace Dependencies

```toml
[workspace.dependencies]
fancy-garbling = { git = "https://github.com/GaloisInc/swanky.git" }
# Also: swanky-channel, ndarray, serde, serde_json, clap, criterion
```

### Design Pattern: Polymorphic Evaluation

Following `GaloisInc/garbled-neural-network-experiments`, we define a `TransformerOps<B, T>` struct that bundles closures for all operations. Three backends implement it:

1. **Direct (i64)** — plaintext ground truth, no crypto
2. **Informer** — counts gates and communication without crypto
3. **Streaming** — real garbler/evaluator protocol over local channels

This means each transformer operation (matmul, layernorm, etc.) is written once against the generic `TransformerOps` interface.

---

## Phased Build Order

Each phase produces both Python (NumPy) and Rust (plaintext + GC) implementations, benchmarks, and a blog post.

### Phase 0: Project Setup + Fixed-Point Arithmetic

**Files:**
- `python/garbledgpt/fixed_point.py` — `FixedPoint` class, `quantize_array()`, `dequantize_array()`
- `rust/crates/garbledgpt-core/src/fixed_point.rs` — `FixedPointConfig`, `Q8_8`, `Q16_16`, `float_to_fixed()`, `fixed_mul()`, `fixed_add()`
- `scripts/download_weights.py` — download GPT-2 small from HuggingFace
- `scripts/export_weights.py` — quantize all weight tensors to Q8.8 and Q16.16, save as `.npy`
- `python/garbledgpt/weights.py` — load quantized weights, map HF param names to our convention

**Key decisions:**
- **Q8.8**: 1 sign + 7 integer + 8 fractional bits. Range [-128, ~128], precision 1/256.
- **Q16.16**: 1 sign + 15 integer + 16 fractional bits. Range [-32768, ~32768], precision 1/65536.
- Accumulation always in int64 to avoid overflow during dot products.

**Tests:** Round-trip float→fixed→float, overflow/saturation, multiplication precision vs float32.

**Benchmarks:** No GC metrics yet. Baseline only:
- `t_numpy_float32` vs `t_numpy_fixedpoint` for element-wise ops (add, mul) and array quantization
- `err_max_abs`, `err_rmse` for quantization accuracy across all GPT-2 weight tensors at Q8.8 and Q16.16
- Weight distribution analysis: histogram of weight values per layer (informs CRT modulus sizing)

**Blog:** "Setting up garbledGPT: fixed-point foundations for private LLM inference"

---

### Phase 1: Matrix Multiplication

The most critical operation — GPT-2 performs ~72 large matmuls per forward pass.

**Files:**
- `python/garbledgpt/ops/matmul.py` — `matmul_fixed(a, b, frac_bits, total_bits) -> np.ndarray`
- `rust/crates/garbledgpt-core/src/matmul.rs` — i64 plaintext matmul
- `rust/crates/garbledgpt-gc/src/matmul.rs` — GC matmul using CRT

**GC approach:**
- Weights are the garbler's secret inputs — the garbler embeds them into proj gate truth tables (one per CRT prime per weight-activation multiply)
- The evaluator's secret token activations are received via OT as wire labels
- Addition of products is **free** in CRT
- **Deferred rescaling**: accumulate all K products at double precision in CRT, then rescale once at output decode via `rescale_and_saturate` (identity in circuit — no rescale proj gates)
- CRT modulus sizing: dynamic via `crt_modulus_for_k(k, total_bits)`. Q8.8 K=768 needs ~40-bit range → 11 odd primes [3,5,7,...,37]. K=3072 needs 12 primes [3,...,41]

**Benchmark dimensions:** (1,768)×(768,768), (1,768)×(768,2304), (1,768)×(768,3072)

**Benchmarks** (full metric suite, key focus areas for this phase):
- **Timing**: `t_ot` dominates (evaluator inputs all token activations via OT). Compare `t_garble` vs `t_eval` to see if garbling or evaluation is the bottleneck. Report `t_total` and all overhead ratios.
- **Memory**: `mem_garbler_peak` is critical — garbler embeds all weight values into proj gate truth tables. `mem_wire_labels_peak` tracks live label pressure on the evaluator.
- **Communication**: `comm_garbled_tables_bytes` (garbler streams weight-dependent proj gates) vs `comm_ot_bytes` (evaluator's token activations). This phase establishes the per-matmul communication cost that scales to 72 matmuls in full GPT-2.
- **Gates**: `gates_proj` count and `proj_avg_table_size` — each weight-activation multiply is one proj gate per CRT prime.
- **Accuracy**: `gc_matches_plaintext` must be true. `err_max_abs` measures fixed-point quantization loss only.

**Blog:** "Matrix multiplication in garbled circuits: CRT tricks and the cost of secrecy"

---

### Phase 2: Embedding Lookup

Evaluator has secret token index `i`, garbler has secret embedding table `E[50257][768]`. Must compute `E[i]` without revealing `i` to garbler or `E` to evaluator. Output stays garbled (never decoded) — flows directly into LayerNorm.

**Files:**
- `python/garbledgpt/ops/embedding.py` — `embedding_lookup(token_ids, embed_table, pos_table)`
- `rust/crates/garbledgpt-gc/src/embedding.rs`

**Privacy analysis:**
- 1-out-of-N OT alone won't work: evaluator would learn `E[i]` in the clear (leaks weights)
- Revealing the output won't work: garbler could reverse-lookup token from its own embedding table
- GC solution: output stays as garbled wire labels — neither party ever sees `E[i]`

**GC approaches (ranked by communication cost for V=50257, d=768, b=16 bits):**

| Approach | Communication | Mechanism |
|----------|--------------|-----------|
| Binary MUX tree | ~24 GB | 805M AND gates (d×b×(N-1)), impractical baseline |
| Proj gate (BMR16) | ~590 MB | 768 proj gates, each with 50257-entry truth table |
| Logrow LUT (Eurocrypt 2024) | ~77 MB | Logarithmic ciphertexts per output bit |

**Implementation plan:**
1. Start with **proj gate approach** (~590 MB) — directly supported by fancy-garbling
2. Evaluator's token index is received via OT as a single wire with modulus >=50257
3. For each of 768 embedding dimensions x each CRT prime: one proj gate where the garbler embeds its embedding table into the truth table, mapping `index -> E[index][dim] mod p`
4. Positional embedding: same approach with modulus >=1024 (much cheaper, ~12 MB)
5. Sum token + positional embeddings (free in CRT)
6. Benchmark, then evaluate if logrow optimization is needed

**Key correctness test:** Same token + same weights → GC output must match plaintext embedding exactly (bit-for-bit in fixed-point). Any mismatch = circuit bug.

**Benchmarks** (full metric suite, key focus areas for this phase):
- **Timing**: `t_garble` for generating proj gates with 50257-entry truth tables per embedding dimension. `t_ot` for the evaluator's token index. Compare total embedding time to matmul time (Phase 1) — embedding is a one-time cost per token.
- **Memory**: `mem_garbler_peak` — garbler must construct proj gate truth tables encoding the entire 50257x768 embedding table. This is the memory high-water mark for the garbler.
- **Communication**: `comm_garbled_tables_bytes` dominates (768 x num_crt_primes proj gates, each with 50257-entry truth tables). `comm_ot_bytes` for the evaluator's token index wire labels.
- **Gates**: `gates_proj` — 768 × num_crt_primes proj gates, each with 50257-entry truth tables. No AND gates unless using MUX tree.

**Blog:** "Private vocabulary: embedding lookup without revealing the token"

**References:**
- Logrow (Heath, Kolesnikov, Ng, Eurocrypt 2024): https://eprint.iacr.org/2024/369
- SHAFT private embedding protocol (NDSS 2025) — alternative secret-sharing approach

---

### Phase 3: LayerNorm

**Files:**
- `python/garbledgpt/ops/layernorm.py`
- `rust/crates/garbledgpt-gc/src/layernorm.rs`

**GC approach:**
- Mean: sum (free in CRT) + `cmul` by fixed-point 1/768
- Variance: squared differences (garbled muls) + sum (free) + `cmul` by 1/768
- **rsqrt(var + eps)**: profile the variance distribution from NumPy baseline; if it clusters in a narrow range, use a **lookup table via proj gate**. Fallback: Newton-Raphson iteration (`y_{n+1} = y_n * (3 - x * y_n^2) / 2`, ~6 garbled muls for 3 iterations)
- Affine: `cmul` by gamma (garbler's secret) + add beta

**Benchmarks** (full metric suite, key focus areas for this phase):
- **Timing**: Isolate `t_garble`/`t_eval` for each sub-operation: mean (free adds + cmul), variance (garbled muls + free adds + cmul), rsqrt (Newton iterations or lookup), affine (cmul + add). This reveals which sub-operation dominates.
- **Memory**: `mem_wire_labels_peak` during variance computation (768 squared-difference wire bundles live simultaneously).
- **Communication**: Compare rsqrt-via-lookup (large proj table, low latency) vs rsqrt-via-Newton (small tables, more rounds). This is the key trade-off.
- **Gates**: `gates_proj` for rsqrt lookup table size. If using Newton: count garbled muls per iteration × number of iterations.
- **Accuracy**: `err_max_abs` is critical here — rsqrt approximation error compounds through subsequent layers. Profile the variance input range from NumPy to validate lookup table coverage.

**Blog:** "LayerNorm in garbled circuits: taming the reciprocal square root"

---

### Phase 4: GELU Activation

**Files:**
- `python/garbledgpt/ops/gelu.py` — exact GELU + piecewise polynomial approximation
- `rust/crates/garbledgpt-gc/src/gelu.rs`

**GC approach — piecewise polynomial:**
- Profile MLP hidden activations from NumPy baseline to determine input range
- 3-piece approximation: `x < -3 → 0`, `-3 ≤ x ≤ 3 → degree-2 polynomial`, `x > 3 → x`
- Piece selection via `crt_sign` (2 comparisons)
- Polynomial eval: 2 `crt_mul` + 2 `crt_cmul` + `crt_add`
- Masking: `crt_mul` per piece
- Total: ~8-12 garbled muls per element × 3072 elements per block

**Benchmarks** (full metric suite, key focus areas for this phase):
- **Timing**: Per-element GELU cost breakdown: sign comparisons (`t_garble`/`t_eval` for crt_sign) vs polynomial evaluation vs masking. Multiply by 3072 for per-block cost.
- **Memory**: `mem_wire_labels_peak` — 3072 elements processed, but can be sequential (one at a time) to limit memory. Measure both sequential and batched modes.
- **Communication**: `comm_garbled_tables_bytes` — dominated by sign comparison gates (fractional mixed-radix decomposition). Compare 3-piece vs 5-piece approximation (more pieces = more sign gates).
- **Gates**: Breakdown by gate type: `gates_proj` (for sign evaluation) vs garbled muls (for polynomial). This determines whether sign or polynomial dominates.
- **Accuracy**: `err_max_abs` and `err_rmse` of piecewise polynomial vs true GELU. Plot error distribution — tail errors at piece boundaries matter most. Compare 3-piece vs 5-piece accuracy.

**Blog:** "Approximating GELU in garbled circuits"

---

### Phase 5: Softmax

The hardest non-linearity — requires max, exp, sum, and division.

**Files:**
- `python/garbledgpt/ops/softmax.py` — exact + Taylor exp approximation
- `rust/crates/garbledgpt-gc/src/softmax.rs`

**GC approach:**
- **Max**: L-1 calls to `crt_lt` (fractional mixed-radix decomposition)
- **Exp**: degree-3 Taylor after subtracting max (`1 + x + x²/2 + x³/6`, 3 garbled muls per element)
- **Sum**: free in CRT
- **Reciprocal**: Newton-Raphson `y_{n+1} = y_n * (2 - S * y_n)` with proj-gate initial guess (~6 garbled muls)
- **Divide**: multiply each exp by reciprocal (1 garbled mul per element)
- Total per softmax over L elements: ~(5L + 6) garbled muls + (L-1) sign comparisons

**Benchmarks** (full metric suite, key focus areas for this phase):
- **Timing**: Sub-operation breakdown: `t_max` (L-1 comparisons), `t_exp` (L Taylor evaluations), `t_reciprocal` (Newton iterations), `t_div` (L multiplications by reciprocal). Measure at L=1, L=64, L=128, L=512, L=1024 to show scaling.
- **Memory**: `mem_evaluator_peak` — all L exp results must be live simultaneously for the sum. At L=1024 with CRT bundles, this is the memory stress test.
- **Communication**: `comm_garbled_tables_bytes` — dominated by L-1 max-comparisons (each involves fractional mixed-radix decomposition = many proj gates). This is expected to be the most communication-heavy non-linear operation.
- **Gates**: Compare total non-free gates to matmul of equivalent dimension. If softmax over L=64 costs more than a 768×768 matmul, that's a key finding.
- **Accuracy**: `err_max_abs` for Taylor exp approximation (degree 3 vs degree 4). Test: does the softmax output sum to 1.0 in fixed-point? Measure deviation.

**Blog:** "Softmax in encrypted space: the most expensive operation in private attention"

---

### Phase 6: Multi-Head Attention

Composition of matmul + softmax + reshaping.

**Files:**
- `python/garbledgpt/ops/attention.py`
- `rust/crates/garbledgpt-gc/src/attention.rs`

**Operations:** QKV projection (matmul), reshape to 12 heads, scaled dot-product (matmul + `cmul` by 1/8), causal mask (replace with constant — free), softmax, value aggregation (matmul), output projection (matmul). Reshaping is metadata only — zero circuit cost.

**Benchmarks** (full metric suite, key focus areas for this phase):
- **Timing**: Sub-operation breakdown: `t_qkv_proj` (matmul), `t_score` (Q@K^T per head), `t_softmax` (per head), `t_value_agg` (attn@V per head), `t_out_proj` (matmul). Which sub-operation dominates? Measure at seq_len=1, 16, 64, 128.
- **Memory**: `mem_evaluator_peak` during attention — at seq_len=L, we have 12 heads × L×L attention score matrices simultaneously. Compare to available RAM.
- **Communication**: Sum of sub-operation communication. Present as stacked bar chart: QKV proj | score matmul | softmax | value agg | output proj.
- **Gates**: Same stacked breakdown. This reveals the attention bottleneck: is it the matmuls or the softmax?

**Blog:** "Assembling private attention: where matmul meets softmax"

---

### Phase 7: Feed-Forward Network (MLP)

Composition of matmul + GELU.

**Files:**
- `python/garbledgpt/ops/feedforward.py`
- `rust/crates/garbledgpt-gc/src/feedforward.rs`

**Cost per block:** 768×3072 matmul + 3072 GELU evaluations + 3072×768 matmul.

**Benchmarks** (full metric suite, key focus areas for this phase):
- **Timing**: Sub-operation breakdown: `t_expand_matmul` (768→3072) vs `t_gelu` (3072 elements) vs `t_project_matmul` (3072→768). The expansion matmul has 3× more multiplications than a 768×768 layer — how does this compare to GELU?
- **Memory**: `mem_wire_labels_peak` — after expansion matmul, 3072 CRT bundles are live. After GELU, same 3072. This is the widest point in the network.
- **Communication**: Compare total MLP communication to total attention communication (Phase 6). In PyTorch, MLP is ~2/3 of per-block FLOPs — does the same ratio hold for GC communication?
- **Gates**: Pie chart: expand matmul | GELU | project matmul. GELU uses fundamentally different gates (sign + polynomial) vs matmul (proj + free add).

**Blog:** "The feed-forward bottleneck: GELU expansion in garbled circuits"

---

### Phase 8: Single Transformer Block

First full composition: LN → Attention → Residual → LN → MLP → Residual.

**Files:**
- `rust/crates/garbledgpt-gc/src/block.rs`

**Key measurement:** Error accumulation through one block at Q8.8 vs Q16.16. Residual connections are free additions. This phase determines whether Q8.8 is sufficient or Q16.16 is required.

**Benchmarks** (full metric suite, key focus areas for this phase):
- **Timing**: Full block `t_total` = sum of LN1 + Attention + LN2 + MLP. Present waterfall chart showing cumulative time. Compare to `t_rust_plaintext` for the overhead ratio of a complete block.
- **Memory**: `mem_garbler_peak` and `mem_evaluator_peak` through the block. Plot memory over time (by sub-operation) to identify the peak. Can memory be reduced by streaming (discarding intermediate wire labels)?
- **Communication**: `comm_total_bytes` for one block. Multiply by 12 for estimated full-model communication. Compare to available bandwidth (e.g., 1 Gbps → how many seconds for one block?).
- **Accuracy**: **Critical phase for precision analysis.** Run at both Q8.8 and Q16.16. Report `err_max_abs` and `err_rmse` at the block output. Compare element-wise: how many values overflow at Q8.8? Plot error distribution histogram.
- **Precision decision**: If Q8.8 block output `err_max_abs` > 1.0 (in float scale), switch to Q16.16 for remaining phases.

**Blog:** "One transformer block in garbled circuits: the first full evaluation"

---

### Phase 9: Full GPT-2 Small

12 blocks + embeddings + final LayerNorm + output projection (768→50257).

**Files:**
- `python/garbledgpt/model.py` — full forward pass
- `rust/crates/garbledgpt-gc/src/model.rs`

**Key concern:** Precision accumulation over 12 layers. Profile at which layer Q8.8 diverges unacceptably. May need mixed precision (Q8.8 for some layers, Q16.16 for others).

**Benchmarks** (full metric suite, key focus areas for this phase):
- **Timing**: Cumulative `t_total` after each of 12 blocks. Plot scaling: is it linear (12× single block) or super-linear (due to growing sequence / precision issues)?
- **Memory**: Peak memory at any point during 12-block evaluation. With streaming, can we maintain constant memory (single block at a time)?
- **Communication**: Total `comm_total_bytes` for full forward pass. This is the headline number. Break down: embedding | 12 × (attention + MLP) | output projection.
- **Accuracy**: **Layer-by-layer error analysis.** After each block, compute `err_max_abs` and `err_rmse` vs float32 reference. Plot error growth curve over 12 layers. Do both Q8.8 and Q16.16. Report: top-1 logit agreement (does the highest logit match?), top-5 agreement, KL divergence of output probability distributions.

**Blog:** "12 layers of encrypted inference: scaling garbled GPT-2"

---

### Phase 10: End-to-End Benchmarking + Analysis

**Benchmark modes** (following GNN experiments pattern):
1. **Direct** — i64 plaintext (ground truth, should match NumPy bit-exact)
2. **Informer** — gate counting via `fancy-garbling::Dummy` (no crypto, gives exact gate counts + estimated communication)
3. **Streaming** — real garbler/evaluator over `swanky_channel::local_channel_pair` (wall-clock time, actual communication, peak memory)

**Metrics per operation:**
- Gate count (garbled muls, proj gates, free additions)
- Garbling time, evaluation time
- Communication bytes
- Max/mean error vs float32 baseline
- Top-k logit agreement for full model

**Estimated totals for full GPT-2 forward pass (1 token):**
- ~124M garbled multiplications
- ~238 GB communication (with secret weights, 10 CRT primes)
- This quantifies the infeasibility with current techniques — which is a valid research finding

**Benchmarks** (full metric suite — comprehensive final analysis):
- **Summary table**: Every phase's metrics side-by-side. Which operation is the bottleneck by time? By communication? By gate count?
- **Scaling projections**: Extrapolate from measured per-block costs to larger models (GPT-2 medium/large/XL, Llama-7B, Qwen3). Model parameters: layers × (attention cost + MLP cost) + embedding cost.
- **Bandwidth analysis**: At 1 Gbps, 10 Gbps, 100 Gbps network: how long does communication alone take for one forward pass?
- **Memory analysis**: Can the full model fit in RAM with streaming? What's the minimum RAM for garbler? For evaluator?
- **Accuracy summary**: Final logit comparison vs float32. Does the garbled GPT-2 produce the same top-1 token? Same top-5? KL divergence of output distributions.
- **Cost analysis**: Estimated compute cost (CPU-hours) and network cost for one forward pass. Compare to plaintext inference cost.

**Blog:** "The full picture: benchmarking garbled GPT-2 inference"

---

## Benchmark Metrics (consistent across all phases)

Every phase captures the same metric structure for cross-phase comparison.

### Timing Breakdown (all in milliseconds)

| Metric | Description |
|--------|-------------|
| `t_setup` | Circuit generation / garbled table construction (garbler side, before any input) |
| `t_ot` | Oblivious transfer for evaluator's secret inputs (evaluator's token activations) |
| `t_garbler_encode` | Garbler encodes its own inputs as wire labels |
| `t_garble` | Garbling phase — garbler generates and streams garbled gates |
| `t_eval` | Evaluation phase — evaluator decrypts garbled gates |
| `t_decode` | Output decoding (decoding table lookup for final output wires) |
| `t_total` | End-to-end wall clock time |
| `t_numpy_baseline` | Same operation in pure NumPy float32 (for overhead ratio) |
| `t_numpy_fixedpoint` | Same operation in NumPy fixed-point (for fair comparison) |
| `t_rust_plaintext` | Same operation in Rust i64 plaintext (for language overhead) |

**Overhead ratios computed automatically:**
- `overhead_vs_numpy_float = t_total / t_numpy_baseline`
- `overhead_vs_numpy_fixed = t_total / t_numpy_fixedpoint`
- `overhead_vs_rust_plain = t_total / t_rust_plaintext`

### Memory Profiling (all in bytes)

| Metric | Description |
|--------|-------------|
| `mem_garbler_peak` | Peak RSS of garbler process during the operation |
| `mem_evaluator_peak` | Peak RSS of evaluator process during the operation |
| `mem_garbler_baseline` | Garbler RSS before the operation (to compute delta) |
| `mem_evaluator_baseline` | Evaluator RSS before the operation (to compute delta) |
| `mem_garbler_delta` | `mem_garbler_peak - mem_garbler_baseline` |
| `mem_evaluator_delta` | `mem_evaluator_peak - mem_evaluator_baseline` |
| `mem_circuit_size` | Estimated in-memory size of the garbled circuit (if not streaming) |
| `mem_wire_labels` | Total memory for live wire labels at peak |

**Measurement method:** Use `std::alloc::GlobalAlloc` wrapper in Rust to track allocations, or `/proc/self/status` (Linux) / `mach_task_info` (macOS) for RSS snapshots before/after each phase.

### Communication (all in bytes)

| Metric | Description |
|--------|-------------|
| `comm_ot_bytes` | Bytes transferred during OT phase |
| `comm_garbled_tables_bytes` | Bytes for garbled gate truth tables |
| `comm_wire_labels_bytes` | Bytes for input wire labels (garbler → evaluator) |
| `comm_output_decoding_bytes` | Bytes for output decoding table |
| `comm_total_bytes` | Total bytes transferred between parties |

### Gate Counts

| Metric | Description |
|--------|-------------|
| `gates_and` | Number of AND gates (each costs 2 ciphertexts with half-gates) |
| `gates_xor` | Number of XOR gates (free, no communication) |
| `gates_proj` | Number of projection gates (truth-table-based, cost = table_size × 16 bytes) |
| `gates_proj_avg_table_size` | Average truth table size across proj gates |
| `gates_total_non_free` | Total non-free gates (`gates_and + gates_proj`) |

### Accuracy (for fixed-point vs float32)

| Metric | Description |
|--------|-------------|
| `err_max_abs` | Maximum absolute error (element-wise, fixed-point vs float32) |
| `err_mean_abs` | Mean absolute error |
| `err_max_rel` | Maximum relative error (relative to float32 magnitude) |
| `err_rmse` | Root mean squared error |
| `gc_matches_plaintext` | Boolean: does GC output match Rust plaintext bit-for-bit? (must be true) |

### Output Format

All benchmarks produce JSON with this structure:

```json
{
  "phase": 1,
  "operation": "matmul",
  "dimensions": {"M": 1, "K": 768, "N": 768},
  "precision": "Q8.8",
  "secret_weights": true,
  "iterations": 10,
  "timing_ms": {
    "setup": 120.5,
    "ot": 3400.2,
    "garbler_encode": 0.8,
    "garble": 45000.1,
    "eval": 43000.3,
    "decode": 0.1,
    "total": 91521.9,
    "numpy_float32": 0.5,
    "numpy_fixedpoint": 0.7,
    "rust_plaintext": 1.2
  },
  "memory_bytes": {
    "garbler_peak": 268435456,
    "evaluator_peak": 134217728,
    "garbler_delta": 201326592,
    "evaluator_delta": 67108864,
    "circuit_size_estimate": 0,
    "wire_labels_peak": 50331648
  },
  "communication_bytes": {
    "ot": 150000000,
    "garbled_tables": 980000000,
    "wire_labels": 2048,
    "output_decoding": 256,
    "total": 1130002304
  },
  "gate_counts": {
    "and_gates": 0,
    "xor_gates": 0,
    "proj_gates": 5898240,
    "proj_avg_table_size": 12.3,
    "total_non_free": 5898240
  },
  "accuracy": {
    "max_abs_error": 0.015,
    "mean_abs_error": 0.003,
    "max_rel_error": 0.02,
    "rmse": 0.005,
    "gc_matches_plaintext": true
  },
  "overhead_ratios": {
    "vs_numpy_float32": 183043.8,
    "vs_numpy_fixedpoint": 130745.6,
    "vs_rust_plaintext": 76268.3
  },
  "system": {
    "cpu": "Apple M1 Pro",
    "cores": 10,
    "ram_gb": 16,
    "os": "macOS 15.3"
  },
  "timestamp": "2026-02-23T12:00:00Z"
}
```

---

## Verification Plan

At each phase:

1. **NumPy baseline**: run on fixed input (e.g., tokens for "The quick brown fox"), save intermediate values
2. **Rust plaintext**: run on same fixed-point input, verify bit-exact match with NumPy
3. **GC Informer**: verify gate counts are reasonable, circuit constructs without errors
4. **GC Streaming**: verify output matches plaintext exactly (any discrepancy = circuit bug)
5. **Accuracy**: compare fixed-point output against float32 NumPy (element-wise error distribution)

End-to-end check: given the same input tokens and the same quantized weights, garbled circuit output logits must match plaintext output logits exactly. Any accuracy loss is from quantization (fixed-point), not from the garbling.

---

## Future Optimizations (post-benchmarking)

Once the baseline overhead is established:

- **PermLLM**: compute non-linear functions on randomly permuted plaintext (leaks permuted values but avoids GC for GELU/softmax)
- **Power-Softmax**: replace exp(x) with x^k in softmax (polynomial, cheap in GC — requires model retraining)
- **ReDASH**: efficient rescaling in arithmetic GC, avoiding expensive CRT-to-binary conversion
- **Mixed arithmetic/boolean**: use CRT for linear layers, binary for non-linear (ABLE framework)
- **Hardware**: AES-NI for garbling (already in swanky), SIMD for CRT operations
- **Architecture changes**: RMSNorm instead of LayerNorm (no mean), ReLU² instead of GELU (cheaper in GC)

---

## Workflow: Architect + Implementation Agent Sprints

This project follows a **TDD-driven sprint model** where the architect (Claude) directs implementation agents via `AGENTS.md`.

### Roles

- **Architect (this agent)**: Owns the plan, writes sprint instructions in `AGENTS.md`, evaluates deliverables after each sprint, decides when to advance to the next phase. Does NOT write code directly.
- **Implementation agent**: Reads `AGENTS.md`, implements the sprint objectives, writes tests first (TDD), then implementation code to make tests pass. Reports back for review.

### Sprint Cycle

```
1. Architect writes AGENTS.md with sprint objectives, acceptance criteria, and test specs
2. Implementation agent reads AGENTS.md and executes:
   a. Write failing tests first (Red)
   b. Write minimal implementation to pass tests (Green)
   c. Refactor if needed (Refactor)
3. Architect reviews:
   - All tests pass
   - Output matches expected values (cross-validated against plan)
   - No regressions on previous phases
   - Code quality and structure align with plan
4. If review passes → architect writes next sprint's AGENTS.md
5. If review fails → architect writes fix instructions in AGENTS.md
```

### AGENTS.md Format

Each sprint's `AGENTS.md` contains:

```markdown
# Sprint N: [Phase Name]

## Status: [ACTIVE | COMPLETED | BLOCKED]

## Objective
[What this sprint delivers]

## Prerequisites
[What must be done/passing before this sprint starts]

## Test Specifications (write these FIRST)
[Exact test cases with expected inputs/outputs]

## Implementation Instructions
[What to build, which files, function signatures]

## Acceptance Criteria
[How the architect will evaluate the deliverable]

## Files to Create/Modify
[Explicit list]
```

### Regression Policy

Every sprint must pass ALL previous tests. The implementation agent runs the full test suite before declaring a sprint complete. Any regression blocks the sprint.

### Repository Files

- `PLAN.md` — the full plan (this document, saved to repo root)
- `AGENTS.md` — current sprint instructions (updated by architect each sprint)
- `SPRINT_LOG.md` — cumulative log of completed sprints with results
