# Sprint 1.1: Matrix Multiplication

## Status: ACTIVE

## Objective

Implement fixed-point matrix multiplication in Python (NumPy) and Rust (plaintext i64). No garbled circuit code yet — this builds the plaintext reference that GC will later match bit-for-bit.

## Prerequisites

Sprint 0.1 complete. All Phase 0 tests pass.

## Approach

- Accumulate `sum(a[i,k] * b[k,j])` at full precision: int64 in Python, i128 in Rust
- Rescale once per output element (deferred rescaling) using round-half-away-from-zero, then saturate
- Must match existing `fixed_dot` rounding behavior exactly
- Do NOT use `np.round` (banker's rounding) — use the same floor/ceil logic as `fixed_mul`

## Test Specifications (write these FIRST)

### Python: `python/tests/test_matmul.py`

1. **Small known matmul**: `[[1, 2], [3, 4]] @ [[5, 6], [7, 8]]` = `[[19, 22], [43, 50]]`
   - Quantize to Q8.8, run `matmul_fixed`, dequantize, max error ≤ 0.5

2. **Matrix-vector**: `[[1, 2, 3], [4, 5, 6]] @ [[1], [1], [1]]` = `[[6], [15]]`
   - Q8.8 and Q16.16, error ≤ 0.1

3. **Identity matmul**: random (4, 768) @ I(768) ≈ original, Q8.8

4. **GPT-2 dimensions** (must not overflow or crash):
   - `(1, 768) @ (768, 768)` — RMSE < 5.0 for Q8.8, < 0.1 for Q16.16
   - `(1, 768) @ (768, 2304)`
   - `(1, 768) @ (768, 3072)`

5. **Bit-exact cross-language test**: Hardcoded int64 inputs, no float conversion. Same inputs tested in Rust — outputs must be identical.
   ```
   A (3×4): [[256, 512, -256, 128], [384, -128, 256, 0], [0, 256, 256, -384]]
   B (4×5): [[128, 256, 0, -128, 384], [256, 0, 128, 256, -256], [0, 384, -256, 128, 0], [-128, 128, 384, 0, 256]]
   config: Q8.8
   ```
   Compute expected output in the test setup, then assert both languages match it.

### Rust: `rust/crates/garbledgpt-core/src/matmul.rs` (inline `#[cfg(test)]`)

Mirror test cases 1, 2, 3, and 5 from Python. Cross-language test must produce identical integers.

## Implementation Instructions

### Python: `python/garbledgpt/ops/matmul.py`

```python
import numpy as np
from garbledgpt.fixed_point import FixedPointConfig

def matmul_fixed(a: np.ndarray, b: np.ndarray, config: FixedPointConfig) -> np.ndarray:
    """Fixed-point matrix multiply with deferred rescaling.
    a: (M, K) int64, b: (K, N) int64 → (M, N) int64.
    """
```

### Rust: `rust/crates/garbledgpt-core/src/matmul.rs`

```rust
use crate::fixed_point::FixedPointConfig;

pub fn matmul_fixed(a: &[i64], b: &[i64], m: usize, k: usize, n: usize, config: &FixedPointConfig) -> Vec<i64> {
    // a: row-major (M×K), b: row-major (K×N) → row-major (M×N)
}
```

Add `pub mod matmul;` to `lib.rs`.

## Acceptance Criteria

1. `cd python && uv run pytest tests/ -v` — all tests pass (Phase 0 + Phase 1)
2. `cd rust && cargo test -p garbledgpt-core` — all tests pass (Phase 0 + Phase 1)
3. Cross-language test produces identical int64 outputs
4. GPT-2 dimension matmuls complete without overflow
5. No regressions on Phase 0 tests

## Files to Create/Modify

- `python/garbledgpt/ops/matmul.py` (new)
- `python/tests/test_matmul.py` (new)
- `rust/crates/garbledgpt-core/src/matmul.rs` (new)
- `rust/crates/garbledgpt-core/src/lib.rs` (add `pub mod matmul;`)
