//! GC feed-forward MLP block using TransformerOps.
//!
//! FFN(x) = project(GELU(expand(x)))
//!   expand: (L, D) @ (D, 4D) + bias → (L, 4D)
//!   GELU:   degree-3 polynomial per element → (L, 4D)
//!   project: (L, 4D) @ (4D, D) + bias → (L, D)
//!
//! Gate costs per block (D=768):
//! - Expand matmul: L × D × 4D × num_primes_d proj gates
//! - GELU: L × 4D × 3 × num_primes_d mul gates (degree-3 Horner)
//! - Project matmul: L × 4D × D × num_primes_mlp proj gates
//!   (num_primes_mlp may differ from num_primes_d because inner dim = 4D = 3072)

use crate::gelu::gelu_gc;
use crate::matmul::{add_bias_gc, matmul};
use crate::ops::{GcResult, TransformerOps};
use swanky_channel::Channel;

/// GC feed-forward MLP block.
///
/// - `x`: (L * d) garbled input
/// - `w_fc`: (d * mlp_dim) expand weights (Some for garbler, None for evaluator)
/// - `b_fc`: (mlp_dim,) expand bias
/// - `w_proj`: (mlp_dim * d) project weights
/// - `b_proj`: (d,) project bias
/// - `gelu_coeffs`: polynomial coefficients for GELU approximation — public
pub fn feedforward_gc<B, T: Clone>(
    ops: &TransformerOps<B, T>,
    b: &mut B,
    x: &[T],
    w_fc: &[Option<i64>],
    b_fc: &[i64],
    w_proj: &[Option<i64>],
    b_proj: &[i64],
    l: usize,
    d: usize,
    gelu_coeffs: &[i64],
    channel: &mut Channel,
) -> GcResult<Vec<T>> {
    let mlp_dim = 4 * d;

    // Expand: (L, d) @ (d, 4d) = (L, 4d)
    let expanded = matmul(ops, b, x, w_fc, l, d, mlp_dim, channel)?;
    let expanded = add_bias_gc(ops, b, &expanded, b_fc, l, mlp_dim, channel)?;

    // GELU activation
    let activated = gelu_gc(ops, b, &expanded, gelu_coeffs, channel)?;

    // Project: (L, 4d) @ (4d, d) = (L, d)
    let projected = matmul(ops, b, &activated, w_proj, l, mlp_dim, d, channel)?;
    let out = add_bias_gc(ops, b, &projected, b_proj, l, d, channel)?;

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::TransformerOps;
    use garbledgpt_core::fixed_point::{float_to_fixed, fixed_to_float, Q16_16};
    use swanky_channel::Channel;

    #[test]
    fn feedforward_gc_output_bounded() {
        // Verify feedforward produces non-zero, bounded output.
        // Exact match with core isn't possible because GELU implementations
        // differ (polynomial approx vs float conversion). But output must be
        // in-range and non-trivial.
        let cfg = Q16_16;
        let ops = TransformerOps::plaintext(cfg);
        let mut b = ();

        let d = 16_usize;
        let l = 1_usize;
        let mlp_dim = 4 * d;
        let max_f = (1_i64 << (cfg.total_bits - 1)) - 1;
        let min_f = -(1_i64 << (cfg.total_bits - 1));

        // Realistic-ish input magnitudes
        let x: Vec<i64> = (0..l * d)
            .map(|i| float_to_fixed((i as f64 * 0.1).sin() * 0.5, &cfg))
            .collect();
        let w_fc: Vec<Option<i64>> = (0..d * mlp_dim)
            .map(|i| Some(float_to_fixed((i as f64 * 0.003).cos() * 0.02, &cfg)))
            .collect();
        let b_fc = vec![0_i64; mlp_dim];
        let w_proj: Vec<Option<i64>> = (0..mlp_dim * d)
            .map(|i| Some(float_to_fixed((i as f64 * 0.007).sin() * 0.02, &cfg)))
            .collect();
        let b_proj = vec![0_i64; d];

        let gelu_coeffs = [
            float_to_fixed(0.0, &cfg),
            float_to_fixed(0.5, &cfg),
            float_to_fixed(0.0, &cfg),
            float_to_fixed(0.044, &cfg),
        ];

        let out = Channel::with(std::io::empty(), |ch| {
            feedforward_gc(
                &ops, &mut b, &x, &w_fc, &b_fc, &w_proj, &b_proj,
                l, d, &gelu_coeffs, ch,
            )
        })
        .unwrap();

        assert_eq!(out.len(), l * d);
        // Must be non-zero
        let any_nonzero = out.iter().any(|&v| v != 0);
        assert!(any_nonzero, "feedforward output is all zeros");
        // Must be within fixed-point range (not saturated everywhere)
        let all_saturated = out.iter().all(|&v| v == max_f || v == min_f);
        assert!(!all_saturated, "feedforward output is all saturated");
    }

    #[test]
    fn feedforward_gc_plaintext_shape() {
        let cfg = Q16_16;
        let ops = TransformerOps::plaintext(cfg);
        let mut b = ();

        let d = 8_usize;
        let l = 2_usize;
        let mlp_dim = 4 * d;

        let x: Vec<i64> = (0..l * d)
            .map(|i| float_to_fixed((i as f64 * 0.01).sin() * 0.1, &cfg))
            .collect();
        let w_fc: Vec<Option<i64>> = (0..d * mlp_dim)
            .map(|i| Some(float_to_fixed((i as f64 * 0.003).cos() * 0.02, &cfg)))
            .collect();
        let b_fc = vec![0_i64; mlp_dim];
        let w_proj: Vec<Option<i64>> = (0..mlp_dim * d)
            .map(|i| Some(float_to_fixed((i as f64 * 0.007).sin() * 0.02, &cfg)))
            .collect();
        let b_proj = vec![0_i64; d];

        // GELU coefficients: degree-3 polynomial [c0, c1, c2, c3]
        // GELU(x) ≈ 0 + 0.5x + 0*x^2 + 0.044*x^3
        let gelu_coeffs = [
            float_to_fixed(0.0, &cfg),
            float_to_fixed(0.5, &cfg),
            float_to_fixed(0.0, &cfg),
            float_to_fixed(0.044, &cfg),
        ];

        let out = Channel::with(std::io::empty(), |ch| {
            feedforward_gc(
                &ops, &mut b, &x, &w_fc, &b_fc, &w_proj, &b_proj,
                l, d, &gelu_coeffs, ch,
            )
        })
        .unwrap();

        assert_eq!(out.len(), l * d);
        // Output should be non-trivial
        let sum: f64 = out.iter().map(|v| fixed_to_float(*v, &cfg).abs()).sum();
        assert!(sum > 0.0, "feedforward output should be non-zero");
    }
}
