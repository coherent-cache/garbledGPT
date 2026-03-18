//! GC GELU using polynomial approximation via TransformerOps.
//!
//! GELU(x) ≈ degree-2 minimax polynomial: 0.1483 + 0.5*x + 0.1663*x^2
//! Cost per element: 2 mul operations (for Horner evaluation of degree-2).
//! Each mul = num_primes proj gates.
//!
//! The degree-2 minimax achieves max_err=0.148, RMSE=0.103 on [-3,3],
//! which is 18x better than the naive degree-3 polynomial (0.044*x^3+0.5*x).
//! It is also 33% cheaper (2 muls vs 3 muls per element).
//!
//! For 3072 elements in GPT-2 MLP hidden layer:
//! Total: 2 × 3072 = 6144 mul operations = 6144 × num_primes proj gates.

use crate::nonlinear::poly_eval;
use crate::ops::{GcResult, TransformerOps};
use swanky_channel::Channel;

/// Apply GELU polynomial approximation to each element.
/// `coeffs_fixed`: polynomial coefficients in ascending power order [c0, c1, c2, c3]
/// representing c0 + c1*x + c2*x^2 + c3*x^3.
pub fn gelu_gc<B, T: Clone>(
    ops: &TransformerOps<B, T>,
    b: &mut B,
    x: &[T],
    coeffs_fixed: &[i64],
    channel: &mut Channel,
) -> GcResult<Vec<T>> {
    let mut out = Vec::with_capacity(x.len());
    for xi in x {
        // poly_eval already rescales after each Horner step — do NOT rescale again
        let result = poly_eval(ops, b, xi, coeffs_fixed, channel)?;
        out.push(result);
    }
    Ok(out)
}

/// Count mul operations for GELU over `n` elements with a `degree`-polynomial.
/// Horner's method: degree muls per element.
pub fn gelu_mul_count(n: usize, degree: usize) -> usize {
    n * degree
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::TransformerOps;
    use garbledgpt_core::fixed_point::{float_to_fixed, fixed_to_float, Q8_8, Q16_16};
    use swanky_channel::Channel;

    #[test]
    fn gelu_poly_plaintext() {
        let cfg = Q8_8;
        let ops = TransformerOps::plaintext(cfg);
        let mut b = ();

        let coeffs = [
            float_to_fixed(0.1483, &cfg),
            float_to_fixed(0.5, &cfg),
            float_to_fixed(0.1663, &cfg),
        ];
        let x = vec![float_to_fixed(1.0, &cfg), float_to_fixed(-1.0, &cfg)];
        let out = Channel::with(std::io::empty(), |ch| {
            gelu_gc(&ops, &mut b, &x, &coeffs, ch)
        }).unwrap();

        let out_f: Vec<f64> = out.iter().map(|&v| fixed_to_float(v, &cfg)).collect();
        assert!(out_f[0] > 0.0, "GELU(1) should be positive, got {}", out_f[0]);
    }

    #[test]
    fn gelu_small_values_nonzero() {
        // Regression test for the double-rescale bug. With the old code
        // (extra rescale after poly_eval), small input values would be
        // rescaled twice, producing 0. With the fix, they must be non-zero.
        let cfg = Q16_16;
        let ops = TransformerOps::plaintext(cfg);
        let mut b = ();

        // Small but non-zero values typical of MLP hidden activations
        let coeffs = [
            float_to_fixed(0.1483, &cfg),
            float_to_fixed(0.5, &cfg),
            float_to_fixed(0.1663, &cfg),
        ];
        let inputs = [0.01, 0.05, 0.1, 0.5, 1.0, -0.5];
        let x: Vec<i64> = inputs.iter().map(|&v| float_to_fixed(v, &cfg)).collect();

        let out = Channel::with(std::io::empty(), |ch| {
            gelu_gc(&ops, &mut b, &x, &coeffs, ch)
        })
        .unwrap();

        // Every input with |x| > 0 should produce non-zero output
        for (i, (&inp, &outp)) in inputs.iter().zip(out.iter()).enumerate() {
            let out_f = fixed_to_float(outp, &cfg);
            if inp.abs() >= 0.01 {
                assert!(
                    outp != 0,
                    "GELU({}) = 0 at Q16.16 (element {}) — double-rescale bug?",
                    inp, i
                );
                // GELU(x) ≈ 0.5x for small positive x
                if inp > 0.0 {
                    assert!(
                        out_f > 0.0,
                        "GELU({}) should be positive, got {} (element {})",
                        inp, out_f, i
                    );
                }
            }
        }
    }

    #[test]
    fn gelu_mul_count_gpt2() {
        // 3072 elements, degree-2 minimax polynomial (2 muls per element)
        let count = gelu_mul_count(3072, 2);
        assert_eq!(count, 6144);
    }
}
