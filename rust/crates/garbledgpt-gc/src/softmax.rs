//! GC Softmax using polynomial exp + Newton reciprocal via TransformerOps.
//!
//! Softmax(x_i) = exp(x_i - max(x)) / sum(exp(x_j - max(x)))
//!
//! Gate costs per L-element softmax:
//! - Max: (L-1) comparisons. Each comparison requires CRT→binary conversion
//!   which is extremely expensive. For L=1 (single token), max is trivial.
//! - Exp: degree-3 Taylor per element → 3 muls per element → 3L muls
//! - Sum: L-1 adds (free)
//! - Reciprocal: 3 Newton iterations × 2 muls = 6 muls
//! - Divide: L muls (exp_i × reciprocal)
//! Total (excluding max): 4L + 6 mul operations
//!
//! For L=1: softmax = 1.0 (no computation needed)

use crate::nonlinear::{newton_reciprocal_step, poly_eval};
use crate::ops::{GcResult, TransformerOps};
use swanky_channel::Channel;

/// GC softmax over L elements (without max subtraction — assumes already shifted).
/// `exp_coeffs_fixed`: Chebyshev exp polynomial coefficients [0.803, 0.962, 0.740, 0.213]
/// `two_fixed`: fixed-point encoding of 2.0
/// Returns L-element vector.
pub fn softmax_gc<B, T: Clone>(
    ops: &TransformerOps<B, T>,
    b: &mut B,
    x: &[T],
    exp_coeffs_fixed: &[i64],
    two_fixed: i64,
    reciprocal_init_fixed: i64,
    newton_iters: usize,
    channel: &mut Channel,
) -> GcResult<Vec<T>> {
    let l = x.len();

    if l == 1 {
        // Softmax of single element = 1.0
        let one = (ops.enc)(b, two_fixed / 2, channel)?; // half of two
        return Ok(vec![one]);
    }

    // Exp approximation per element
    let mut exp_vals = Vec::with_capacity(l);
    for xi in x {
        let e = poly_eval(ops, b, xi, exp_coeffs_fixed, channel)?;
        exp_vals.push((ops.rescale)(b, &e, channel)?);
    }

    // Sum of exp values (free adds)
    let mut sum_exp = exp_vals[0].clone();
    for i in 1..l {
        sum_exp = (ops.add)(b, &sum_exp, &exp_vals[i], channel)?;
    }

    // Reciprocal of sum via Newton-Raphson
    let mut recip = (ops.enc)(b, reciprocal_init_fixed, channel)?;
    for _ in 0..newton_iters {
        recip = newton_reciprocal_step(ops, b, &sum_exp, &recip, two_fixed, channel)?;
        recip = (ops.rescale)(b, &recip, channel)?;
    }

    // Divide: each exp × reciprocal
    let mut out = Vec::with_capacity(l);
    for i in 0..l {
        let r = (ops.mul)(b, &exp_vals[i], &recip, channel)?;
        out.push((ops.rescale)(b, &r, channel)?);
    }

    Ok(out)
}

/// Count mul operations for softmax over L elements.
/// Excludes max comparison (requires binary conversion, counted separately).
pub fn softmax_mul_count(l: usize, exp_degree: usize, newton_iters: usize) -> usize {
    if l <= 1 {
        return 0;
    }
    let exp_muls = l * exp_degree;           // polynomial exp per element
    let reciprocal_muls = 2 * newton_iters;  // Newton reciprocal
    let divide_muls = l;                     // exp_i × reciprocal
    exp_muls + reciprocal_muls + divide_muls
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn softmax_mul_count_values() {
        // L=1: no computation
        assert_eq!(softmax_mul_count(1, 3, 3), 0);
        // L=64: 64*3 + 6 + 64 = 262
        assert_eq!(softmax_mul_count(64, 3, 3), 262);
    }
}
