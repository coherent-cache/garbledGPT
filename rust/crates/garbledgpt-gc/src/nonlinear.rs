//! Polynomial and non-linear function evaluation using TransformerOps.
//!
//! Non-linear functions (GELU, rsqrt, exp) cannot use simple proj gates in CRT
//! because CRT residues don't correspond to the original value. Instead, we use
//! polynomial approximations evaluated via mul/cmul/add operations.

use crate::ops::{GcResult, TransformerOps};
use swanky_channel::Channel;

/// Evaluate a polynomial: c[0] + c[1]*x + c[2]*x^2 + ... + c[n]*x^n
/// using Horner's method: ((c[n]*x + c[n-1])*x + c[n-2])*x + ...
/// Cost: (degree) mul operations + (degree+1) cmul + (degree) add.
/// Each mul = num_primes proj gates.
pub fn poly_eval<B, T: Clone>(
    ops: &TransformerOps<B, T>,
    b: &mut B,
    x: &T,
    coeffs_fixed: &[i64],
    channel: &mut Channel,
) -> GcResult<T> {
    assert!(!coeffs_fixed.is_empty(), "polynomial must have at least one coefficient");

    let n = coeffs_fixed.len();
    if n == 1 {
        return (ops.enc)(b, coeffs_fixed[0], channel);
    }

    // Horner: start with c[n-1], then acc = rescale(acc * x) + c[i]
    let mut acc = (ops.enc)(b, coeffs_fixed[n - 1], channel)?;
    for i in (0..n - 1).rev() {
        // acc = rescale(acc * x)
        let product = (ops.mul)(b, &acc, x, channel)?;
        acc = (ops.rescale)(b, &product, channel)?;
        // acc = acc + c[i] (add constant)
        let ci = (ops.enc)(b, coeffs_fixed[i], channel)?;
        acc = (ops.add)(b, &acc, &ci, channel)?;
    }

    Ok(acc)
}

/// Evaluate GELU as degree-3 polynomial approximation.
/// GELU(x) ≈ 0.5*x + 0.398*x - 0.0218*x^3 ≈ 0.5*x*(1 + tanh(...))
///
/// Simplified: use a degree-5 minimax polynomial fitted to [-5, 5].
/// For gate counting, we use: GELU(x) ≈ a*x^3 + b*x^2 + c*x + d
/// Cost per element: 2 mul (for x^2 and x^3 via Horner) = 2 × num_primes proj gates.
pub fn gelu_poly<B, T: Clone>(
    ops: &TransformerOps<B, T>,
    b: &mut B,
    x: &T,
    coeffs_fixed: &[i64; 4],
    channel: &mut Channel,
) -> GcResult<T> {
    // Horner: ((a*x + b)*x + c)*x + d = coeffs [d, c, b, a]
    // The caller provides [d, c, b, a] in ascending power order
    poly_eval(ops, b, x, coeffs_fixed, channel)
}

/// Newton-Raphson iteration for reciprocal: y_{n+1} = y * (2 - x*y)
/// Each iteration costs 2 mul operations.
pub fn newton_reciprocal_step<B, T: Clone>(
    ops: &TransformerOps<B, T>,
    b: &mut B,
    x: &T,
    y: &T,
    two_fixed: i64,
    channel: &mut Channel,
) -> GcResult<T> {
    // t = rescale(x * y)
    let t_raw = (ops.mul)(b, x, y, channel)?;
    let t = (ops.rescale)(b, &t_raw, channel)?;
    // u = 2 - t
    let two = (ops.enc)(b, two_fixed, channel)?;
    let neg_t = (ops.cmul)(b, &t, -1, channel)?;
    let u = (ops.add)(b, &two, &neg_t, channel)?;
    // result = rescale(y * u)
    let r_raw = (ops.mul)(b, y, &u, channel)?;
    (ops.rescale)(b, &r_raw, channel)
}

/// Newton-Raphson iteration for rsqrt: y_{n+1} = 0.5 * y * (3 - x*y^2)
/// Each iteration costs 3 mul operations.
pub fn newton_rsqrt_step<B, T: Clone>(
    ops: &TransformerOps<B, T>,
    b: &mut B,
    x: &T,
    y: &T,
    three_fixed: i64,
    half_fixed: i64,
    channel: &mut Channel,
) -> GcResult<T> {
    // y2 = rescale(y * y)
    let y2_raw = (ops.mul)(b, y, y, channel)?;
    let y2 = (ops.rescale)(b, &y2_raw, channel)?;
    // xy2 = rescale(x * y2)
    let xy2_raw = (ops.mul)(b, x, &y2, channel)?;
    let xy2 = (ops.rescale)(b, &xy2_raw, channel)?;
    // u = 3 - xy2
    let three = (ops.enc)(b, three_fixed, channel)?;
    let neg_xy2 = (ops.cmul)(b, &xy2, -1, channel)?;
    let u = (ops.add)(b, &three, &neg_xy2, channel)?;
    // v = rescale(y * u)
    let v_raw = (ops.mul)(b, y, &u, channel)?;
    let v = (ops.rescale)(b, &v_raw, channel)?;
    // result = rescale(0.5 * v)
    let h = (ops.cmul)(b, &v, half_fixed, channel)?;
    (ops.rescale)(b, &h, channel)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::TransformerOps;
    use garbledgpt_core::fixed_point::{float_to_fixed, fixed_to_float, Q8_8};
    use swanky_channel::Channel;

    #[test]
    fn poly_eval_degree2_plaintext() {
        let cfg = Q8_8;
        let ops = TransformerOps::plaintext(cfg);
        let mut b = ();

        let coeffs = [
            float_to_fixed(1.0, &cfg),
            float_to_fixed(2.0, &cfg),
            float_to_fixed(3.0, &cfg),
        ];
        let x = float_to_fixed(2.0, &cfg);
        // p(x) = 1 + 2*x + 3*x^2, at x=2: 1 + 4 + 12 = 17
        let result = Channel::with(std::io::empty(), |ch| {
            poly_eval(&ops, &mut b, &x, &coeffs, ch)
        }).unwrap();
        let result_f = fixed_to_float(result, &cfg);
        assert!((result_f - 17.0).abs() < 0.5, "Expected ~17, got {result_f}");
    }

    #[test]
    fn gelu_poly_plaintext() {
        let cfg = Q8_8;
        let ops = TransformerOps::plaintext(cfg);
        let mut b = ();

        // Rough GELU approx: 0 + 0.898x + 0*x^2 - 0.0218*x^3
        let coeffs: [i64; 4] = [
            float_to_fixed(0.0, &cfg),
            float_to_fixed(0.898, &cfg),
            float_to_fixed(0.0, &cfg),
            float_to_fixed(-0.0218, &cfg),
        ];

        let x = float_to_fixed(1.0, &cfg);
        let result = Channel::with(std::io::empty(), |ch| {
            gelu_poly(&ops, &mut b, &x, &coeffs, ch)
        }).unwrap();
        let result_f = fixed_to_float(result, &cfg);
        assert!((result_f - 0.841).abs() < 0.2, "Expected ~0.841, got {result_f}");
    }
}
