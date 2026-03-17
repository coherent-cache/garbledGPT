//! GC LayerNorm using TransformerOps.
//!
//! LayerNorm(x) = gamma * (x - mean) / sqrt(var + eps) + beta
//!
//! Gate costs per D-element vector:
//! - Mean: D-1 adds (free) + 1 cmul (free)
//! - Variance: D muls (for centered^2) + D-1 adds (free) + 1 cmul (free)
//! - rsqrt: 3 Newton iterations × 3 muls = 9 muls
//! - Normalize: D muls (centered × rsqrt_result)
//! - Affine: D cmuls (gamma, free) + D adds (beta, free)
//! Total: 2D + 9 mul operations = (2D + 9) × num_primes proj gates

use crate::ops::{GcResult, TransformerOps};
use crate::nonlinear::newton_rsqrt_step;
use swanky_channel::Channel;

/// GC LayerNorm over a D-element vector.
///
/// `gamma_vals` and `beta_vals` are the garbler's constants (model weights).
/// `rsqrt_init_fixed` is the initial guess for Newton-Raphson rsqrt.
/// `three_fixed`, `half_fixed` are constants in fixed-point representation.
pub fn layernorm_gc<B, T: Clone>(
    ops: &TransformerOps<B, T>,
    b: &mut B,
    x: &[T],
    gamma_vals: &[i64],
    beta_vals: &[i64],
    inv_d_fixed: i64,
    rsqrt_init_fixed: i64,
    three_fixed: i64,
    half_fixed: i64,
    newton_iters: usize,
    channel: &mut Channel,
) -> GcResult<Vec<T>> {
    let d = x.len();
    assert_eq!(gamma_vals.len(), d);
    assert_eq!(beta_vals.len(), d);

    // Mean: sum(x) / D
    let mut x_sum = x[0].clone();
    for i in 1..d {
        x_sum = (ops.add)(b, &x_sum, &x[i], channel)?;
    }
    // cmul by 1/D gives double-precision, rescale to single
    let mean_raw = (ops.cmul)(b, &x_sum, inv_d_fixed, channel)?;
    let mean = (ops.rescale)(b, &mean_raw, channel)?;

    // Centered: x - mean
    let neg_mean = (ops.cmul)(b, &mean, -1, channel)?;
    let mut centered = Vec::with_capacity(d);
    for i in 0..d {
        centered.push((ops.add)(b, &x[i], &neg_mean, channel)?);
    }

    // Variance: sum(centered^2) / D
    let mut var_sum = {
        let sq = (ops.mul)(b, &centered[0], &centered[0], channel)?;
        (ops.rescale)(b, &sq, channel)?
    };
    for i in 1..d {
        let sq = (ops.mul)(b, &centered[i], &centered[i], channel)?;
        let sq_r = (ops.rescale)(b, &sq, channel)?;
        var_sum = (ops.add)(b, &var_sum, &sq_r, channel)?;
    }
    let var_raw = (ops.cmul)(b, &var_sum, inv_d_fixed, channel)?;
    let var = (ops.rescale)(b, &var_raw, channel)?;

    // rsqrt(var + eps) via Newton-Raphson
    // newton_rsqrt_step already rescales internally after each mul
    let mut y = (ops.enc)(b, rsqrt_init_fixed, channel)?;
    for _ in 0..newton_iters {
        y = newton_rsqrt_step(ops, b, &var, &y, three_fixed, half_fixed, channel)?;
    }

    // Normalize: centered * rsqrt
    let mut normalized = Vec::with_capacity(d);
    for i in 0..d {
        let n = (ops.mul)(b, &centered[i], &y, channel)?;
        normalized.push((ops.rescale)(b, &n, channel)?);
    }

    // Affine: gamma * normalized + beta
    // gamma is a constant (model weight) → cmul (free in CRT, but needs rescale in plaintext)
    let mut out = Vec::with_capacity(d);
    for i in 0..d {
        let scaled_raw = (ops.cmul)(b, &normalized[i], gamma_vals[i], channel)?;
        let scaled = (ops.rescale)(b, &scaled_raw, channel)?;
        let beta_enc = (ops.enc)(b, beta_vals[i], channel)?;
        out.push((ops.add)(b, &scaled, &beta_enc, channel)?);
    }

    Ok(out)
}

/// Count the mul operations (and thus proj gates) for LayerNorm.
/// Each mul = num_primes proj gates.
pub fn layernorm_mul_count(d: usize, newton_iters: usize) -> usize {
    let variance_muls = d;          // D centered^2 multiplications
    let rsqrt_muls = 3 * newton_iters; // 3 muls per Newton iteration
    let normalize_muls = d;          // D centered × rsqrt multiplications
    variance_muls + rsqrt_muls + normalize_muls
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::TransformerOps;
    use garbledgpt_core::fixed_point::{float_to_fixed, fixed_to_float, Q16_16};
    use swanky_channel::Channel;

    #[test]
    fn layernorm_plaintext_basic() {
        let cfg = Q16_16;
        let ops = TransformerOps::plaintext(cfg);
        let mut b = ();

        let x: Vec<i64> = [1.0, 2.0, 3.0, 4.0]
            .iter()
            .map(|&v| float_to_fixed(v, &cfg))
            .collect();
        let gamma: Vec<i64> = vec![float_to_fixed(1.0, &cfg); 4];
        let beta: Vec<i64> = vec![0; 4];

        let inv_d = float_to_fixed(0.25, &cfg);
        let rsqrt_init = float_to_fixed(0.9, &cfg);
        let three = float_to_fixed(3.0, &cfg);
        let half = float_to_fixed(0.5, &cfg);

        let out = Channel::with(std::io::empty(), |ch| {
            layernorm_gc(&ops, &mut b, &x, &gamma, &beta,
                         inv_d, rsqrt_init, three, half, 3, ch)
        }).unwrap();

        let out_f: Vec<f64> = out.iter().map(|&v| fixed_to_float(v, &cfg)).collect();
        assert!(out_f[0] < -1.0, "Expected < -1.0, got {}", out_f[0]);
        assert!(out_f[3] > 1.0, "Expected > 1.0, got {}", out_f[3]);
    }

    #[test]
    fn layernorm_mul_count_gpt2() {
        // D=768, 3 Newton iterations
        let count = layernorm_mul_count(768, 3);
        // 768 (variance) + 9 (rsqrt) + 768 (normalize) = 1545
        assert_eq!(count, 1545);
    }
}
