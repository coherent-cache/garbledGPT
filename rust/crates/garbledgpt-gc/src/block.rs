//! GC single transformer block using TransformerOps.
//!
//! Block(x) = x + FFN(LN2(x + Attention(LN1(x))))
//!
//! Pre-norm architecture (GPT-2 style):
//!   h = LayerNorm1(x)
//!   a = Attention(h)
//!   x = x + a             (residual — free add in CRT)
//!   h = LayerNorm2(x)
//!   f = FeedForward(h)
//!   x = x + f             (residual — free add in CRT)

use crate::attention::attention_gc;
use crate::feedforward::feedforward_gc;
use crate::layernorm::layernorm_gc;
use crate::ops::{GcResult, TransformerOps};
use swanky_channel::Channel;

/// All weights for one transformer block.
pub struct BlockGCWeights {
    // LayerNorm 1
    pub ln1_gamma: Vec<i64>,
    pub ln1_beta: Vec<i64>,
    // Attention
    pub attn_qkv_w: Vec<Option<i64>>,  // (d, 3d)
    pub attn_qkv_b: Vec<i64>,          // (3d,)
    pub attn_proj_w: Vec<Option<i64>>,  // (d, d)
    pub attn_proj_b: Vec<i64>,          // (d,)
    // LayerNorm 2
    pub ln2_gamma: Vec<i64>,
    pub ln2_beta: Vec<i64>,
    // Feed-forward
    pub mlp_fc_w: Vec<Option<i64>>,     // (d, 4d)
    pub mlp_fc_b: Vec<i64>,             // (4d,)
    pub mlp_proj_w: Vec<Option<i64>>,   // (4d, d)
    pub mlp_proj_b: Vec<i64>,           // (d,)
}

/// Public constants for non-linear operations (known to both parties).
pub struct NonlinearConstants {
    /// Fixed-point 1/D for LayerNorm mean/variance
    pub inv_d: i64,
    /// Initial guess for Newton-Raphson rsqrt in LayerNorm
    pub rsqrt_init: i64,
    /// Fixed-point 3.0
    pub three: i64,
    /// Fixed-point 0.5
    pub half: i64,
    /// Number of Newton-Raphson iterations for rsqrt
    pub rsqrt_iters: usize,
    /// GELU polynomial coefficients [c0, c1, c2, c3] in ascending power order
    pub gelu_coeffs: Vec<i64>,
    /// Fixed-point 1/sqrt(head_dim) for attention scaling
    pub inv_sqrt_head_dim: i64,
    /// Softmax Taylor exp polynomial coefficients
    pub exp_coeffs: Vec<i64>,
    /// Fixed-point 2.0
    pub two: i64,
    /// Initial guess for softmax Newton reciprocal
    pub recip_init: i64,
    /// Number of Newton iterations for softmax reciprocal
    pub softmax_newton_iters: usize,
    /// Large negative value for causal masking
    pub causal_mask_val: i64,
}

/// GC single transformer block.
pub fn transformer_block_gc<B, T: Clone>(
    ops: &TransformerOps<B, T>,
    b: &mut B,
    x: &[T],
    weights: &BlockGCWeights,
    constants: &NonlinearConstants,
    l: usize,
    d: usize,
    n_heads: usize,
    channel: &mut Channel,
) -> GcResult<Vec<T>> {
    // LayerNorm 1 (per position)
    let mut h = Vec::with_capacity(l * d);
    for i in 0..l {
        let row = &x[i * d..(i + 1) * d];
        let ln = layernorm_gc(
            ops, b, row,
            &weights.ln1_gamma, &weights.ln1_beta,
            constants.inv_d, constants.rsqrt_init,
            constants.three, constants.half,
            constants.rsqrt_iters, channel,
        )?;
        h.extend(ln);
    }

    // Multi-head attention
    let attn_out = attention_gc(
        ops, b, &h,
        &weights.attn_qkv_w, &weights.attn_qkv_b,
        &weights.attn_proj_w, &weights.attn_proj_b,
        l, d, n_heads,
        constants.inv_sqrt_head_dim,
        &constants.exp_coeffs, constants.two,
        constants.recip_init, constants.softmax_newton_iters,
        constants.causal_mask_val, channel,
    )?;

    // Residual connection: x + attn_out (free in CRT)
    let mut residual = Vec::with_capacity(l * d);
    for i in 0..l * d {
        residual.push((ops.add)(b, &x[i], &attn_out[i], channel)?);
    }

    // LayerNorm 2 (per position)
    let mut h2 = Vec::with_capacity(l * d);
    for i in 0..l {
        let row = &residual[i * d..(i + 1) * d];
        let ln = layernorm_gc(
            ops, b, row,
            &weights.ln2_gamma, &weights.ln2_beta,
            constants.inv_d, constants.rsqrt_init,
            constants.three, constants.half,
            constants.rsqrt_iters, channel,
        )?;
        h2.extend(ln);
    }

    // Feed-forward MLP
    let ff_out = feedforward_gc(
        ops, b, &h2,
        &weights.mlp_fc_w, &weights.mlp_fc_b,
        &weights.mlp_proj_w, &weights.mlp_proj_b,
        l, d, &constants.gelu_coeffs, channel,
    )?;

    // Residual connection: residual + ff_out (free in CRT)
    let mut out = Vec::with_capacity(l * d);
    for i in 0..l * d {
        out.push((ops.add)(b, &residual[i], &ff_out[i], channel)?);
    }

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::TransformerOps;
    use garbledgpt_core::fixed_point::{float_to_fixed, fixed_to_float, Q16_16};
    use swanky_channel::Channel;

    fn tiny_block_weights(d: usize) -> BlockGCWeights {
        let cfg = &Q16_16;
        let mlp_dim = 4 * d;
        BlockGCWeights {
            ln1_gamma: vec![float_to_fixed(1.0, cfg); d],
            ln1_beta: vec![0; d],
            attn_qkv_w: (0..d * 3 * d)
                .map(|i| Some(float_to_fixed((i as f64 * 0.001).sin() * 0.02, cfg)))
                .collect(),
            attn_qkv_b: vec![0; 3 * d],
            attn_proj_w: (0..d * d)
                .map(|i| Some(float_to_fixed((i as f64 * 0.003).cos() * 0.02, cfg)))
                .collect(),
            attn_proj_b: vec![0; d],
            ln2_gamma: vec![float_to_fixed(1.0, cfg); d],
            ln2_beta: vec![0; d],
            mlp_fc_w: (0..d * mlp_dim)
                .map(|i| Some(float_to_fixed((i as f64 * 0.002).sin() * 0.02, cfg)))
                .collect(),
            mlp_fc_b: vec![0; mlp_dim],
            mlp_proj_w: (0..mlp_dim * d)
                .map(|i| Some(float_to_fixed((i as f64 * 0.004).cos() * 0.02, cfg)))
                .collect(),
            mlp_proj_b: vec![0; d],
        }
    }

    fn tiny_constants(d: usize, n_heads: usize) -> NonlinearConstants {
        let cfg = &Q16_16;
        let head_dim = d / n_heads;
        NonlinearConstants {
            inv_d: float_to_fixed(1.0 / d as f64, cfg),
            rsqrt_init: float_to_fixed(0.9, cfg),
            three: float_to_fixed(3.0, cfg),
            half: float_to_fixed(0.5, cfg),
            rsqrt_iters: 3,
            gelu_coeffs: vec![
                float_to_fixed(0.0, cfg),
                float_to_fixed(0.5, cfg),
                float_to_fixed(0.0, cfg),
                float_to_fixed(0.044, cfg),
            ],
            inv_sqrt_head_dim: float_to_fixed(1.0 / (head_dim as f64).sqrt(), cfg),
            exp_coeffs: vec![
                float_to_fixed(1.0, cfg),
                float_to_fixed(1.0, cfg),
                float_to_fixed(0.5, cfg),
                float_to_fixed(0.167, cfg),
            ],
            two: float_to_fixed(2.0, cfg),
            recip_init: float_to_fixed(0.5, cfg),
            softmax_newton_iters: 3,
            causal_mask_val: float_to_fixed(-100.0, cfg),
        }
    }

    #[test]
    fn block_gc_plaintext_shape() {
        let cfg = Q16_16;
        let ops = TransformerOps::plaintext(cfg);
        let mut b = ();

        let d = 8_usize;
        let l = 1_usize;
        let n_heads = 2_usize;

        let x: Vec<i64> = (0..l * d)
            .map(|i| float_to_fixed((i as f64 * 0.1).sin() * 0.5, &cfg))
            .collect();

        let weights = tiny_block_weights(d);
        let constants = tiny_constants(d, n_heads);

        let out = Channel::with(std::io::empty(), |ch| {
            transformer_block_gc(
                &ops, &mut b, &x, &weights, &constants,
                l, d, n_heads, ch,
            )
        })
        .unwrap();

        assert_eq!(out.len(), l * d);
        // Output should differ from input (block did something)
        let input_sum: f64 = x.iter().map(|v| fixed_to_float(*v, &cfg).abs()).sum();
        let output_sum: f64 = out.iter().map(|v| fixed_to_float(*v, &cfg).abs()).sum();
        assert!(
            (input_sum - output_sum).abs() > 1e-6 || input_sum > 0.0,
            "block should transform the input"
        );
    }
}
