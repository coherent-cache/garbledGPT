use crate::fixed_point::{float_to_fixed, FixedPointConfig};
use crate::matmul::matmul_fixed;
use crate::softmax::softmax_fixed;

fn rescale_and_saturate(acc: i128, config: &FixedPointConfig) -> i64 {
    let scale = 1_i128 << config.frac_bits;
    let half = scale >> 1;
    let rescaled = if acc >= 0 {
        (acc + half) / scale
    } else {
        -(((-acc) + half) / scale)
    };
    let min_f = -(1_i128 << (config.total_bits - 1));
    let max_f = (1_i128 << (config.total_bits - 1)) - 1;
    rescaled.clamp(min_f, max_f) as i64
}

fn add_bias(x: &mut [i64], bias: &[i64], n: usize, config: &FixedPointConfig) {
    let min_f = -(1_i64 << (config.total_bits - 1));
    let max_f = (1_i64 << (config.total_bits - 1)) - 1;
    for i in 0..x.len() {
        let b = bias[i % n];
        x[i] = ((x[i] as i128) + (b as i128)).clamp(min_f as i128, max_f as i128) as i64;
    }
}

/// Multi-head causal self-attention in fixed-point.
/// x: (L*D) row-major, w_qkv: (D*3D), b_qkv: (3D), w_proj: (D*D), b_proj: (D).
pub fn attention_fixed(
    x: &[i64],
    l: usize,
    d: usize,
    w_qkv: &[i64],
    b_qkv: &[i64],
    w_proj: &[i64],
    b_proj: &[i64],
    n_heads: usize,
    config: &FixedPointConfig,
) -> Vec<i64> {
    let head_dim = d / n_heads;
    let min_f = -(1_i64 << (config.total_bits - 1));
    let max_f = (1_i64 << (config.total_bits - 1)) - 1;

    // QKV projection: (L, D) @ (D, 3D) -> (L, 3D)
    let mut qkv = matmul_fixed(x, w_qkv, l, d, 3 * d, config);
    add_bias(&mut qkv, b_qkv, 3 * d, config);

    // Split Q, K, V
    let mut q = vec![0_i64; l * d];
    let mut k = vec![0_i64; l * d];
    let mut v = vec![0_i64; l * d];
    for i in 0..l {
        for j in 0..d {
            q[i * d + j] = qkv[i * 3 * d + j];
            k[i * d + j] = qkv[i * 3 * d + d + j];
            v[i * d + j] = qkv[i * 3 * d + 2 * d + j];
        }
    }

    // Scale factor: 1/sqrt(head_dim)
    let inv_sqrt_d = float_to_fixed(1.0 / (head_dim as f64).sqrt(), config);

    // Per-head attention
    let mut concat = vec![0_i64; l * d];
    for h in 0..n_heads {
        let h_off = h * head_dim;

        // Extract head slices: (L, head_dim)
        let mut q_h = vec![0_i64; l * head_dim];
        let mut k_h = vec![0_i64; l * head_dim];
        let mut v_h = vec![0_i64; l * head_dim];
        for i in 0..l {
            for j in 0..head_dim {
                q_h[i * head_dim + j] = q[i * d + h_off + j];
                k_h[i * head_dim + j] = k[i * d + h_off + j];
                v_h[i * head_dim + j] = v[i * d + h_off + j];
            }
        }

        // Scores: Q_h @ K_h^T -> (L, L)
        // K_h is (L, head_dim), need (head_dim, L) transpose
        let mut k_h_t = vec![0_i64; head_dim * l];
        for i in 0..l {
            for j in 0..head_dim {
                k_h_t[j * l + i] = k_h[i * head_dim + j];
            }
        }
        let mut scores = matmul_fixed(&q_h, &k_h_t, l, head_dim, l, config);

        // Scale by 1/sqrt(d)
        for s in scores.iter_mut() {
            *s = rescale_and_saturate(*s as i128 * inv_sqrt_d as i128, config);
        }

        // Causal mask
        if l > 1 {
            for i in 0..l {
                for j in (i + 1)..l {
                    scores[i * l + j] = min_f;
                }
            }
        }

        // Softmax per row
        let mut attn_weights = vec![0_i64; l * l];
        for i in 0..l {
            let row = softmax_fixed(&scores[i * l..(i + 1) * l], config);
            attn_weights[i * l..(i + 1) * l].copy_from_slice(&row);
        }

        // Value aggregation: (L, L) @ (L, head_dim) -> (L, head_dim)
        let out_h = matmul_fixed(&attn_weights, &v_h, l, l, head_dim, config);

        // Copy to concat output
        for i in 0..l {
            for j in 0..head_dim {
                concat[i * d + h_off + j] = out_h[i * head_dim + j];
            }
        }
    }

    // Output projection: (L, D) @ (D, D) -> (L, D)
    let mut out = matmul_fixed(&concat, w_proj, l, d, d, config);
    add_bias(&mut out, b_proj, d, config);

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed_point::{float_to_fixed, Q16_16};

    #[test]
    fn attention_shape() {
        let cfg = &Q16_16;
        let d = 64_usize;
        let l = 4_usize;
        let n_heads = 4_usize;

        let x: Vec<i64> = (0..l * d).map(|i| float_to_fixed((i as f64 * 0.001).sin() * 0.1, cfg)).collect();
        let w_qkv: Vec<i64> = (0..d * 3 * d).map(|i| float_to_fixed((i as f64 * 0.0003).cos() * 0.02, cfg)).collect();
        let b_qkv = vec![0_i64; 3 * d];
        let w_proj: Vec<i64> = (0..d * d).map(|i| float_to_fixed((i as f64 * 0.0007).sin() * 0.02, cfg)).collect();
        let b_proj = vec![0_i64; d];

        let out = attention_fixed(&x, l, d, &w_qkv, &b_qkv, &w_proj, &b_proj, n_heads, cfg);
        assert_eq!(out.len(), l * d);
    }
}
