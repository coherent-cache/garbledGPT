use crate::fixed_point::FixedPointConfig;
use crate::gelu::gelu_fixed;
use crate::matmul::matmul_fixed;

fn add_bias(x: &mut [i64], bias: &[i64], n: usize, config: &FixedPointConfig) {
    let min_f = -(1_i64 << (config.total_bits - 1));
    let max_f = (1_i64 << (config.total_bits - 1)) - 1;
    for i in 0..x.len() {
        let b = bias[i % n];
        x[i] = ((x[i] as i128) + (b as i128)).clamp(min_f as i128, max_f as i128) as i64;
    }
}

/// Feed-forward MLP block: expand -> GELU -> project.
/// x: (L*D), w_fc: (D*4D), b_fc: (4D), w_proj: (4D*D), b_proj: (D).
pub fn feedforward_fixed(
    x: &[i64],
    l: usize,
    d: usize,
    w_fc: &[i64],
    b_fc: &[i64],
    w_proj: &[i64],
    b_proj: &[i64],
    config: &FixedPointConfig,
) -> Vec<i64> {
    let mlp_dim = 4 * d;

    // Expand: (L, D) @ (D, 4D) -> (L, 4D)
    let mut h = matmul_fixed(x, w_fc, l, d, mlp_dim, config);
    add_bias(&mut h, b_fc, mlp_dim, config);

    // GELU
    h = gelu_fixed(&h, config);

    // Project: (L, 4D) @ (4D, D) -> (L, D)
    let mut out = matmul_fixed(&h, w_proj, l, mlp_dim, d, config);
    add_bias(&mut out, b_proj, d, config);

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed_point::{float_to_fixed, Q16_16};

    #[test]
    fn feedforward_shape() {
        let cfg = &Q16_16;
        let d = 64_usize;
        let l = 4_usize;

        let x: Vec<i64> = (0..l * d).map(|i| float_to_fixed((i as f64 * 0.001).sin() * 0.1, cfg)).collect();
        let w_fc: Vec<i64> = (0..d * 4 * d).map(|i| float_to_fixed((i as f64 * 0.0003).cos() * 0.02, cfg)).collect();
        let b_fc = vec![0_i64; 4 * d];
        let w_proj: Vec<i64> = (0..4 * d * d).map(|i| float_to_fixed((i as f64 * 0.0007).sin() * 0.02, cfg)).collect();
        let b_proj = vec![0_i64; d];

        let out = feedforward_fixed(&x, l, d, &w_fc, &b_fc, &w_proj, &b_proj, cfg);
        assert_eq!(out.len(), l * d);
    }
}
