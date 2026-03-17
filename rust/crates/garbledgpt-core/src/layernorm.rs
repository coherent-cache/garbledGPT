use crate::fixed_point::FixedPointConfig;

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

fn saturate(v: i128, config: &FixedPointConfig) -> i64 {
    let min_f = -(1_i128 << (config.total_bits - 1));
    let max_f = (1_i128 << (config.total_bits - 1)) - 1;
    v.clamp(min_f, max_f) as i64
}

/// Fixed-point LayerNorm over a D-element vector.
/// x, gamma, beta are all D-element slices of fixed-point values.
/// Returns D-element Vec.
pub fn layernorm_fixed(
    x: &[i64],
    gamma: &[i64],
    beta: &[i64],
    config: &FixedPointConfig,
    eps: f64,
) -> Vec<i64> {
    let d = x.len();
    assert_eq!(gamma.len(), d);
    assert_eq!(beta.len(), d);

    let d_i128 = d as i128;

    // Mean
    let x_sum: i128 = x.iter().map(|&v| v as i128).sum();
    let mean = if x_sum >= 0 {
        (x_sum + d_i128 / 2) / d_i128
    } else {
        -(((-x_sum) + d_i128 / 2) / d_i128)
    };

    // Centered + variance
    let centered: Vec<i128> = x.iter().map(|&v| v as i128 - mean).collect();
    let sq_rescaled: Vec<i64> = centered
        .iter()
        .map(|&c| rescale_and_saturate(c * c, config))
        .collect();
    let var_sum: i128 = sq_rescaled.iter().map(|&v| v as i128).sum();
    let var = if var_sum >= 0 {
        (var_sum + d_i128 / 2) / d_i128
    } else {
        -(((-var_sum) + d_i128 / 2) / d_i128)
    };

    // rsqrt(var + eps) via float conversion (reference implementation)
    let scale = (1_u64 << config.frac_bits) as f64;
    let var_float = var as f64 / scale;
    let rsqrt_float = 1.0 / (var_float + eps).sqrt();
    let rsqrt_fixed = (rsqrt_float * scale).round() as i64;
    let min_f = -(1_i64 << (config.total_bits - 1));
    let max_f = (1_i64 << (config.total_bits - 1)) - 1;
    let rsqrt_fixed = rsqrt_fixed.clamp(min_f, max_f);

    // Normalize: centered * rsqrt
    let normalized: Vec<i64> = centered
        .iter()
        .map(|&c| rescale_and_saturate(c * rsqrt_fixed as i128, config))
        .collect();

    // Affine: gamma * normalized + beta
    normalized
        .iter()
        .zip(gamma.iter())
        .zip(beta.iter())
        .map(|((&n, &g), &b)| {
            let scaled = rescale_and_saturate(n as i128 * g as i128, config);
            saturate(scaled as i128 + b as i128, config)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed_point::{float_to_fixed, fixed_to_float, Q16_16};

    #[test]
    fn basic_normalization() {
        let cfg = &Q16_16;
        let x: Vec<i64> = [1.0, 2.0, 3.0, 4.0]
            .iter()
            .map(|&v| float_to_fixed(v, cfg))
            .collect();
        let gamma: Vec<i64> = vec![float_to_fixed(1.0, cfg); 4];
        let beta: Vec<i64> = vec![float_to_fixed(0.0, cfg); 4];
        let out = layernorm_fixed(&x, &gamma, &beta, cfg, 1e-5);

        let out_float: Vec<f64> = out.iter().map(|&v| fixed_to_float(v, cfg)).collect();
        assert!(out_float[0] < -1.0);
        assert!(out_float[1] < 0.0);
        assert!(out_float[2] > 0.0);
        assert!(out_float[3] > 1.0);
        assert!(out_float.iter().sum::<f64>().abs() < 0.1);
    }
}
