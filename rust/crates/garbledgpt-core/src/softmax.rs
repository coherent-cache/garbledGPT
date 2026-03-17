use crate::fixed_point::FixedPointConfig;

/// Fixed-point softmax via float conversion (reference implementation).
/// GC version will use Taylor exp + Newton reciprocal.
pub fn softmax_fixed(x: &[i64], config: &FixedPointConfig) -> Vec<i64> {
    let scale = (1_u64 << config.frac_bits) as f64;
    let min_f = -(1_i64 << (config.total_bits - 1));
    let max_f = (1_i64 << (config.total_bits - 1)) - 1;

    // Convert to float
    let x_float: Vec<f64> = x.iter().map(|&v| v as f64 / scale).collect();

    // Subtract max for stability
    let x_max = x_float.iter().cloned().fold(f64::NEG_INFINITY, f64::max);
    let exp_x: Vec<f64> = x_float.iter().map(|&v| (v - x_max).exp()).collect();
    let sum_exp: f64 = exp_x.iter().sum();

    exp_x
        .iter()
        .map(|&e| {
            let prob = e / sum_exp;
            let result = (prob * scale).round() as i64;
            result.clamp(min_f, max_f)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed_point::{float_to_fixed, fixed_to_float, Q16_16};

    #[test]
    fn softmax_sums_to_one() {
        let cfg = &Q16_16;
        let x: Vec<i64> = [1.0, 2.0, 3.0]
            .iter()
            .map(|&v| float_to_fixed(v, cfg))
            .collect();
        let out = softmax_fixed(&x, cfg);
        let sum: f64 = out.iter().map(|&v| fixed_to_float(v, cfg)).sum();
        assert!((sum - 1.0).abs() < 0.01);
    }
}
