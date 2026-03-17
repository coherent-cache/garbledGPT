use crate::fixed_point::FixedPointConfig;

/// Fixed-point GELU via float conversion (reference implementation).
/// GC version will use piecewise polynomial.
pub fn gelu_fixed(x: &[i64], config: &FixedPointConfig) -> Vec<i64> {
    let scale = (1_u64 << config.frac_bits) as f64;
    let min_f = -(1_i64 << (config.total_bits - 1));
    let max_f = (1_i64 << (config.total_bits - 1)) - 1;
    let sqrt_2_over_pi = (2.0_f64 / std::f64::consts::PI).sqrt();

    x.iter()
        .map(|&v| {
            let x_f = v as f64 / scale;
            let gelu = 0.5 * x_f * (1.0 + (sqrt_2_over_pi * (x_f + 0.044715 * x_f.powi(3))).tanh());
            let result = (gelu * scale).round() as i64;
            result.clamp(min_f, max_f)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed_point::{float_to_fixed, fixed_to_float, Q16_16};

    #[test]
    fn gelu_known_values() {
        let cfg = &Q16_16;
        let x: Vec<i64> = [0.0, 3.0, -3.0, 1.0]
            .iter()
            .map(|&v| float_to_fixed(v, cfg))
            .collect();
        let out = gelu_fixed(&x, cfg);
        let out_f: Vec<f64> = out.iter().map(|&v| fixed_to_float(v, cfg)).collect();

        assert!(out_f[0].abs() < 0.01); // GELU(0) = 0
        assert!((out_f[1] - 2.996).abs() < 0.01); // GELU(3) ≈ 2.996
        assert!(out_f[2].abs() < 0.02); // GELU(-3) ≈ -0.004
        assert!((out_f[3] - 0.841).abs() < 0.01); // GELU(1) ≈ 0.841
    }
}
