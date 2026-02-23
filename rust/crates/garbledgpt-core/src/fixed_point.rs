#[derive(Debug, Clone, Copy)]
pub struct FixedPointConfig {
    pub frac_bits: u32,
    pub total_bits: u32,
}

pub const Q8_8: FixedPointConfig = FixedPointConfig {
    frac_bits: 8,
    total_bits: 16,
};
pub const Q16_16: FixedPointConfig = FixedPointConfig {
    frac_bits: 16,
    total_bits: 32,
};

fn bounds(config: &FixedPointConfig) -> (i64, i64) {
    let max_fixed = (1_i64 << (config.total_bits - 1)) - 1;
    let min_fixed = -(1_i64 << (config.total_bits - 1));
    (min_fixed, max_fixed)
}

fn saturate(v: i64, config: &FixedPointConfig) -> i64 {
    let (min_fixed, max_fixed) = bounds(config);
    v.clamp(min_fixed, max_fixed)
}

fn round_half_away_from_zero(value: f64) -> i64 {
    if value >= 0.0 {
        (value + 0.5).floor() as i64
    } else {
        (value - 0.5).ceil() as i64
    }
}

pub fn float_to_fixed(value: f64, config: &FixedPointConfig) -> i64 {
    let scale = (1_u64 << config.frac_bits) as f64;
    let scaled = value * scale;
    saturate(round_half_away_from_zero(scaled), config)
}

pub fn fixed_to_float(fixed: i64, config: &FixedPointConfig) -> f64 {
    fixed as f64 / (1_u64 << config.frac_bits) as f64
}

pub fn fixed_mul(a: i64, b: i64, config: &FixedPointConfig) -> i64 {
    let product = (a as i128) * (b as i128);
    let scale = 1_i128 << config.frac_bits;
    let half = scale >> 1;
    let rescaled = if product >= 0 {
        (product + half) / scale
    } else {
        -(((-product) + half) / scale)
    };
    saturate(rescaled as i64, config)
}

pub fn fixed_add(a: i64, b: i64, config: &FixedPointConfig) -> i64 {
    let sum = (a as i128) + (b as i128);
    saturate(sum as i64, config)
}

pub fn fixed_dot(a: &[i64], b: &[i64], config: &FixedPointConfig) -> i64 {
    assert_eq!(
        a.len(),
        b.len(),
        "fixed_dot inputs must have the same length"
    );
    let mut acc: i128 = 0;
    for (&ai, &bi) in a.iter().zip(b.iter()) {
        acc += (ai as i128) * (bi as i128);
    }

    let scale = 1_i128 << config.frac_bits;
    let half = scale >> 1;
    let rescaled = if acc >= 0 {
        (acc + half) / scale
    } else {
        -(((-acc) + half) / scale)
    };
    saturate(rescaled as i64, config)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn max_error(values: &[f64], config: &FixedPointConfig) -> f64 {
        values
            .iter()
            .map(|v| {
                let q = float_to_fixed(*v, config);
                let dq = fixed_to_float(q, config);
                (v - dq).abs()
            })
            .fold(0.0, f64::max)
    }

    #[test]
    fn round_trip_q8_8() {
        let values = [0.0, 1.0, -1.0, 0.5, -0.5, 127.0, -128.0, 0.00390625];
        assert!(max_error(&values, &Q8_8) <= 1.0 / 256.0);
    }

    #[test]
    fn round_trip_q16_16() {
        let values = [0.0, 1.0, -1.0, 0.5, -0.5, 127.0, -128.0, 0.00390625];
        assert!(max_error(&values, &Q16_16) <= 1.0 / 65536.0);
    }

    #[test]
    fn known_q8_8_quantized_values() {
        let values = [0.0, 1.0, -1.0, 0.5, -0.5, 127.0, -128.0, 0.00390625];
        let expected = [0, 256, -256, 128, -128, 32512, -32768, 1];
        let observed: Vec<i64> = values.iter().map(|v| float_to_fixed(*v, &Q8_8)).collect();
        assert_eq!(observed, expected);
    }

    #[test]
    fn saturation_q8_8() {
        let qmax = (1_i64 << (Q8_8.total_bits - 1)) - 1;
        let qmin = -(1_i64 << (Q8_8.total_bits - 1));

        assert_eq!(float_to_fixed(200.0, &Q8_8), qmax);
        assert_eq!(float_to_fixed(128.0, &Q8_8), qmax);
        assert_eq!(float_to_fixed(-200.0, &Q8_8), qmin);
        assert_eq!(float_to_fixed(-128.5, &Q8_8), qmin);
    }

    #[test]
    fn multiplication_precision() {
        let a = float_to_fixed(3.5, &Q8_8);
        let b = float_to_fixed(2.0, &Q8_8);
        let c = fixed_mul(a, b, &Q8_8);
        assert!((fixed_to_float(c, &Q8_8) - 7.0).abs() <= 1.0 / 256.0);

        let d = float_to_fixed(-1.5, &Q8_8);
        let e = float_to_fixed(4.0, &Q8_8);
        let f = fixed_mul(d, e, &Q8_8);
        assert!((fixed_to_float(f, &Q8_8) - -6.0).abs() <= 1.0 / 256.0);
    }

    #[test]
    fn dot_product_accumulation_int64_no_overflow() {
        let n = 768;
        let a = vec![float_to_fixed(1.0, &Q16_16); n];
        let b = vec![float_to_fixed(1.0, &Q16_16); n];

        let dot = fixed_dot(&a, &b, &Q16_16);
        let dot_f = fixed_to_float(dot, &Q16_16);
        let expected = 768.0;
        assert!((dot_f - expected).abs() <= 1e-9);
    }

    #[test]
    fn array_quantization_rmse() {
        let n = 1000;
        let mut values = Vec::with_capacity(n);
        let mut state: u64 = 0x1234_5678_9abc_def0;
        for _ in 0..n {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let unit = ((state >> 11) as f64) / ((1u64 << 53) as f64);
            values.push(unit * 20.0 - 10.0);
        }

        let rmse = |cfg: &FixedPointConfig| -> f64 {
            let mut sum = 0.0;
            for &v in &values {
                let q = float_to_fixed(v, cfg);
                let dq = fixed_to_float(q, cfg);
                let e = v - dq;
                sum += e * e;
            }
            (sum / values.len() as f64).sqrt()
        };

        assert!(rmse(&Q8_8) < 0.01);
        assert!(rmse(&Q16_16) < 0.0001);
    }
}
