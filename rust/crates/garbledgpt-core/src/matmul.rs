use crate::fixed_point::FixedPointConfig;

pub fn matmul_fixed(
    a: &[i64],
    b: &[i64],
    m: usize,
    k: usize,
    n: usize,
    config: &FixedPointConfig,
) -> Vec<i64> {
    assert_eq!(a.len(), m * k, "a must have m*k elements");
    assert_eq!(b.len(), k * n, "b must have k*n elements");

    let mut out = vec![0_i64; m * n];
    let scale = 1_i128 << config.frac_bits;
    let half = scale >> 1;
    let min_fixed = -(1_i128 << (config.total_bits - 1));
    let max_fixed = (1_i128 << (config.total_bits - 1)) - 1;

    for i in 0..m {
        for j in 0..n {
            let mut acc: i128 = 0;
            for kk in 0..k {
                acc += (a[i * k + kk] as i128) * (b[kk * n + j] as i128);
            }

            let rescaled = if acc >= 0 {
                (acc + half) / scale
            } else {
                -(((-acc) + half) / scale)
            };

            let saturated = rescaled.clamp(min_fixed, max_fixed);
            out[i * n + j] = saturated as i64;
        }
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixed_point::{fixed_to_float, float_to_fixed, Q16_16, Q8_8};

    fn reference_matmul(
        a: &[i64],
        b: &[i64],
        m: usize,
        k: usize,
        n: usize,
        frac_bits: u32,
    ) -> Vec<i64> {
        let mut out = vec![0_i64; m * n];
        let scale = 1_i128 << frac_bits;
        let half = scale >> 1;

        for i in 0..m {
            for j in 0..n {
                let mut acc: i128 = 0;
                for kk in 0..k {
                    acc += (a[i * k + kk] as i128) * (b[kk * n + j] as i128);
                }
                out[i * n + j] = if acc >= 0 {
                    ((acc + half) / scale) as i64
                } else {
                    (-(((-acc) + half) / scale)) as i64
                };
            }
        }
        out
    }

    #[test]
    fn small_known_matmul_q8_8() {
        let a_f = [1.0, 2.0, 3.0, 4.0];
        let b_f = [5.0, 6.0, 7.0, 8.0];
        let expected_f = [19.0, 22.0, 43.0, 50.0];

        let a: Vec<i64> = a_f.iter().map(|v| float_to_fixed(*v, &Q8_8)).collect();
        let b: Vec<i64> = b_f.iter().map(|v| float_to_fixed(*v, &Q8_8)).collect();
        let out = matmul_fixed(&a, &b, 2, 2, 2, &Q8_8);
        assert_eq!(out.len(), 4);

        for (i, &v) in out.iter().enumerate() {
            assert!((fixed_to_float(v, &Q8_8) - expected_f[i]).abs() <= 0.5);
        }
    }

    #[test]
    fn matrix_vector_q8_8_and_q16_16() {
        let a_f = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        let b_f = [1.0, 1.0, 1.0];
        let expected = [6.0, 15.0];

        for cfg in [&Q8_8, &Q16_16] {
            let a: Vec<i64> = a_f.iter().map(|v| float_to_fixed(*v, cfg)).collect();
            let b: Vec<i64> = b_f.iter().map(|v| float_to_fixed(*v, cfg)).collect();
            let out = matmul_fixed(&a, &b, 2, 3, 1, cfg);
            assert_eq!(out.len(), 2);
            for (i, &v) in out.iter().enumerate() {
                assert!((fixed_to_float(v, cfg) - expected[i]).abs() <= 0.1);
            }
        }
    }

    #[test]
    fn identity_matmul_random_q8_8() {
        let m = 4_usize;
        let k = 768_usize;
        let n = 768_usize;

        let mut state: u64 = 0xCAFE_BABE_1234_5678;
        let mut a = vec![0_i64; m * k];
        for v in &mut a {
            state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
            let unit = ((state >> 11) as f64) / ((1_u64 << 53) as f64);
            *v = float_to_fixed(unit * 4.0 - 2.0, &Q8_8);
        }

        let mut identity = vec![0_i64; k * n];
        let one = float_to_fixed(1.0, &Q8_8);
        for i in 0..k {
            identity[i * n + i] = one;
        }

        let out = matmul_fixed(&a, &identity, m, k, n, &Q8_8);
        assert_eq!(out.len(), a.len());

        for i in 0..a.len() {
            let lhs = fixed_to_float(out[i], &Q8_8);
            let rhs = fixed_to_float(a[i], &Q8_8);
            assert!((lhs - rhs).abs() <= 0.1);
        }
    }

    #[test]
    fn cross_language_bit_exact_q8_8() {
        let a: [i64; 12] = [256, 512, -256, 128, 384, -128, 256, 0, 0, 256, 256, -384];
        let b: [i64; 20] = [
            128, 256, 0, -128, 384, 256, 0, 128, 256, -256, 0, 384, -256, 128, 0, -128, 128, 384,
            0, 256,
        ];

        let expected = reference_matmul(&a, &b, 3, 4, 5, Q8_8.frac_bits);
        let out = matmul_fixed(&a, &b, 3, 4, 5, &Q8_8);
        assert_eq!(out, expected);
    }
}
