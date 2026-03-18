use crate::ops::{GcResult, TransformerOps};
use swanky_channel::Channel;

pub fn matmul<B, T>(
    ops: &TransformerOps<B, T>,
    b: &mut B,
    x: &[T],
    w: &[Option<i64>],
    m: usize,
    k: usize,
    n: usize,
    channel: &mut Channel,
) -> GcResult<Vec<T>>
where
    T: Clone,
{
    assert_eq!(x.len(), m * k, "x must have m*k elements");
    assert_eq!(w.len(), k * n, "w must have k*n elements");

    let mut out = Vec::with_capacity(m * n);
    for i in 0..m {
        for j in 0..n {
            let mut acc = (ops.enc)(b, 0, channel)?;
            for kk in 0..k {
                let prod = (ops.proj)(b, &x[i * k + kk], w[kk * n + j], channel)?;
                acc = (ops.add)(b, &acc, &prod, channel)?;
            }
            out.push((ops.rescale)(b, &acc, channel)?);
        }
    }
    Ok(out)
}

/// Garbled × garbled matrix multiplication.
/// Both inputs are garbled wire bundles. Uses `ops.mul` (not `ops.proj`).
/// Used for Q@K^T and attn_weights@V in attention, where both operands
/// are intermediate garbled values rather than garbler-constant weights.
///
/// x: (m*k), y: (k*n), output: (m*n). Deferred rescale after accumulation.
pub fn matmul_garbled<B, T>(
    ops: &TransformerOps<B, T>,
    b: &mut B,
    x: &[T],
    y: &[T],
    m: usize,
    k: usize,
    n: usize,
    channel: &mut Channel,
) -> GcResult<Vec<T>>
where
    T: Clone,
{
    assert_eq!(x.len(), m * k, "x must have m*k elements");
    assert_eq!(y.len(), k * n, "y must have k*n elements");

    let mut out = Vec::with_capacity(m * n);
    for i in 0..m {
        for j in 0..n {
            let mut acc = (ops.enc)(b, 0, channel)?;
            for kk in 0..k {
                let prod = (ops.mul)(b, &x[i * k + kk], &y[kk * n + j], channel)?;
                acc = (ops.add)(b, &acc, &prod, channel)?;
            }
            out.push((ops.rescale)(b, &acc, channel)?);
        }
    }
    Ok(out)
}

/// Add a bias vector to each row of a (L*d) garbled matrix.
/// bias_vals are garbler constants (encoded via ops.enc — see privacy note below).
///
/// NOTE: In a privacy-complete implementation, bias_vals are garbler-secret
/// model weights and should be encoded via garbler_input (OT). For the current
/// Informer/Dummy/plaintext backends this is functionally correct, and the gate
/// cost difference is zero (bias addition uses free CRT adds, not proj gates).
pub fn add_bias_gc<B, T: Clone>(
    ops: &TransformerOps<B, T>,
    b: &mut B,
    x: &[T],
    bias_vals: &[i64],
    l: usize,
    d: usize,
    channel: &mut Channel,
) -> GcResult<Vec<T>> {
    assert_eq!(x.len(), l * d);
    assert_eq!(bias_vals.len(), d);
    let mut out = Vec::with_capacity(l * d);
    for i in 0..l {
        for j in 0..d {
            let bias = (ops.enc)(b, bias_vals[j], channel)?;
            out.push((ops.add)(b, &x[i * d + j], &bias, channel)?);
        }
    }
    Ok(out)
}

pub fn reveal_outputs<B, T>(
    ops: &TransformerOps<B, T>,
    b: &mut B,
    ys: &[T],
    channel: &mut Channel,
) -> GcResult<Vec<Option<i64>>> {
    ys.iter().map(|y| (ops.output)(b, y, channel)).collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ops::{crt_modulus_for_k, crt_modulus_odd_10_primes, CtrRole, TransformerOps};
    use fancy_garbling::{
        dummy::Dummy, informer::Informer, AllWire, CrtBundle, Evaluator, Garbler,
    };
    use garbledgpt_core::fixed_point::{float_to_fixed, Q8_8};
    use garbledgpt_core::matmul::matmul_fixed;
    use swanky_aes_rng::AesRng;

    fn cross_language_fixture() -> (Vec<i64>, Vec<i64>, usize, usize, usize) {
        let a: [i64; 12] = [256, 512, -256, 128, 384, -128, 256, 0, 0, 256, 256, -384];
        let b: [i64; 20] = [
            128, 256, 0, -128, 384, 256, 0, 128, 256, -256, 0, 384, -256, 128, 0, -128, 128, 384,
            0, 256,
        ];
        (a.to_vec(), b.to_vec(), 3, 4, 5)
    }

    #[test]
    fn plaintext_mode_matches_core_matmul_fixed() {
        let (x, w, m, k, n) = cross_language_fixture();
        let w_opt: Vec<Option<i64>> = w.iter().copied().map(Some).collect();
        let ops = TransformerOps::plaintext(Q8_8);

        let got = Channel::with(std::io::empty(), |channel| {
            let mut b = ();
            matmul(&ops, &mut b, &x, &w_opt, m, k, n, channel)
        })
        .unwrap();

        let expected = matmul_fixed(&x, &w, m, k, n, &Q8_8);
        assert_eq!(got, expected);
    }

    #[test]
    fn dummy_crt_matches_plaintext() {
        let (x, w, m, k, n) = cross_language_fixture();
        let w_opt: Vec<Option<i64>> = w.iter().copied().map(Some).collect();
        let expected = matmul_fixed(&x, &w, m, k, n, &Q8_8);
        let modulus = crt_modulus_odd_10_primes();

        let got = Channel::with(std::io::empty(), |channel| {
            let mut dummy = Dummy::new();
            let ops = TransformerOps::crt(modulus, Q8_8.frac_bits, Q8_8.total_bits, CtrRole::Dummy);
            let encoded_x = x
                .iter()
                .map(|v| (ops.garbler_input)(&mut dummy, *v, channel))
                .collect::<GcResult<Vec<_>>>()?;
            let ys = matmul(&ops, &mut dummy, &encoded_x, &w_opt, m, k, n, channel)?;
            let opened = reveal_outputs(&ops, &mut dummy, &ys, channel)?;
            Ok(opened.into_iter().map(|v| v.unwrap()).collect::<Vec<_>>())
        })
        .unwrap();

        assert_eq!(got, expected);
    }

    #[test]
    fn small_gc_streaming_matches_plaintext() {
        let (m, k, n) = (2, 3, 4);
        let x = vec![256, 512, -256, 768, -512, 256];
        let w = vec![256, 0, -256, 512, -512, 256, 256, 0, 128, -128, 512, -256];
        let w_opt: Vec<Option<i64>> = w.iter().copied().map(Some).collect();
        let w_none = vec![None; w.len()];
        let expected = matmul_fixed(&x, &w, m, k, n, &Q8_8);
        let modulus = crt_modulus_odd_10_primes();

        let (_, ev_out) = swanky_channel::local::local_channel_pair(
            |channel| {
                let mut gb = Garbler::<_, AllWire>::new(AesRng::new(), channel)?;
                let ops =
                    TransformerOps::crt(modulus, Q8_8.frac_bits, Q8_8.total_bits, CtrRole::Garbler);

                let x_gb = x
                    .iter()
                    .map(|v| (ops.garbler_input)(&mut gb, *v, channel))
                    .collect::<GcResult<Vec<_>>>()?;
                let ys = matmul(&ops, &mut gb, &x_gb, &w_opt, m, k, n, channel)?;
                let _ = reveal_outputs(&ops, &mut gb, &ys, channel)?;
                Ok(())
            },
            |channel| {
                let mut ev = Evaluator::<AllWire>::new(channel)?;
                let ops = TransformerOps::crt_evaluator(modulus, Q8_8.frac_bits, Q8_8.total_bits);
                let factors = fancy_garbling::util::factor(modulus);
                let x_ev = (0..(m * k))
                    .map(|_| {
                        let ws = factors
                            .iter()
                            .map(|q| ev.read_wire(*q, channel))
                            .collect::<GcResult<Vec<_>>>()?;
                        Ok(CrtBundle::new(ws))
                    })
                    .collect::<GcResult<Vec<_>>>()?;
                let ys = matmul(&ops, &mut ev, &x_ev, &w_none, m, k, n, channel)?;
                let opened = reveal_outputs(&ops, &mut ev, &ys, channel)?;
                Ok(opened.into_iter().map(|v| v.unwrap()).collect::<Vec<_>>())
            },
        )
        .unwrap();

        assert_eq!(ev_out, expected);
    }

    #[test]
    fn informer_gate_count_sanity() {
        let (m, k, n) = (1, 4, 4);
        let x = vec![256, -256, 512, 0];
        let w = vec![
            256, 0, -256, 512, -512, 256, 256, 0, 128, -128, 512, -256, 0, 256, -512, 128,
        ];
        let w_opt: Vec<Option<i64>> = w.iter().copied().map(Some).collect();
        let modulus = crt_modulus_odd_10_primes();
        let num_primes = fancy_garbling::util::factor(modulus).len();

        Channel::with(std::io::empty(), |channel| {
            let mut informer = Informer::new(Dummy::new());
            let ops =
                TransformerOps::crt(modulus, Q8_8.frac_bits, Q8_8.total_bits, CtrRole::Informer);

            let x_inf = x
                .iter()
                .map(|v| (ops.garbler_input)(&mut informer, *v, channel))
                .collect::<GcResult<Vec<_>>>()?;
            let ys = matmul(&ops, &mut informer, &x_inf, &w_opt, m, k, n, channel)?;
            let _ = reveal_outputs(&ops, &mut informer, &ys, channel)?;

            let stats = informer.stats();
            // Only proj gates from multiplications (k*n per output element).
            // Rescale is now identity — no proj gates for rescale.
            let expected_proj = k * n * num_primes;
            assert_eq!(stats.num_projs(), expected_proj);
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn informer_gpt2_dims_reports_gate_count() {
        let (m, k, n) = (1, 768, 768);
        let x: Vec<i64> = (0..(m * k))
            .map(|i| float_to_fixed(((i as f64) * 0.0013 - 0.5).sin(), &Q8_8))
            .collect();
        let w_opt: Vec<Option<i64>> = (0..(k * n))
            .map(|i| Some(float_to_fixed(((i as f64) * 0.0007 + 0.3).cos() * 0.5, &Q8_8)))
            .collect();
        let modulus = crt_modulus_for_k(k, Q8_8.total_bits);
        let num_primes = fancy_garbling::util::factor(modulus).len();

        Channel::with(std::io::empty(), |channel| {
            let mut informer = Informer::new(Dummy::new());
            let ops =
                TransformerOps::crt(modulus, Q8_8.frac_bits, Q8_8.total_bits, CtrRole::Informer);

            let x_inf = x
                .iter()
                .map(|v| (ops.garbler_input)(&mut informer, *v, channel))
                .collect::<GcResult<Vec<_>>>()?;
            let ys = matmul(&ops, &mut informer, &x_inf, &w_opt, m, k, n, channel)?;
            let _ = reveal_outputs(&ops, &mut informer, &ys, channel)?;

            let stats = informer.stats();
            // Only proj gates from multiplications — no rescale gates.
            let expected_proj = k * n * num_primes;
            let comm_tables_bytes = stats.num_ciphertexts() * 16;
            assert_eq!(stats.num_projs(), expected_proj);
            assert!(comm_tables_bytes > 0);
            Ok(())
        })
        .unwrap();
    }

    #[test]
    fn matmul_garbled_matches_core_matmul_fixed() {
        // matmul_garbled (ops.mul path) must produce the same result as
        // garbledgpt_core::matmul_fixed for the same inputs.
        let cfg = Q8_8;
        let ops = TransformerOps::plaintext(cfg);
        let mut b = ();

        let (m, k, n) = (2, 3, 4);
        let x: Vec<i64> = [1.5, -0.7, 2.3, 0.1, -1.2, 3.14]
            .iter()
            .map(|v| float_to_fixed(*v, &Q8_8))
            .collect();
        let y: Vec<i64> = [0.5, -1.1, 0.8, 2.0, -0.3, 0.9, 1.7, -0.6, 0.2, -0.4, 1.3, -1.5]
            .iter()
            .map(|v| float_to_fixed(*v, &Q8_8))
            .collect();

        // GC plaintext path: matmul_garbled
        let gc_result = Channel::with(std::io::empty(), |ch| {
            matmul_garbled(&ops, &mut b, &x, &y, m, k, n, ch)
        })
        .unwrap();

        // Core reference: matmul_fixed
        let core_result = matmul_fixed(&x, &y, m, k, n, &cfg);

        assert_eq!(
            gc_result, core_result,
            "matmul_garbled plaintext must match core matmul_fixed bit-for-bit"
        );
    }

    #[test]
    fn matmul_garbled_matches_core_larger() {
        // Same test at larger dimension to stress accumulator range.
        let cfg = Q8_8;
        let ops = TransformerOps::plaintext(cfg);
        let mut b = ();

        let (m, k, n) = (1, 64, 8); // head_dim=64 typical for attention scores
        let x: Vec<i64> = (0..m * k)
            .map(|i| float_to_fixed(((i as f64) * 0.037).sin() * 0.5, &cfg))
            .collect();
        let y: Vec<i64> = (0..k * n)
            .map(|i| float_to_fixed(((i as f64) * 0.053).cos() * 0.5, &cfg))
            .collect();

        let gc_result = Channel::with(std::io::empty(), |ch| {
            matmul_garbled(&ops, &mut b, &x, &y, m, k, n, ch)
        })
        .unwrap();

        let core_result = matmul_fixed(&x, &y, m, k, n, &cfg);

        assert_eq!(
            gc_result, core_result,
            "matmul_garbled must match core at k=64"
        );
    }

    /// Fractional input values (not multiples of 256) to verify CRT rescale correctness.
    fn fractional_fixture() -> (Vec<i64>, Vec<i64>, usize, usize, usize) {
        let x_f = [1.5, -0.7, 2.3, 0.1, -1.2, 3.14];
        let w_f = [0.5, -1.1, 0.8, 2.0, -0.3, 0.9, 1.7, -0.6];
        let x: Vec<i64> = x_f.iter().map(|v| float_to_fixed(*v, &Q8_8)).collect();
        let w: Vec<i64> = w_f.iter().map(|v| float_to_fixed(*v, &Q8_8)).collect();
        (x, w, 3, 2, 4)
    }

    #[test]
    fn fractional_dummy_crt_matches_plaintext() {
        let (x, w, m, k, n) = fractional_fixture();
        let w_opt: Vec<Option<i64>> = w.iter().copied().map(Some).collect();
        let expected = matmul_fixed(&x, &w, m, k, n, &Q8_8);
        let modulus = crt_modulus_for_k(k, Q8_8.total_bits);

        let got = Channel::with(std::io::empty(), |channel| {
            let mut dummy = Dummy::new();
            let ops = TransformerOps::crt(modulus, Q8_8.frac_bits, Q8_8.total_bits, CtrRole::Dummy);
            let encoded_x = x
                .iter()
                .map(|v| (ops.garbler_input)(&mut dummy, *v, channel))
                .collect::<GcResult<Vec<_>>>()?;
            let ys = matmul(&ops, &mut dummy, &encoded_x, &w_opt, m, k, n, channel)?;
            let opened = reveal_outputs(&ops, &mut dummy, &ys, channel)?;
            Ok(opened.into_iter().map(|v| v.unwrap()).collect::<Vec<_>>())
        })
        .unwrap();

        assert_eq!(got, expected);
    }

    #[test]
    fn fractional_streaming_matches_plaintext() {
        let (x, w, m, k, n) = fractional_fixture();
        let w_opt: Vec<Option<i64>> = w.iter().copied().map(Some).collect();
        let w_none = vec![None; w.len()];
        let expected = matmul_fixed(&x, &w, m, k, n, &Q8_8);
        let modulus = crt_modulus_for_k(k, Q8_8.total_bits);

        let (_, ev_out) = swanky_channel::local::local_channel_pair(
            |channel| {
                let mut gb = Garbler::<_, AllWire>::new(AesRng::new(), channel)?;
                let ops =
                    TransformerOps::crt(modulus, Q8_8.frac_bits, Q8_8.total_bits, CtrRole::Garbler);

                let x_gb = x
                    .iter()
                    .map(|v| (ops.garbler_input)(&mut gb, *v, channel))
                    .collect::<GcResult<Vec<_>>>()?;
                let ys = matmul(&ops, &mut gb, &x_gb, &w_opt, m, k, n, channel)?;
                let _ = reveal_outputs(&ops, &mut gb, &ys, channel)?;
                Ok(())
            },
            |channel| {
                let mut ev = Evaluator::<AllWire>::new(channel)?;
                let ops = TransformerOps::crt_evaluator(modulus, Q8_8.frac_bits, Q8_8.total_bits);
                let factors = fancy_garbling::util::factor(modulus);
                let x_ev = (0..(m * k))
                    .map(|_| {
                        let ws = factors
                            .iter()
                            .map(|q| ev.read_wire(*q, channel))
                            .collect::<GcResult<Vec<_>>>()?;
                        Ok(CrtBundle::new(ws))
                    })
                    .collect::<GcResult<Vec<_>>>()?;
                let ys = matmul(&ops, &mut ev, &x_ev, &w_none, m, k, n, channel)?;
                let opened = reveal_outputs(&ops, &mut ev, &ys, channel)?;
                Ok(opened.into_iter().map(|v| v.unwrap()).collect::<Vec<_>>())
            },
        )
        .unwrap();

        assert_eq!(ev_out, expected);
    }
}
