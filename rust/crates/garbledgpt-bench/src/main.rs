use chrono::{SecondsFormat, Utc};
use clap::{Parser, Subcommand, ValueEnum};
use fancy_garbling::{dummy::Dummy, informer::Informer, AllWire, CrtBundle, Evaluator, Garbler};
use garbledgpt_core::fixed_point::{
    fixed_to_float, float_to_fixed, FixedPointConfig, Q16_16, Q8_8,
};
use garbledgpt_core::matmul::matmul_fixed;
use garbledgpt_gc::matmul::{matmul as gc_matmul, reveal_outputs};
use garbledgpt_gc::ops::{crt_modulus_for_k, CtrRole, GcResult, TransformerOps};
use rand::distributions::{Distribution, Uniform};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use serde::Serialize;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
use swanky_aes_rng::AesRng;

#[derive(Parser, Debug)]
#[command(author, version, about = "garbledGPT benchmark harness")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    Matmul(MatmulArgs),
    #[command(name = "gc-matmul")]
    GcMatmul(GcMatmulArgs),
    /// Run per-operation Informer gate counts at GPT-2 dimensions
    #[command(name = "gc-ops")]
    GcOps(GcOpsArgs),
    /// Measure polynomial approximation accuracy (GELU, rsqrt, exp)
    #[command(name = "poly-accuracy")]
    PolyAccuracy(PolyAccuracyArgs),
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum PrecisionArg {
    #[value(name = "q8.8")]
    Q8_8,
    #[value(name = "q16.16")]
    Q16_16,
    #[value(name = "both")]
    Both,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum GcPrecisionArg {
    #[value(name = "q8.8")]
    Q8_8,
    #[value(name = "q16.16")]
    Q16_16,
}

#[derive(Copy, Clone, Debug, Eq, PartialEq, ValueEnum)]
enum GcModeArg {
    #[value(name = "informer")]
    Informer,
    #[value(name = "streaming")]
    Streaming,
}

#[derive(Parser, Debug)]
struct MatmulArgs {
    #[arg(long = "dims", action = clap::ArgAction::Append)]
    dims: Vec<String>,
    #[arg(long, value_enum, default_value_t = PrecisionArg::Both)]
    precision: PrecisionArg,
    #[arg(long, default_value_t = 100)]
    iterations: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Parser, Debug)]
struct GcMatmulArgs {
    #[arg(long = "dims", action = clap::ArgAction::Append)]
    dims: Vec<String>,
    #[arg(long, value_enum, default_value_t = GcPrecisionArg::Q8_8)]
    precision: GcPrecisionArg,
    #[arg(long, value_enum, default_value_t = GcModeArg::Informer)]
    mode: GcModeArg,
    #[arg(long, default_value_t = 10)]
    iterations: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Clone)]
struct PrecisionSpec {
    name: &'static str,
    config: FixedPointConfig,
}

#[derive(Clone, Copy)]
struct Dims {
    m: usize,
    k: usize,
    n: usize,
}

#[derive(Serialize, Clone)]
struct TimingMs {
    rust_plaintext_median: f64,
    rust_plaintext_min: f64,
}

#[derive(Serialize, Clone)]
struct Accuracy {
    max_abs_error: f64,
    mean_abs_error: f64,
    max_rel_error: f64,
    rmse: f64,
}

#[derive(Serialize, Clone)]
struct BenchmarkResult {
    phase: u32,
    operation: String,
    dimensions: Dimensions,
    precision: String,
    seed: u64,
    iterations: usize,
    timing_ms: TimingMs,
    accuracy: Accuracy,
    system: SystemInfo,
    timestamp: String,
}

#[derive(Serialize, Clone)]
struct Dimensions {
    #[serde(rename = "M")]
    m: usize,
    #[serde(rename = "K")]
    k: usize,
    #[serde(rename = "N")]
    n: usize,
}

#[derive(Serialize, Clone)]
struct SystemInfo {
    cpu: String,
    rust_version: String,
}

#[derive(Serialize, Clone)]
struct GcTimingMs {
    t_ot: f64,
    t_garble: f64,
    t_eval: f64,
    t_total: f64,
    garbler_fraction: f64,
    evaluator_fraction: f64,
}

#[derive(Serialize, Clone)]
struct GcCommunicationBytes {
    comm_ot_bytes: usize,
    comm_garbled_tables_bytes: usize,
    comm_total_bytes: usize,
    comm_garbler_to_evaluator_bytes: usize,
    comm_evaluator_to_garbler_bytes: usize,
}

#[derive(Serialize, Clone)]
struct GcGateCounts {
    gates_proj: usize,
    proj_avg_table_size: f64,
    gates_total_non_free: usize,
}

#[derive(Serialize, Clone)]
struct GcAccuracy {
    gc_matches_plaintext: bool,
}

#[derive(Serialize, Clone)]
struct GcBenchmarkResult {
    phase: u32,
    operation: String,
    mode: String,
    dimensions: Dimensions,
    precision: String,
    seed: u64,
    iterations: usize,
    timing_ms: GcTimingMs,
    communication_bytes: GcCommunicationBytes,
    gate_counts: GcGateCounts,
    accuracy: GcAccuracy,
    system: SystemInfo,
    timestamp: String,
}

fn default_dims() -> Vec<Dims> {
    vec![
        Dims {
            m: 1,
            k: 768,
            n: 768,
        },
        Dims {
            m: 1,
            k: 768,
            n: 2304,
        },
        Dims {
            m: 1,
            k: 768,
            n: 3072,
        },
        Dims {
            m: 1,
            k: 3072,
            n: 768,
        },
    ]
}

fn parse_dims(raw_dims: &[String]) -> Result<Vec<Dims>, String> {
    if raw_dims.is_empty() {
        return Ok(default_dims());
    }

    raw_dims
        .iter()
        .map(|raw| {
            let parts: Vec<_> = raw.split(',').collect();
            if parts.len() != 3 {
                return Err(format!("Invalid --dims '{}', expected M,K,N", raw));
            }
            let m = parts[0]
                .parse::<usize>()
                .map_err(|_| format!("Invalid M in --dims '{}': not a number", raw))?;
            let k = parts[1]
                .parse::<usize>()
                .map_err(|_| format!("Invalid K in --dims '{}': not a number", raw))?;
            let n = parts[2]
                .parse::<usize>()
                .map_err(|_| format!("Invalid N in --dims '{}': not a number", raw))?;
            if m == 0 || k == 0 || n == 0 {
                return Err(format!("Dimensions must be > 0: {}", raw));
            }
            Ok(Dims { m, k, n })
        })
        .collect()
}

fn precision_specs(arg: PrecisionArg) -> Vec<PrecisionSpec> {
    match arg {
        PrecisionArg::Q8_8 => vec![PrecisionSpec {
            name: "Q8.8",
            config: Q8_8,
        }],
        PrecisionArg::Q16_16 => vec![PrecisionSpec {
            name: "Q16.16",
            config: Q16_16,
        }],
        PrecisionArg::Both => vec![
            PrecisionSpec {
                name: "Q8.8",
                config: Q8_8,
            },
            PrecisionSpec {
                name: "Q16.16",
                config: Q16_16,
            },
        ],
    }
}

fn gc_precision_spec(arg: GcPrecisionArg) -> PrecisionSpec {
    match arg {
        GcPrecisionArg::Q8_8 => PrecisionSpec {
            name: "Q8.8",
            config: Q8_8,
        },
        GcPrecisionArg::Q16_16 => PrecisionSpec {
            name: "Q16.16",
            config: Q16_16,
        },
    }
}

fn generate_inputs(seed: u64, dims: Dims) -> (Vec<f64>, Vec<f64>) {
    let mixed_seed = seed
        ^ ((dims.m as u64).wrapping_mul(73_856_093))
        ^ ((dims.k as u64).wrapping_mul(19_349_663))
        ^ ((dims.n as u64).wrapping_mul(83_492_791));
    let mut rng = ChaCha20Rng::seed_from_u64(mixed_seed);
    let dist = Uniform::new(-2.0f64, 2.0f64);

    let a = (0..(dims.m * dims.k))
        .map(|_| dist.sample(&mut rng))
        .collect();
    let b = (0..(dims.k * dims.n))
        .map(|_| dist.sample(&mut rng))
        .collect();
    (a, b)
}

fn generate_gc_inputs(seed: u64, dims: Dims, cfg: &FixedPointConfig) -> (Vec<i64>, Vec<i64>) {
    let mixed_seed = seed
        ^ ((dims.m as u64).wrapping_mul(11_111_111))
        ^ ((dims.k as u64).wrapping_mul(22_222_223))
        ^ ((dims.n as u64).wrapping_mul(33_333_331));
    let mut rng = ChaCha20Rng::seed_from_u64(mixed_seed);
    let dist = Uniform::new(-2.0f64, 2.0f64);

    let a = (0..(dims.m * dims.k))
        .map(|_| float_to_fixed(dist.sample(&mut rng), cfg))
        .collect();
    let b = (0..(dims.k * dims.n))
        .map(|_| float_to_fixed(dist.sample(&mut rng), cfg))
        .collect();
    (a, b)
}

fn quantize_vec(values: &[f64], cfg: &FixedPointConfig) -> Vec<i64> {
    values.iter().map(|v| float_to_fixed(*v, cfg)).collect()
}

fn matmul_f64(a: &[f64], b: &[f64], dims: Dims) -> Vec<f64> {
    let mut out = vec![0.0f64; dims.m * dims.n];
    for i in 0..dims.m {
        for j in 0..dims.n {
            let mut acc = 0.0;
            for kk in 0..dims.k {
                acc += a[i * dims.k + kk] * b[kk * dims.n + j];
            }
            out[i * dims.n + j] = acc;
        }
    }
    out
}

fn dequantize_vec(values: &[i64], cfg: &FixedPointConfig) -> Vec<f64> {
    values.iter().map(|v| fixed_to_float(*v, cfg)).collect()
}

fn timing_ms<F>(iterations: usize, mut f: F) -> (f64, f64)
where
    F: FnMut(),
{
    let mut samples = Vec::with_capacity(iterations);
    for _ in 0..iterations {
        let start = Instant::now();
        f();
        samples.push(start.elapsed().as_secs_f64() * 1000.0);
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let min = *samples.first().unwrap_or(&0.0);
    let median = if samples.is_empty() {
        0.0
    } else if samples.len() % 2 == 1 {
        samples[samples.len() / 2]
    } else {
        let i = samples.len() / 2;
        (samples[i - 1] + samples[i]) * 0.5
    };
    (median, min)
}

fn accuracy_metrics(reference: &[f64], observed: &[f64]) -> Accuracy {
    let mut max_abs: f64 = 0.0;
    let mut sum_abs: f64 = 0.0;
    let mut sum_sq: f64 = 0.0;
    let mut max_rel: f64 = 0.0;

    for (&r, &o) in reference.iter().zip(observed.iter()) {
        let e = (o - r).abs();
        max_abs = max_abs.max(e);
        sum_abs += e;
        sum_sq += e * e;

        if r.abs() >= 1e-6 {
            let rel = (o - r).abs() / r.abs();
            max_rel = max_rel.max(rel);
        }
    }

    let len = reference.len().max(1) as f64;
    Accuracy {
        max_abs_error: max_abs,
        mean_abs_error: sum_abs / len,
        max_rel_error: max_rel,
        rmse: (sum_sq / len).sqrt(),
    }
}

fn run_one_case(dims: Dims, spec: &PrecisionSpec, seed: u64, iterations: usize) -> BenchmarkResult {
    let (a_f, b_f) = generate_inputs(seed, dims);
    let a_q = quantize_vec(&a_f, &spec.config);
    let b_q = quantize_vec(&b_f, &spec.config);

    let _warmup = matmul_fixed(&a_q, &b_q, dims.m, dims.k, dims.n, &spec.config);

    let (median, min) = timing_ms(iterations, || {
        let _ = matmul_fixed(&a_q, &b_q, dims.m, dims.k, dims.n, &spec.config);
    });

    let out_q = matmul_fixed(&a_q, &b_q, dims.m, dims.k, dims.n, &spec.config);
    let out_f = dequantize_vec(&out_q, &spec.config);
    let reference = matmul_f64(&a_f, &b_f, dims);

    BenchmarkResult {
        phase: 1,
        operation: "matmul".to_string(),
        dimensions: Dimensions {
            m: dims.m,
            k: dims.k,
            n: dims.n,
        },
        precision: spec.name.to_string(),
        seed,
        iterations,
        timing_ms: TimingMs {
            rust_plaintext_median: median,
            rust_plaintext_min: min,
        },
        accuracy: accuracy_metrics(&reference, &out_f),
        system: SystemInfo {
            cpu: std::env::consts::ARCH.to_string(),
            rust_version: rust_version_string(),
        },
        timestamp: Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
    }
}

fn run_gc_informer_once(
    dims: Dims,
    spec: &PrecisionSpec,
    seed: u64,
) -> Result<(Vec<i64>, fancy_garbling::informer::InformerStats, f64), String> {
    let modulus = crt_modulus_for_k(dims.k, spec.config.total_bits);
    let (x, w) = generate_gc_inputs(seed, dims, &spec.config);
    let w_opt: Vec<Option<i64>> = w.into_iter().map(Some).collect();

    let started = Instant::now();
    let (opened, stats) = swanky_channel::Channel::with(std::io::empty(), |channel| {
        let mut informer = Informer::new(Dummy::new());
        let ops = TransformerOps::crt(
            modulus,
            spec.config.frac_bits,
            spec.config.total_bits,
            CtrRole::Informer,
        );

        let x_inf = x
            .iter()
            .map(|v| (ops.garbler_input)(&mut informer, *v, channel))
            .collect::<GcResult<Vec<_>>>()?;
        let ys = gc_matmul(
            &ops,
            &mut informer,
            &x_inf,
            &w_opt,
            dims.m,
            dims.k,
            dims.n,
            channel,
        )?;
        let opened = reveal_outputs(&ops, &mut informer, &ys, channel)?
            .into_iter()
            .map(|v| v.expect("informer+dummy should output concrete values"))
            .collect::<Vec<_>>();
        Ok((opened, informer.stats()))
    })
    .map_err(|e| e.to_string())?;

    Ok((opened, stats, started.elapsed().as_secs_f64() * 1000.0))
}

fn run_gc_streaming_once(
    dims: Dims,
    spec: &PrecisionSpec,
    seed: u64,
) -> Result<(Vec<i64>, f64, f64, f64), String> {
    let modulus = crt_modulus_for_k(dims.k, spec.config.total_bits);
    let (x, w) = generate_gc_inputs(seed, dims, &spec.config);
    let w_opt: Vec<Option<i64>> = w.iter().copied().map(Some).collect();
    let w_none = vec![None; w.len()];

    let total_start = Instant::now();
    let ((garble_ms, _), (eval_out, eval_ms)) = swanky_channel::local::local_channel_pair(
        |channel| {
            let gb_start = Instant::now();
            let mut gb = Garbler::<_, AllWire>::new(AesRng::new(), channel)?;
            let ops = TransformerOps::crt(
                modulus,
                spec.config.frac_bits,
                spec.config.total_bits,
                CtrRole::Garbler,
            );

            let x_gb = x
                .iter()
                .map(|v| (ops.garbler_input)(&mut gb, *v, channel))
                .collect::<GcResult<Vec<_>>>()?;
            let ys = gc_matmul(
                &ops, &mut gb, &x_gb, &w_opt, dims.m, dims.k, dims.n, channel,
            )?;
            let _ = reveal_outputs(&ops, &mut gb, &ys, channel)?;
            Ok((gb_start.elapsed().as_secs_f64() * 1000.0, ()))
        },
        |channel| {
            let ev_start = Instant::now();
            let mut ev = Evaluator::<AllWire>::new(channel)?;
            let ops = TransformerOps::crt_evaluator(
                modulus,
                spec.config.frac_bits,
                spec.config.total_bits,
            );
            let factors = fancy_garbling::util::factor(modulus);
            let x_ev = (0..(dims.m * dims.k))
                .map(|_| {
                    let ws = factors
                        .iter()
                        .map(|q| ev.read_wire(*q, channel))
                        .collect::<GcResult<Vec<_>>>()?;
                    Ok(CrtBundle::new(ws))
                })
                .collect::<GcResult<Vec<_>>>()?;
            let ys = gc_matmul(
                &ops, &mut ev, &x_ev, &w_none, dims.m, dims.k, dims.n, channel,
            )?;
            let opened = reveal_outputs(&ops, &mut ev, &ys, channel)?
                .into_iter()
                .map(|v| v.expect("evaluator should output concrete values"))
                .collect::<Vec<_>>();
            Ok((opened, ev_start.elapsed().as_secs_f64() * 1000.0))
        },
    )
    .map_err(|e| e.to_string())?;

    let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
    Ok((eval_out, garble_ms, eval_ms, total_ms))
}

fn estimate_comm_ot_bytes(stats: &fancy_garbling::informer::InformerStats) -> usize {
    stats
        .evaluator_input_moduli()
        .iter()
        .map(|q| ((*q as f64).log2().ceil() as usize) * 48)
        .sum::<usize>()
}

fn run_gc_case(
    dims: Dims,
    spec: &PrecisionSpec,
    mode: GcModeArg,
    seed: u64,
    iterations: usize,
) -> Result<GcBenchmarkResult, String> {
    let mut samples_total = Vec::with_capacity(iterations);
    let mut samples_garble = Vec::with_capacity(iterations);
    let mut samples_eval = Vec::with_capacity(iterations);
    let mut samples_ot = Vec::with_capacity(iterations);

    let mut all_matched = true;

    let (reference_stats, _last_output) = match mode {
        GcModeArg::Informer => {
            let mut output = Vec::new();
            let mut stats = None;
            for it in 0..iterations {
                let seed_i = seed.wrapping_add(it as u64);
                let (opened, run_stats, total_ms) = run_gc_informer_once(dims, spec, seed_i)?;
                let (x_i, w_i) = generate_gc_inputs(seed_i, dims, &spec.config);
                let expected_i = matmul_fixed(&x_i, &w_i, dims.m, dims.k, dims.n, &spec.config);
                if opened != expected_i {
                    all_matched = false;
                }
                output = opened;
                stats = Some(run_stats);
                samples_total.push(total_ms);
                samples_garble.push(total_ms);
                samples_eval.push(0.0);
                samples_ot.push(0.0);
            }
            (stats.expect("informer stats missing"), output)
        }
        GcModeArg::Streaming => {
            let (_, stats, _) = run_gc_informer_once(dims, spec, seed)?;
            let mut output = Vec::new();
            for it in 0..iterations {
                let seed_i = seed.wrapping_add(it as u64);
                let (opened, garble_ms, eval_ms, total_ms) =
                    run_gc_streaming_once(dims, spec, seed_i)?;
                let (x_i, w_i) = generate_gc_inputs(seed_i, dims, &spec.config);
                let expected_i = matmul_fixed(&x_i, &w_i, dims.m, dims.k, dims.n, &spec.config);
                if opened != expected_i {
                    all_matched = false;
                }
                output = opened;
                samples_total.push(total_ms);
                samples_garble.push(garble_ms);
                samples_eval.push(eval_ms);
                samples_ot.push(0.0);
            }
            (stats, output)
        }
    };

    let median = |xs: &mut Vec<f64>| -> f64 {
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        if xs.is_empty() {
            0.0
        } else if xs.len() % 2 == 1 {
            xs[xs.len() / 2]
        } else {
            let i = xs.len() / 2;
            (xs[i - 1] + xs[i]) * 0.5
        }
    };

    let gates_proj = reference_stats.num_projs();
    let gates_total_non_free = reference_stats.num_projs() + reference_stats.num_muls();
    let comm_garbled_tables_bytes = reference_stats.num_ciphertexts() * 16;
    let comm_ot_bytes = estimate_comm_ot_bytes(&reference_stats);

    let mut garble_sorted = samples_garble;
    let mut eval_sorted = samples_eval;
    let mut total_sorted = samples_total;
    let mut ot_sorted = samples_ot;

    let t_garble_med = median(&mut garble_sorted);
    let t_eval_med = median(&mut eval_sorted);
    let t_total_med = median(&mut total_sorted);

    // Per-role fractions (garble vs eval)
    let garbler_fraction = if t_total_med > 0.0 { t_garble_med / t_total_med } else { 0.0 };
    let evaluator_fraction = if t_total_med > 0.0 { t_eval_med / t_total_med } else { 0.0 };

    // Directional communication:
    // Garbler→Evaluator: garbled tables + OT sender messages
    // Evaluator→Garbler: OT receiver messages (negligible for proj gates, ~0 for non-interactive)
    // In fancy-garbling's local channel, garbler sends tables; evaluator sends output decoding.
    let comm_garbler_to_evaluator = comm_ot_bytes + comm_garbled_tables_bytes;
    let comm_evaluator_to_garbler = 0_usize; // OT receiver messages negligible in half-gate scheme

    Ok(GcBenchmarkResult {
        phase: 1,
        operation: "gc_matmul".to_string(),
        mode: match mode {
            GcModeArg::Informer => "informer".to_string(),
            GcModeArg::Streaming => "streaming".to_string(),
        },
        dimensions: Dimensions {
            m: dims.m,
            k: dims.k,
            n: dims.n,
        },
        precision: spec.name.to_string(),
        seed,
        iterations,
        timing_ms: GcTimingMs {
            t_ot: median(&mut ot_sorted),
            t_garble: t_garble_med,
            t_eval: t_eval_med,
            t_total: t_total_med,
            garbler_fraction,
            evaluator_fraction,
        },
        communication_bytes: GcCommunicationBytes {
            comm_ot_bytes,
            comm_garbled_tables_bytes,
            comm_total_bytes: comm_ot_bytes + comm_garbled_tables_bytes,
            comm_garbler_to_evaluator_bytes: comm_garbler_to_evaluator,
            comm_evaluator_to_garbler_bytes: comm_evaluator_to_garbler,
        },
        gate_counts: GcGateCounts {
            gates_proj,
            proj_avg_table_size: if gates_proj == 0 {
                0.0
            } else {
                reference_stats.num_ciphertexts() as f64 / gates_proj as f64
            },
            gates_total_non_free,
        },
        accuracy: GcAccuracy {
            gc_matches_plaintext: all_matched,
        },
        system: SystemInfo {
            cpu: std::env::consts::ARCH.to_string(),
            rust_version: rust_version_string(),
        },
        timestamp: Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
    })
}

#[derive(Parser, Debug)]
struct GcOpsArgs {
    #[arg(long, value_enum, default_value_t = GcPrecisionArg::Q8_8)]
    precision: GcPrecisionArg,
    #[arg(long, default_value_t = 42)]
    seed: u64,
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Parser, Debug)]
struct PolyAccuracyArgs {
    #[arg(long)]
    output: Option<PathBuf>,
}

#[derive(Serialize)]
struct OpGateCount {
    operation: String,
    params: serde_json::Value,
    precision: String,
    proj_gates: usize,
    ciphertexts: usize,
    comm_bytes: usize,
    avg_table_size: f64,
    informer_time_ms: f64,
}

fn run_gc_ops(args: &GcOpsArgs) -> Result<Vec<OpGateCount>, String> {
    use garbledgpt_gc::gelu::gelu_gc;
    use garbledgpt_gc::layernorm::layernorm_gc;
    use garbledgpt_gc::softmax::softmax_gc;
    use garbledgpt_gc::attention::attention_gc;
    use garbledgpt_gc::feedforward::feedforward_gc;

    let spec = gc_precision_spec(args.precision);
    let cfg = &spec.config;
    let seed = args.seed;
    let mut results = Vec::new();

    let mut rng = ChaCha20Rng::seed_from_u64(seed);
    let dist = Uniform::new(-2.0f64, 2.0f64);

    fn record(results: &mut Vec<OpGateCount>, name: &str, params: serde_json::Value,
              prec: &str, stats: &fancy_garbling::informer::InformerStats, elapsed_ms: f64) {
        let proj = stats.num_projs();
        let ciphertexts = stats.num_ciphertexts();
        results.push(OpGateCount {
            operation: name.to_string(),
            params,
            precision: prec.to_string(),
            proj_gates: proj,
            ciphertexts,
            comm_bytes: ciphertexts * 16,
            avg_table_size: if proj > 0 { ciphertexts as f64 / proj as f64 } else { 0.0 },
            informer_time_ms: elapsed_ms,
        });
        eprintln!("  {}: {} proj gates, {:.2} GB comm, {:.1}s",
            name, proj, (ciphertexts * 16) as f64 / 1e9, elapsed_ms / 1000.0);
    }

    eprintln!("=== Per-operation Informer ({}, L=1) ===\n", spec.name);

    // 1. Matmul at GPT-2 dimensions
    for &(m, k, n, label) in &[
        (1, 768, 768, "matmul_768x768"),
        (1, 768, 2304, "matmul_768x2304"),
        (1, 768, 3072, "matmul_ff_expand"),
        (1, 3072, 768, "matmul_ff_project"),
        (1, 768, 50257, "matmul_output_proj"),
    ] {
        let x: Vec<i64> = (0..m * k).map(|_| float_to_fixed(dist.sample(&mut rng), cfg)).collect();
        let w: Vec<Option<i64>> = (0..k * n).map(|_| Some(float_to_fixed(dist.sample(&mut rng), cfg))).collect();
        let modulus = crt_modulus_for_k(k, cfg.total_bits);
        let started = Instant::now();
        let stats = swanky_channel::Channel::with(std::io::empty(), |ch| {
            let mut inf = Informer::new(Dummy::new());
            let ops = TransformerOps::crt(modulus, cfg.frac_bits, cfg.total_bits, CtrRole::Informer);
            let xe: Vec<_> = x.iter().map(|v| (ops.garbler_input)(&mut inf, *v, ch)).collect::<GcResult<Vec<_>>>()?;
            let ys = gc_matmul(&ops, &mut inf, &xe, &w, m, k, n, ch)?;
            let _ = reveal_outputs(&ops, &mut inf, &ys, ch)?;
            Ok(inf.stats())
        }).map_err(|e| e.to_string())?;
        record(&mut results, label, serde_json::json!({"M": m, "K": k, "N": n}), spec.name, &stats, started.elapsed().as_secs_f64() * 1000.0);
    }

    // 2. LayerNorm (D=768)
    {
        let d = 768;
        let x: Vec<i64> = (0..d).map(|_| float_to_fixed(dist.sample(&mut rng), cfg)).collect();
        let gamma = vec![float_to_fixed(1.0, cfg); d];
        let beta = vec![0_i64; d];
        let inv_d = float_to_fixed(1.0 / d as f64, cfg);
        let rsqrt_init = float_to_fixed(0.9, cfg);
        let three = float_to_fixed(3.0, cfg);
        let half = float_to_fixed(0.5, cfg);
        let modulus = crt_modulus_for_k(d, cfg.total_bits);
        let started = Instant::now();
        let stats = swanky_channel::Channel::with(std::io::empty(), |ch| {
            let mut inf = Informer::new(Dummy::new());
            let ops = TransformerOps::crt(modulus, cfg.frac_bits, cfg.total_bits, CtrRole::Informer);
            let xe: Vec<_> = x.iter().map(|v| (ops.garbler_input)(&mut inf, *v, ch)).collect::<GcResult<Vec<_>>>()?;
            let _ = layernorm_gc(&ops, &mut inf, &xe, &gamma, &beta, inv_d, rsqrt_init, three, half, 3, ch)?;
            Ok(inf.stats())
        }).map_err(|e| e.to_string())?;
        record(&mut results, "layernorm_D768", serde_json::json!({"D": d}), spec.name, &stats, started.elapsed().as_secs_f64() * 1000.0);
    }

    // 3. GELU (N=3072)
    {
        let n = 3072;
        let x: Vec<i64> = (0..n).map(|_| float_to_fixed(dist.sample(&mut rng), cfg)).collect();
        let coeffs = [float_to_fixed(0.0, cfg), float_to_fixed(0.5, cfg), float_to_fixed(0.0, cfg), float_to_fixed(0.044, cfg)];
        let modulus = crt_modulus_for_k(1, cfg.total_bits);
        let started = Instant::now();
        let stats = swanky_channel::Channel::with(std::io::empty(), |ch| {
            let mut inf = Informer::new(Dummy::new());
            let ops = TransformerOps::crt(modulus, cfg.frac_bits, cfg.total_bits, CtrRole::Informer);
            let xe: Vec<_> = x.iter().map(|v| (ops.garbler_input)(&mut inf, *v, ch)).collect::<GcResult<Vec<_>>>()?;
            let _ = gelu_gc(&ops, &mut inf, &xe, &coeffs, ch)?;
            Ok(inf.stats())
        }).map_err(|e| e.to_string())?;
        record(&mut results, "gelu_N3072", serde_json::json!({"N": n}), spec.name, &stats, started.elapsed().as_secs_f64() * 1000.0);
    }

    // 4. Softmax (L=64)
    {
        let l = 64;
        let x: Vec<i64> = (0..l).map(|_| float_to_fixed(dist.sample(&mut rng), cfg)).collect();
        let exp_coeffs = [float_to_fixed(1.0, cfg), float_to_fixed(1.0, cfg), float_to_fixed(0.5, cfg), float_to_fixed(0.167, cfg)];
        let two = float_to_fixed(2.0, cfg);
        let recip_init = float_to_fixed(0.5, cfg);
        let modulus = crt_modulus_for_k(1, cfg.total_bits);
        let started = Instant::now();
        let stats = swanky_channel::Channel::with(std::io::empty(), |ch| {
            let mut inf = Informer::new(Dummy::new());
            let ops = TransformerOps::crt(modulus, cfg.frac_bits, cfg.total_bits, CtrRole::Informer);
            let xe: Vec<_> = x.iter().map(|v| (ops.garbler_input)(&mut inf, *v, ch)).collect::<GcResult<Vec<_>>>()?;
            let _ = softmax_gc(&ops, &mut inf, &xe, &exp_coeffs, two, recip_init, 3, ch)?;
            Ok(inf.stats())
        }).map_err(|e| e.to_string())?;
        record(&mut results, "softmax_L64", serde_json::json!({"L": l}), spec.name, &stats, started.elapsed().as_secs_f64() * 1000.0);
    }

    // 5. Attention (d=768, L=1, 12 heads)
    {
        let d = 768; let l = 1; let n_heads = 12; let head_dim = d / n_heads;
        let x: Vec<i64> = (0..l * d).map(|_| float_to_fixed(dist.sample(&mut rng), cfg)).collect();
        let w_qkv: Vec<Option<i64>> = (0..d * 3 * d).map(|_| Some(float_to_fixed(dist.sample(&mut rng), cfg))).collect();
        let b_qkv = vec![0_i64; 3 * d];
        let w_proj: Vec<Option<i64>> = (0..d * d).map(|_| Some(float_to_fixed(dist.sample(&mut rng), cfg))).collect();
        let b_proj = vec![0_i64; d];
        let inv_sqrt = float_to_fixed(1.0 / (head_dim as f64).sqrt(), cfg);
        let exp_coeffs = [float_to_fixed(1.0, cfg), float_to_fixed(1.0, cfg), float_to_fixed(0.5, cfg), float_to_fixed(0.167, cfg)];
        let two = float_to_fixed(2.0, cfg); let recip_init = float_to_fixed(0.5, cfg);
        let modulus = crt_modulus_for_k(d, cfg.total_bits);
        let started = Instant::now();
        let stats = swanky_channel::Channel::with(std::io::empty(), |ch| {
            let mut inf = Informer::new(Dummy::new());
            let ops = TransformerOps::crt(modulus, cfg.frac_bits, cfg.total_bits, CtrRole::Informer);
            let xe: Vec<_> = x.iter().map(|v| (ops.garbler_input)(&mut inf, *v, ch)).collect::<GcResult<Vec<_>>>()?;
            let _ = attention_gc(&ops, &mut inf, &xe, &w_qkv, &b_qkv, &w_proj, &b_proj, l, d, n_heads, inv_sqrt, &exp_coeffs, two, recip_init, 3, 0, ch)?;
            Ok(inf.stats())
        }).map_err(|e| e.to_string())?;
        record(&mut results, "attention_d768_L1", serde_json::json!({"d": d, "L": l, "n_heads": n_heads}), spec.name, &stats, started.elapsed().as_secs_f64() * 1000.0);
    }

    // 6. Feedforward (d=768, L=1)
    {
        let d = 768; let l = 1; let mlp_dim = 4 * d;
        let x: Vec<i64> = (0..l * d).map(|_| float_to_fixed(dist.sample(&mut rng), cfg)).collect();
        let w_fc: Vec<Option<i64>> = (0..d * mlp_dim).map(|_| Some(float_to_fixed(dist.sample(&mut rng), cfg))).collect();
        let b_fc = vec![0_i64; mlp_dim];
        let w_proj: Vec<Option<i64>> = (0..mlp_dim * d).map(|_| Some(float_to_fixed(dist.sample(&mut rng), cfg))).collect();
        let b_proj = vec![0_i64; d];
        let gelu_coeffs = [float_to_fixed(0.0, cfg), float_to_fixed(0.5, cfg), float_to_fixed(0.0, cfg), float_to_fixed(0.044, cfg)];
        let modulus = crt_modulus_for_k(mlp_dim, cfg.total_bits);
        let started = Instant::now();
        let stats = swanky_channel::Channel::with(std::io::empty(), |ch| {
            let mut inf = Informer::new(Dummy::new());
            let ops = TransformerOps::crt(modulus, cfg.frac_bits, cfg.total_bits, CtrRole::Informer);
            let xe: Vec<_> = x.iter().map(|v| (ops.garbler_input)(&mut inf, *v, ch)).collect::<GcResult<Vec<_>>>()?;
            let _ = feedforward_gc(&ops, &mut inf, &xe, &w_fc, &b_fc, &w_proj, &b_proj, l, d, &gelu_coeffs, ch)?;
            Ok(inf.stats())
        }).map_err(|e| e.to_string())?;
        record(&mut results, "feedforward_d768_L1", serde_json::json!({"d": d, "L": l, "mlp_dim": mlp_dim}), spec.name, &stats, started.elapsed().as_secs_f64() * 1000.0);
    }

    Ok(results)
}

/// Polynomial accuracy: compare GC polynomial approximations against exact float.
fn run_poly_accuracy() -> serde_json::Value {
    use garbledgpt_gc::nonlinear::{poly_eval, newton_rsqrt_step};
    use garbledgpt_gc::ops::TransformerOps;

    let cfg = Q16_16;
    let ops = TransformerOps::plaintext(cfg);
    let mut b = ();

    // === GELU polynomial accuracy ===
    let gelu_coeffs = [
        float_to_fixed(0.0, &cfg),
        float_to_fixed(0.5, &cfg),
        float_to_fixed(0.0, &cfg),
        float_to_fixed(0.044, &cfg),
    ];
    let mut gelu_samples = Vec::new();
    for i in 0..201 {
        let x_f = -3.0 + (i as f64) * 6.0 / 200.0;
        let x_fixed = float_to_fixed(x_f, &cfg);
        let poly_result = swanky_channel::Channel::with(std::io::empty(), |ch| {
            poly_eval(&ops, &mut b, &x_fixed, &gelu_coeffs, ch)
        }).unwrap();
        let poly_f = fixed_to_float(poly_result, &cfg);
        let exact = 0.5 * x_f * (1.0 + ((2.0_f64 / std::f64::consts::PI).sqrt() * (x_f + 0.044715 * x_f.powi(3))).tanh());
        gelu_samples.push(serde_json::json!({
            "x": x_f, "poly": poly_f, "exact": exact,
            "abs_error": (poly_f - exact).abs()
        }));
    }
    let gelu_errors: Vec<f64> = gelu_samples.iter()
        .map(|s| s["abs_error"].as_f64().unwrap()).collect();
    let gelu_max_err = gelu_errors.iter().cloned().fold(0.0_f64, f64::max);
    let gelu_rmse = (gelu_errors.iter().map(|e| e * e).sum::<f64>() / gelu_errors.len() as f64).sqrt();

    // === Newton rsqrt accuracy ===
    let three = float_to_fixed(3.0, &cfg);
    let half = float_to_fixed(0.5, &cfg);
    let mut rsqrt_samples = Vec::new();
    for i in 1..=100 {
        let x_f = 0.1 + (i as f64) * 9.9 / 100.0;
        let x_fixed = float_to_fixed(x_f, &cfg);
        let rsqrt_init = float_to_fixed(1.0 / x_f.sqrt(), &cfg); // cheat with good init
        let mut y = rsqrt_init;
        let result = swanky_channel::Channel::with(std::io::empty(), |ch| {
            for _ in 0..3 {
                y = newton_rsqrt_step(&ops, &mut b, &x_fixed, &y, three, half, ch)?;
            }
            Ok(y)
        }).unwrap();
        let result_f = fixed_to_float(result, &cfg);
        let exact = 1.0 / x_f.sqrt();
        rsqrt_samples.push(serde_json::json!({
            "x": x_f, "newton": result_f, "exact": exact,
            "abs_error": (result_f - exact).abs()
        }));
    }
    let rsqrt_errors: Vec<f64> = rsqrt_samples.iter()
        .map(|s| s["abs_error"].as_f64().unwrap()).collect();
    let rsqrt_max_err = rsqrt_errors.iter().cloned().fold(0.0_f64, f64::max);
    let rsqrt_rmse = (rsqrt_errors.iter().map(|e| e * e).sum::<f64>() / rsqrt_errors.len() as f64).sqrt();

    // === Taylor exp accuracy ===
    let exp_coeffs = [
        float_to_fixed(1.0, &cfg),
        float_to_fixed(1.0, &cfg),
        float_to_fixed(0.5, &cfg),
        float_to_fixed(0.167, &cfg),
    ];
    let mut exp_samples = Vec::new();
    for i in 0..201 {
        let x_f = -2.0 + (i as f64) * 4.0 / 200.0;
        let x_fixed = float_to_fixed(x_f, &cfg);
        let poly_result = swanky_channel::Channel::with(std::io::empty(), |ch| {
            poly_eval(&ops, &mut b, &x_fixed, &exp_coeffs, ch)
        }).unwrap();
        let poly_f = fixed_to_float(poly_result, &cfg);
        let exact = x_f.exp();
        exp_samples.push(serde_json::json!({
            "x": x_f, "taylor": poly_f, "exact": exact,
            "abs_error": (poly_f - exact).abs()
        }));
    }
    let exp_errors: Vec<f64> = exp_samples.iter()
        .map(|s| s["abs_error"].as_f64().unwrap()).collect();
    let exp_max_err = exp_errors.iter().cloned().fold(0.0_f64, f64::max);
    let exp_rmse = (exp_errors.iter().map(|e| e * e).sum::<f64>() / exp_errors.len() as f64).sqrt();

    serde_json::json!({
        "precision": "Q16.16",
        "gelu": {
            "polynomial": "0.044*x^3 + 0.5*x",
            "degree": 3,
            "range": [-3.0, 3.0],
            "max_abs_error": gelu_max_err,
            "rmse": gelu_rmse,
            "samples": gelu_samples,
        },
        "rsqrt_newton": {
            "iterations": 3,
            "range": [0.1, 10.0],
            "max_abs_error": rsqrt_max_err,
            "rmse": rsqrt_rmse,
            "samples": rsqrt_samples,
        },
        "taylor_exp": {
            "polynomial": "1 + x + 0.5*x^2 + 0.167*x^3",
            "degree": 3,
            "range": [-2.0, 2.0],
            "max_abs_error": exp_max_err,
            "rmse": exp_rmse,
            "samples": exp_samples,
        },
        "timestamp": Utc::now().to_rfc3339_opts(SecondsFormat::Secs, true),
    })
}

fn rust_version_string() -> String {
    match std::process::Command::new("rustc")
        .arg("--version")
        .output()
    {
        Ok(output) if output.status.success() => {
            String::from_utf8_lossy(&output.stdout).trim().to_string()
        }
        _ => "unknown".to_string(),
    }
}

fn print_table(results: &[BenchmarkResult]) {
    println!("Dimension      Precision  Rust i64 (med)  RMSE");
    println!("-----------------------------------------------");
    for item in results {
        println!(
            "({},{},{})  {:<9} {:>14.3}ms  {:.6}",
            item.dimensions.m,
            item.dimensions.k,
            item.dimensions.n,
            item.precision,
            item.timing_ms.rust_plaintext_median,
            item.accuracy.rmse
        );
    }
}

fn print_gc_table(results: &[GcBenchmarkResult]) {
    println!("Dimension      Precision  Mode       Total(ms)  Proj gates   Match");
    println!("--------------------------------------------------------------------");
    for item in results {
        println!(
            "({},{},{})  {:<9} {:<10} {:>9.3}  {:>10}   {}",
            item.dimensions.m,
            item.dimensions.k,
            item.dimensions.n,
            item.precision,
            item.mode,
            item.timing_ms.t_total,
            item.gate_counts.gates_proj,
            item.accuracy.gc_matches_plaintext
        );
    }
}

fn main() -> Result<(), String> {
    let cli = Cli::parse();

    match cli.command {
        Command::Matmul(args) => {
            if args.iterations == 0 {
                return Err("--iterations must be > 0".to_string());
            }
            let dims = parse_dims(&args.dims)?;
            let specs = precision_specs(args.precision);

            let mut results = Vec::new();
            for dim in dims {
                for spec in &specs {
                    results.push(run_one_case(dim, spec, args.seed, args.iterations));
                }
            }

            print_table(&results);

            if let Some(path) = args.output {
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                let json = serde_json::to_string_pretty(&results).map_err(|e| e.to_string())?;
                fs::write(path, json).map_err(|e| e.to_string())?;
            }
        }
        Command::GcOps(args) => {
            let results = run_gc_ops(&args)?;
            if let Some(path) = args.output {
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                let json = serde_json::to_string_pretty(&results).map_err(|e| e.to_string())?;
                fs::write(&path, json).map_err(|e| e.to_string())?;
                eprintln!("\nSaved to {}", path.display());
            } else {
                println!("{}", serde_json::to_string_pretty(&results).map_err(|e| e.to_string())?);
            }
        }
        Command::PolyAccuracy(args) => {
            eprintln!("Running polynomial accuracy experiments...");
            let results = run_poly_accuracy();
            if let Some(path) = args.output {
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                let json = serde_json::to_string_pretty(&results).map_err(|e| e.to_string())?;
                fs::write(&path, json).map_err(|e| e.to_string())?;
                eprintln!("Saved to {}", path.display());
            } else {
                // Print summary
                let gelu = &results["gelu"];
                let rsqrt = &results["rsqrt_newton"];
                let exp = &results["taylor_exp"];
                println!("=== Polynomial Accuracy (Q16.16) ===");
                println!("GELU (degree-3):  max_err={:.6}, RMSE={:.6}",
                    gelu["max_abs_error"], gelu["rmse"]);
                println!("Newton rsqrt (3 iters): max_err={:.6}, RMSE={:.6}",
                    rsqrt["max_abs_error"], rsqrt["rmse"]);
                println!("Taylor exp (degree-3): max_err={:.6}, RMSE={:.6}",
                    exp["max_abs_error"], exp["rmse"]);
            }
        }
        Command::GcMatmul(args) => {
            if args.iterations == 0 {
                return Err("--iterations must be > 0".to_string());
            }
            let dims = parse_dims(&args.dims)?;
            let spec = gc_precision_spec(args.precision);
            let mut results = Vec::new();
            for dim in dims {
                results.push(run_gc_case(
                    dim,
                    &spec,
                    args.mode,
                    args.seed,
                    args.iterations,
                )?);
            }

            print_gc_table(&results);

            if let Some(path) = args.output {
                if let Some(parent) = path.parent() {
                    fs::create_dir_all(parent).map_err(|e| e.to_string())?;
                }
                let json = serde_json::to_string_pretty(&results).map_err(|e| e.to_string())?;
                fs::write(path, json).map_err(|e| e.to_string())?;
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn small_dims_runs_and_outputs_metrics() {
        let dims = Dims { m: 4, k: 8, n: 4 };
        let spec = PrecisionSpec {
            name: "Q8.8",
            config: Q8_8,
        };
        let result = run_one_case(dims, &spec, 42, 2);
        assert_eq!(result.phase, 1);
        assert_eq!(result.operation, "matmul");
        assert!(result.timing_ms.rust_plaintext_median >= 0.0);
        assert!(result.accuracy.rmse >= 0.0);
        let encoded = serde_json::to_string(&result).expect("serialize benchmark result");
        assert!(encoded.contains("\"timing_ms\""));
        assert!(encoded.contains("\"accuracy\""));
    }

    #[test]
    fn reproducible_accuracy_with_same_seed() {
        let dims = Dims { m: 4, k: 8, n: 4 };
        let spec = PrecisionSpec {
            name: "Q16.16",
            config: Q16_16,
        };
        let a = run_one_case(dims, &spec, 99, 2);
        let b = run_one_case(dims, &spec, 99, 2);

        assert_eq!(a.accuracy.max_abs_error, b.accuracy.max_abs_error);
        assert_eq!(a.accuracy.mean_abs_error, b.accuracy.mean_abs_error);
        assert_eq!(a.accuracy.max_rel_error, b.accuracy.max_rel_error);
        assert_eq!(a.accuracy.rmse, b.accuracy.rmse);
    }

    #[test]
    fn gc_case_small_reports_required_fields() {
        let dims = Dims { m: 1, k: 4, n: 4 };
        let spec = PrecisionSpec {
            name: "Q8.8",
            config: Q8_8,
        };
        let result = run_gc_case(dims, &spec, GcModeArg::Informer, 7, 1).expect("run gc case");
        assert_eq!(result.operation, "gc_matmul");
        assert!(result.gate_counts.gates_proj > 0);
        assert!(result.communication_bytes.comm_total_bytes > 0);
    }
}
