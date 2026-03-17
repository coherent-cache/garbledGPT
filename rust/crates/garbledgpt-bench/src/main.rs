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
