use clap::{Parser, Subcommand, ValueEnum};
use chrono::{SecondsFormat, Utc};
use garbledgpt_core::fixed_point::{fixed_to_float, float_to_fixed, FixedPointConfig, Q16_16, Q8_8};
use garbledgpt_core::matmul::matmul_fixed;
use rand::distributions::{Distribution, Uniform};
use rand::SeedableRng;
use rand_chacha::ChaCha20Rng;
use serde::Serialize;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

#[derive(Parser, Debug)]
#[command(author, version, about = "garbledGPT benchmark harness")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand, Debug)]
enum Command {
    Matmul(MatmulArgs),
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

fn default_dims() -> Vec<Dims> {
    vec![
        Dims { m: 1, k: 768, n: 768 },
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

fn generate_inputs(seed: u64, dims: Dims) -> (Vec<f64>, Vec<f64>) {
    let mixed_seed = seed
        ^ ((dims.m as u64).wrapping_mul(73_856_093))
        ^ ((dims.k as u64).wrapping_mul(19_349_663))
        ^ ((dims.n as u64).wrapping_mul(83_492_791));
    let mut rng = ChaCha20Rng::seed_from_u64(mixed_seed);
    let dist = Uniform::new(-2.0f64, 2.0f64);

    let a = (0..(dims.m * dims.k)).map(|_| dist.sample(&mut rng)).collect();
    let b = (0..(dims.k * dims.n)).map(|_| dist.sample(&mut rng)).collect();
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

fn rust_version_string() -> String {
    match std::process::Command::new("rustc").arg("--version").output() {
        Ok(output) if output.status.success() => String::from_utf8_lossy(&output.stdout).trim().to_string(),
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
}
