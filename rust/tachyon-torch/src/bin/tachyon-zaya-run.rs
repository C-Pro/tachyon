//! Load + TTFT + decode benchmark of the ZAYA torch port on the released
//! checkpoint, with interleaved arms in one process.
//!
//! ```text
//! TACHYON_TORCH_DEVICE=cuda TACHYON_PROMPT_LEN=128,1024 TACHYON_TOKENS=128 \
//!   TACHYON_BENCH_REPS=5 cargo run --release -p tachyon-torch --bin tachyon-zaya-run
//! ```
//!
//! Env: `TACHYON_ZAYA_DIR` (default `~/.cache/zaya1.5-8b-diffusion`),
//! `TACHYON_TORCH_DEVICE` (cpu | cuda[:N] | mps; default cuda when present),
//! `TACHYON_PROMPT_LEN` (comma list, default 128; each length runs on the one
//! loaded model), `TACHYON_PROMPT_IDS` (`;`-separated id lists instead),
//! `TACHYON_TOKENS` (decode steps, default 64), `TACHYON_BENCH_REPS` (default
//! 5), `TACHYON_BENCH_ARMS` (comma list of `eager`, `graph`, `eager+fused`,
//! `graph+fused`; default `eager,graph`, the graph arms only where the device
//! and build can capture one; `+fused` is `at::rms_norm`, which moves the
//! numerics), `TACHYON_PASS_ROWS` (comma list of n >= 1: after the decode
//! arms, the cost of a forward over n rows relative to one row, which is
//! what a verify or canvas pass of that width would cost), `TACHYON_NO_LOCK=1`
//! (skip the machine-wide model lock). Every repetition runs each arm once,
//! in the listed order, before the next repetition starts. Prints one JSON
//! object per prompt on stdout; progress goes to stderr. Exit code 2: the
//! model lock is held.

use std::path::PathBuf;
use std::time::Instant;

use tachyon_torch::zaya::{TorchZayaGraph, ZayaOptions};
use tachyon_torch::{Device, ModelLock};

/// Decode steps that carry the one-time costs of a graph arm (the eager
/// warm-up step and the capture); the steady rate starts after them.
const WARM_STEPS: usize = 3;

fn env_usize(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

/// Deterministic ids in the ordinary-text range of a `vocab`-sized table.
fn synthetic_prompt(len: usize, salt: u64, vocab: usize) -> Vec<u32> {
    let (low, span) = if vocab > 2000 {
        (1000, vocab.min(150_000) - 1000)
    } else {
        (0, vocab)
    };
    let mut ids = Vec::with_capacity(len);
    let mut x: u64 = 0x9E37_79B9_7F4A_7C15 ^ salt;
    while ids.len() < len {
        x = x
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        ids.push((low + ((x >> 33) as usize) % span) as u32);
    }
    ids
}

fn median(values: &[f64]) -> f64 {
    let mut v = values.to_vec();
    v.sort_by(f64::total_cmp);
    match v.len() {
        0 => f64::NAN,
        n if n % 2 == 1 => v[n / 2],
        n => (v[n / 2 - 1] + v[n / 2]) / 2.0,
    }
}

#[derive(Clone, Copy)]
struct Arm {
    name: &'static str,
    graph: bool,
    fused: bool,
}

fn parse_arm(name: &str) -> Option<Arm> {
    Some(match name.trim() {
        "eager" => Arm {
            name: "eager",
            graph: false,
            fused: false,
        },
        "graph" => Arm {
            name: "graph",
            graph: true,
            fused: false,
        },
        "eager+fused" => Arm {
            name: "eager+fused",
            graph: false,
            fused: true,
        },
        "graph+fused" => Arm {
            name: "graph+fused",
            graph: true,
            fused: true,
        },
        _ => return None,
    })
}

struct Run {
    ttft_ms: f64,
    stream: Vec<u32>,
    step_ms: Vec<f64>,
}

fn plain_run(
    graph: &mut TorchZayaGraph,
    prompt: &[u32],
    tokens: usize,
) -> Result<Run, Box<dyn std::error::Error>> {
    let t = Instant::now();
    let first = graph.prefill_token(prompt)?;
    let ttft_ms = t.elapsed().as_secs_f64() * 1e3;
    let mut stream = vec![first];
    let mut step_ms = Vec::with_capacity(tokens);
    for _ in 0..tokens {
        let ts = Instant::now();
        let next = graph.decode_token(*stream.last().unwrap())?;
        step_ms.push(ts.elapsed().as_secs_f64() * 1e3);
        stream.push(next);
    }
    Ok(Run {
        ttft_ms,
        stream,
        step_ms,
    })
}

fn main() {
    if let Err(e) = run() {
        eprintln!("tachyon-zaya-run: {e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let dir = std::env::var_os("TACHYON_ZAYA_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").unwrap_or_default())
                .join(".cache/zaya1.5-8b-diffusion")
        });
    let device = Device::from_env()?;
    let tokens = env_usize("TACHYON_TOKENS", 64);
    let reps = env_usize("TACHYON_BENCH_REPS", 5).max(1);
    let pass_rows: Vec<usize> = std::env::var("TACHYON_PASS_ROWS")
        .unwrap_or_default()
        .split(',')
        .filter_map(|t| t.trim().parse().ok())
        .filter(|&n| n >= 1)
        .collect();

    let _lock = if std::env::var("TACHYON_NO_LOCK").is_ok_and(|v| v == "1") {
        None
    } else {
        match ModelLock::try_acquire()? {
            Some(lock) => Some(lock),
            None => {
                eprintln!(
                    "tachyon-zaya-run: the model lock is held by another process; not loading"
                );
                std::process::exit(2);
            }
        }
    };

    eprintln!(
        "loading {} on {device} (torch {})",
        dir.display(),
        tachyon_torch::torch_version().unwrap_or_default()
    );
    let t0 = Instant::now();
    let options = ZayaOptions {
        graph: false,
        graph_body: false,
        fused_norm: false,
    };
    let mut graph = TorchZayaGraph::load_with(&dir, device, options)?;
    let load_s = t0.elapsed().as_secs_f64();
    let summary = graph.model().summary();
    eprintln!("loaded in {load_s:.1} s: {summary}");

    let vocab = graph.model().config().vocab_size;
    let prompts: Vec<Vec<u32>> = match std::env::var("TACHYON_PROMPT_IDS") {
        Ok(lists) => lists
            .split(';')
            .map(|list| list.split(',').map(|t| t.trim().parse::<u32>()).collect())
            .collect::<Result<_, _>>()?,
        Err(_) => std::env::var("TACHYON_PROMPT_LEN")
            .unwrap_or_else(|_| "128".into())
            .split(',')
            .map(|t| {
                Ok(synthetic_prompt(
                    t.trim().parse::<usize>()?.max(1),
                    0,
                    vocab,
                ))
            })
            .collect::<Result<_, std::num::ParseIntError>>()?,
    };
    let can_graph = graph.set_graph(true).is_ok();
    graph.set_graph(false)?;
    let wanted = std::env::var("TACHYON_BENCH_ARMS").unwrap_or_else(|_| "eager,graph".into());
    let mut arms = Vec::new();
    for name in wanted.split(',') {
        let arm = parse_arm(name).ok_or_else(|| format!("unknown arm {name:?}"))?;
        if arm.graph && !can_graph {
            eprintln!(
                "arm {}: skipped, this device or build cannot capture a graph",
                arm.name
            );
            continue;
        }
        arms.push(arm);
    }
    if arms.is_empty() {
        return Err("no arm to run".into());
    }

    for prompt in &prompts {
        eprintln!(
            "prompt {} tokens, {tokens} decode steps, {reps} repetitions",
            prompt.len()
        );
        let mut ttft: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
        let mut steps: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
        let mut tok_s: Vec<Vec<f64>> = vec![Vec::new(); arms.len()];
        let mut streams: Vec<Vec<u32>> = vec![Vec::new(); arms.len()];
        // One unmeasured pass per arm: kernel autotuning, allocator growth.
        for rep in 0..=reps {
            for (i, arm) in arms.iter().enumerate() {
                graph.set_graph(arm.graph)?;
                graph.set_fused_norm(arm.fused);
                let r = plain_run(&mut graph, prompt, tokens)?;
                if rep == 0 {
                    continue;
                }
                let steady = &r.step_ms[WARM_STEPS.min(r.step_ms.len())..];
                let rate = steady.len() as f64 / (steady.iter().sum::<f64>() / 1e3);
                eprintln!(
                    "rep {rep} {:<12} ttft {:8.1} ms, {:7.2} tok/s steady, step p50 {:.2} ms",
                    arm.name,
                    r.ttft_ms,
                    rate,
                    median(steady)
                );
                ttft[i].push(r.ttft_ms);
                tok_s[i].push(rate);
                steps[i].extend_from_slice(steady);
                if streams[i].is_empty() {
                    streams[i] = r.stream;
                } else if streams[i] != r.stream {
                    eprintln!("arm {}: the stream changed between repetitions", arm.name);
                }
            }
        }
        let reference = arms.iter().position(|a| !a.fused).unwrap_or(0);
        let arm_json: Vec<_> = arms
            .iter()
            .enumerate()
            .map(|(i, arm)| {
                let same = streams[i]
                    .iter()
                    .zip(&streams[reference])
                    .take_while(|(a, b)| a == b)
                    .count();
                serde_json::json!({
                    "arm": arm.name,
                    "ttft_ms_median": median(&ttft[i]),
                    "tok_s_median": median(&tok_s[i]),
                    "tok_s_all": tok_s[i],
                    "step_ms_median": median(&steps[i]),
                    "same_prefix_as_reference_arm": same,
                })
            })
            .collect();

        let mut pass_json = Vec::new();
        for &n in &pass_rows {
            graph.set_graph(false)?;
            graph.set_fused_norm(false);
            let chunk = synthetic_prompt(n, 7, vocab);
            let mut one = Vec::new();
            let mut wide = Vec::new();
            for rep in 0..=reps {
                graph.prefill_token(prompt)?;
                let t = Instant::now();
                graph.extend_rows(&chunk[..1], 1)?;
                let ms_one = t.elapsed().as_secs_f64() * 1e3;
                graph.prefill_token(prompt)?;
                let t = Instant::now();
                graph.extend_rows(&chunk, 1)?;
                let ms_wide = t.elapsed().as_secs_f64() * 1e3;
                if rep > 0 {
                    one.push(ms_one);
                    wide.push(ms_wide);
                }
            }
            pass_json.push(serde_json::json!({
                "rows": n,
                "eager_ms_one_row": median(&one),
                "eager_ms_rows": median(&wide),
                "ratio": median(&wide) / median(&one),
            }));
        }

        println!(
            "{}",
            serde_json::json!({
                "device": device.to_string(),
                "summary": summary,
                "load_s": load_s,
                "prompt_len": prompt.len(),
                "tokens": tokens,
                "reps": reps,
                "arms": arm_json,
                "passes": pass_json,
            })
        );
    }
    Ok(())
}
