//! First-request expert-cache warm-on/off.
//!
//! One load with the expert cache forced on; each arm starts from
//! [`Model::clear_moe_cache`], so both pay the cold expert reads of the same
//! prefill and greedy decode. `TACHYON_MOE_PREFILL_WARM` is switched between
//! arms only, and the arms must keep one token hash.
//!
//! The warm reads happen inside the prefill, so decode speed alone favours
//! the warm arm: `ttft_ms` (prefill to the first token, warm reads included)
//! and `total_ms` (prefill and all `TACHYON_TOKENS` tokens) are the numbers
//! to compare.
//!
//!     TACHYON_MEM_BUDGET=12 cargo run --release -p tachyon-bench \
//!       --bin qwen4_prefill_warm
//!
//! `TACHYON_TOKENS` (default 32) sets the generated tokens per arm,
//! `TACHYON_REPS` (default 3) the interleaved repeats.

use std::path::Path;
use std::time::Instant;

use tachyon_bench::token_hash;
use tachyon_engine::decode::ModelGraph;
use tachyon_engine::worker::DecodeGraph;
use tachyon_model::qwen4::Model;

fn golden(name: &str) -> Vec<u32> {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("golden")
        .join(name);
    serde_json::from_str(&std::fs::read_to_string(path).expect("golden")).expect("ids")
}

struct Arm {
    label: &'static str,
    tokens: Vec<u32>,
    prefill_ms: f64,
    decode_ms: f64,
    misses: u64,
    bytes: u64,
    stall_ms: f64,
}

/// One first request from an empty expert cache: prefill, then `n` greedy
/// tokens. `decode_ms` covers the `n - 1` steps after the first token.
fn run(graph: &mut ModelGraph, prompt: &[u32], n: usize, warm: bool) -> Arm {
    graph.model().set_prefill_warm(warm);
    graph.model().clear_moe_cache();
    graph.model().reset_moe_cache_stats();

    let t0 = Instant::now();
    let mut out = vec![graph.prefill_token(prompt).expect("prefill")];
    let prefill = t0.elapsed();
    let base = graph.model().moe_cache_stats().expect("expert cache");

    let t1 = Instant::now();
    for i in 1..n {
        let token = *out.last().expect("token");
        let next = if i + 1 == n {
            graph.decode_token_last(token)
        } else {
            graph.decode_token(token)
        }
        .expect("decode");
        out.push(next);
    }
    let decode = t1.elapsed();
    let stats = graph
        .model()
        .moe_cache_stats()
        .expect("expert cache")
        .since(&base);
    Arm {
        label: if warm { "warm" } else { "cold" },
        tokens: out,
        prefill_ms: prefill.as_secs_f64() * 1e3,
        decode_ms: decode.as_secs_f64() * 1e3,
        misses: stats.misses,
        bytes: stats.bytes_read,
        stall_ms: stats.stall_ns as f64 / 1e6,
    }
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

fn main() {
    let dir = tachyon_model::default_checkpoint_dir();
    if !dir.join("model.safetensors.index.json").is_file() {
        eprintln!("qwen4 prefill warm: checkpoint absent at {}", dir.display());
        std::process::exit(2);
    }
    let n = std::env::var("TACHYON_TOKENS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(32)
        .max(2);
    let reps = std::env::var("TACHYON_REPS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(3)
        .max(1);
    let prompt = golden("prompt_ids.json");

    let model = Model::load_dir_with_moe_cache(&dir, true).expect("load with expert cache");
    let budget = model.moe_cache_budget().expect("expert cache");
    eprintln!("expert cache budget {:.2} GB", budget as f64 / 1e9);
    let mut graph = ModelGraph::new(model);
    // Both arms must prefill the whole prompt; a snapshot would skip the
    // routing this benchmark warms from.
    graph.set_prefix_enabled(false);

    // Pay the Metal JIT and the first read of the shard header without
    // measuring; `run` clears the cache before every arm.
    let _ = run(&mut graph, &prompt, 2, false);

    let mut hashes = Vec::new();
    // Per arm: decode tok/s, time to the first token, prefill plus decode.
    let (mut cold, mut warm) = ((vec![], vec![], vec![]), (vec![], vec![], vec![]));
    for rep in 0..reps {
        // Interleave the arms so thermal drift hits both.
        let order = if rep % 2 == 0 {
            [false, true]
        } else {
            [true, false]
        };
        for on in order {
            let arm = run(&mut graph, &prompt, n, on);
            let tok_s = (n - 1) as f64 / (arm.decode_ms / 1e3).max(1e-9);
            println!(
                "METRIC rep={rep} arm={} decode_tok_s={:.3} ttft_ms={:.2} total_ms={:.2} \
                 decode_misses={} decode_mb={:.2} decode_stall_ms={:.2} token_hash={}",
                arm.label,
                tok_s,
                arm.prefill_ms,
                arm.prefill_ms + arm.decode_ms,
                arm.misses,
                arm.bytes as f64 / 1e6,
                arm.stall_ms,
                token_hash(&arm.tokens),
            );
            hashes.push(token_hash(&arm.tokens));
            let side = if on { &mut warm } else { &mut cold };
            side.0.push(tok_s);
            side.1.push(arm.prefill_ms);
            side.2.push(arm.prefill_ms + arm.decode_ms);
        }
    }
    for (label, arm) in [("cold", cold), ("warm", warm)] {
        println!("METRIC {label}_decode_tok_s={:.3}", median(arm.0));
        println!("METRIC {label}_ttft_ms={:.2}", median(arm.1));
        println!("METRIC {label}_total_ms={:.2}", median(arm.2));
    }
    let equal = hashes.windows(2).all(|w| w[0] == w[1]);
    println!("METRIC token_hash_equal={}", u8::from(equal));
    if !equal {
        std::process::exit(1);
    }
}
