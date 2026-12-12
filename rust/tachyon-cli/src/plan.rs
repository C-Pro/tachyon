//! The memory plan a checkpoint needs, computed from its headers before a
//! weight byte is read.
//!
//! `serve` prints it and refuses an over-budget plan before the load; the
//! desktop's pre-start check runs `tachyon-cli plan --json`, so both show the
//! same numbers. With `TACHYON_MEM_BUDGET` the split is
//! [`tachyon_model::qwen4::budget::plan`]'s, the one the loader applies after
//! the load, fed sizes read from the checkpoint's row layout instead of MLX's
//! allocator. Without a budget the plan is the resident one: every weight in
//! memory, checked against this machine's RAM.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};
use tachyon_core::config::LayerType;
use tachyon_engine::decode::{DEFAULT_PREFILL_CHUNK, MAX_PREFILL_CHUNK};
use tachyon_model::load::{SanitizeOptions, WeightMap, load_dir, sanitize};
use tachyon_model::qwen4::Qwen4Config;
use tachyon_model::qwen4::budget::{
    ACT_BYTES_PER_ROW, BudgetRequest, DEFAULT_MAX_CONTEXT, ModelSizes, OVERHEAD_BYTES,
    Plan as Split, context_cap, process_footprint,
};
use tachyon_model::qwen4::moe_cache::{ExpertLayout, SideMode};

/// MLX's cache of freed buffers without `TACHYON_CACHE_LIMIT_MB`, as the
/// engine caps it ([`tachyon_engine::decode`]).
const DEFAULT_CACHE_MB: usize = 1024;
/// Kept free for the system and other apps when the plan is checked against
/// this machine's RAM: what the desktop's old start check reserved.
const SYSTEM_RESERVE: usize = 2_000_000_000;

/// What the checkpoint's headers say it needs, and the bytes of its routed
/// experts (the part a budget can keep on disk).
struct Sizes {
    model: ModelSizes,
    expert_bytes: usize,
}

/// This machine's memory, bytes.
#[derive(Clone, Copy, Debug, Default)]
struct Machine {
    total: Option<usize>,
    available: Option<usize>,
}

/// One plan, ready to print and compare.
#[derive(Clone, Debug)]
pub struct Plan {
    /// The number the plan was checked against.
    pub budget: usize,
    /// Where that number came from: `TACHYON_MEM_BUDGET` or this machine.
    pub source: &'static str,
    /// This machine's memory, when it was readable.
    pub machine_total: Option<usize>,
    /// `TACHYON_MEM_BUDGET` set: an explicit budget, not the resident plan.
    pub budgeted: bool,
    pub dense: usize,
    /// Every routed expert record in the checkpoint.
    pub expert_bytes: usize,
    pub resident_weights: usize,
    pub streamed_weights: usize,
    pub records: usize,
    pub records_resident: usize,
    pub kv: usize,
    pub state: usize,
    pub snapshots: usize,
    pub scratch: usize,
    pub mlx_cache: usize,
    pub prefetch: usize,
    pub overhead: usize,
    pub host: usize,
    pub max_context: usize,
    pub prefill_chunk: usize,
    pub prefix_slots: usize,
    /// Memory the plan holds: resident weights plus state and runtime.
    pub total: usize,
    pub fits: bool,
    pub advice: Option<String>,
    pub warnings: Vec<String>,
}

fn gb(bytes: usize) -> f64 {
    bytes as f64 / 1e9
}

impl Plan {
    /// Everything but the resident weights: the KV/state copies, snapshots,
    /// scratch, MLX cache, read buffers, process overhead and host footprint.
    fn runtime(&self) -> usize {
        self.state
            + self.snapshots
            + self.scratch
            + self.mlx_cache
            + self.prefetch
            + self.overhead
            + self.host
    }

    pub fn summary(&self) -> String {
        let resident = if self.records == 0 {
            String::new()
        } else {
            format!(
                " ({} of {} expert records resident)",
                self.records_resident, self.records
            )
        };
        let on_disk = if self.streamed_weights == 0 {
            String::new()
        } else {
            format!(
                "; {:.2} GB of weights read on demand from disk",
                gb(self.streamed_weights)
            )
        };
        format!(
            "memory plan: {:.2} GB resident = {:.2} GB weights{resident} + {:.2} GB KV at {} tokens \
             + {:.2} GB state and runtime{on_disk}; budget {:.2} GB ({}) {}",
            gb(self.total),
            gb(self.resident_weights),
            gb(self.kv),
            self.max_context,
            gb(self.runtime()),
            gb(self.budget),
            self.source,
            if self.fits { "fits" } else { "does not fit" },
        )
    }

    /// Why the plan does not fit, naming the number and the flag that changes
    /// it.
    pub fn failure(&self) -> String {
        let limit = match self.machine_total {
            Some(machine) if self.total > machine.saturating_sub(SYSTEM_RESERVE) => {
                format!(
                    "this machine's {:.2} GB less 2 GB reserved for the system",
                    gb(machine)
                )
            }
            _ => format!("the {:.2} GB budget ({})", gb(self.budget), self.source),
        };
        let flags = if self.budgeted {
            "lower TACHYON_MAX_CONTEXT or TACHYON_PREFIX_SLOTS, raise TACHYON_MEM_BUDGET"
        } else {
            "set TACHYON_MEM_BUDGET to keep cold experts on disk, or lower TACHYON_PREFIX_SLOTS \
             or TACHYON_PREFILL_CHUNK"
        };
        format!(
            "the memory plan needs {:.2} GB ({:.2} GB weights resident, {:.2} GB KV at {} tokens, \
             {:.2} GB state and runtime) and {limit}; {flags}, or pass --force-load to load anyway",
            gb(self.total),
            gb(self.resident_weights),
            gb(self.kv),
            self.max_context,
            gb(self.runtime()),
        )
    }

    pub fn json(&self) -> Value {
        json!({
            "schema": 1,
            "fits": self.fits,
            "summary": self.summary(),
            "budget_bytes": self.budget,
            "budget_source": self.source,
            "budgeted": self.budgeted,
            "total_bytes": self.total,
            "weights_bytes": self.dense + self.expert_bytes,
            "resident_weights_bytes": self.resident_weights,
            "streamed_weights_bytes": self.streamed_weights,
            "kv_bytes": self.kv,
            "max_context": self.max_context,
            "prefill_chunk": self.prefill_chunk,
            "prefix_slots": self.prefix_slots,
            "runtime_bytes": self.runtime(),
            "experts": self.records,
            "experts_resident": self.records_resident,
            "failure": (!self.fits).then(|| self.failure()),
            "advice": self.advice,
            "warnings": self.warnings,
        })
    }

    /// The split over `TACHYON_MEM_BUDGET`, as the loader applies it.
    fn budgeted(split: Split, sizes: &Sizes, machine: Machine) -> Self {
        let m = &sizes.model;
        let records = split.layers * split.layer_experts;
        let records_resident = split.capacity.min(records);
        let (record, pinned) = match split.side_mode {
            SideMode::Layer => (m.record_layer, m.total_side),
            SideMode::Expert => (m.record_expert, 0),
        };
        let resident_experts = (pinned + records_resident * record).min(sizes.expert_bytes);
        let resident_weights = split.dense + resident_experts;
        let streamed_weights = sizes.expert_bytes - resident_experts;
        let total = resident_weights
            + split.state
            + split.snapshots
            + split.scratch
            + split.mlx_cache
            + split.prefetch
            + split.overhead
            + split.host;
        let mut plan = Self {
            budget: split.budget,
            source: "TACHYON_MEM_BUDGET",
            machine_total: machine.total,
            budgeted: true,
            dense: split.dense,
            expert_bytes: sizes.expert_bytes,
            resident_weights,
            streamed_weights,
            records,
            records_resident,
            kv: m.kv_bytes_per_token * split.max_context,
            state: split.state,
            snapshots: split.snapshots,
            scratch: split.scratch,
            mlx_cache: split.mlx_cache,
            prefetch: split.prefetch,
            overhead: split.overhead,
            host: split.host,
            max_context: split.max_context,
            prefill_chunk: split.prefill_chunk,
            prefix_slots: split.prefix_slots,
            total,
            fits: true,
            advice: None,
            warnings: split.warnings(tachyon_mlx::recommended_working_set()),
        };
        plan.fits = plan.total <= plan.budget
            && machine
                .total
                .is_none_or(|t| plan.total <= t.saturating_sub(SYSTEM_RESERVE));
        if let Some(total) = machine.total
            && plan.total > total.saturating_sub(SYSTEM_RESERVE)
        {
            plan.warnings.push(format!(
                "the plan keeps {:.2} GB in memory, more than this machine's {:.2} GB less 2 GB reserved for the system",
                gb(plan.total),
                gb(total)
            ));
        }
        plan.advice = available_advice(&plan, machine);
        plan
    }

    /// Every weight in memory: the no-budget plan.
    fn resident(sizes: &Sizes, machine: Machine) -> Self {
        let m = &sizes.model;
        let max_context = m.context_cap.clamp(1, DEFAULT_MAX_CONTEXT);
        let prefix_slots = prefix_slots();
        let kv = m.kv_bytes_per_token * max_context;
        let state = 2 * (m.state_bytes + kv);
        let snapshots = prefix_slots * (m.state_bytes + kv);
        let prefill_chunk = prefill_chunk();
        let scratch = prefill_chunk * ACT_BYTES_PER_ROW;
        let mlx_cache = cache_limit();
        let records = m.n_layers * m.n_experts;
        let total = m.dense
            + sizes.expert_bytes
            + state
            + snapshots
            + scratch
            + mlx_cache
            + OVERHEAD_BYTES
            + m.host;
        let budget = machine
            .total
            .map_or(total, |total| total.saturating_sub(SYSTEM_RESERVE));
        let mut plan = Self {
            budget,
            source: "this machine, 2 GB reserved",
            machine_total: None,
            budgeted: false,
            dense: m.dense,
            expert_bytes: sizes.expert_bytes,
            resident_weights: m.dense + sizes.expert_bytes,
            streamed_weights: 0,
            records,
            records_resident: records,
            kv,
            state,
            snapshots,
            scratch,
            mlx_cache,
            prefetch: 0,
            overhead: OVERHEAD_BYTES,
            host: m.host,
            max_context,
            prefill_chunk,
            prefix_slots,
            total,
            fits: machine
                .total
                .is_none_or(|t| total <= t.saturating_sub(SYSTEM_RESERVE)),
            advice: None,
            warnings: Vec::new(),
        };
        if machine.total.is_none() {
            plan.warnings
                .push("this machine's memory could not be read; the plan was not checked".into());
        }
        plan.advice = available_advice(&plan, machine);
        plan
    }
}

fn available_advice(plan: &Plan, machine: Machine) -> Option<String> {
    machine
        .available
        .filter(|&a| plan.total > a.saturating_sub(SYSTEM_RESERVE))
        .map(|a| {
            format!(
                "the plan needs {:.2} GB and {:.2} GB is free right now: loading it will push other \
                 apps into swap; close some apps or start anyway",
                gb(plan.total),
                gb(a)
            )
        })
}

/// PLE n-gram tables the loader reads through a host file instead of MLX
/// (`TACHYON_PLE_HOST`, on by default): 11.5 GB of the checkpoint that is never
/// device memory. `TACHYON_PLE_HOST=0` keeps them on the device, so they count.
fn host_mapped_bytes(map: &WeightMap, host_rows: bool) -> u64 {
    if !host_rows {
        return 0;
    }
    map.tensors
        .iter()
        .filter(|(name, _)| name.contains(".ngram_embedding."))
        .map(|(_, view)| view.nbytes())
        .sum()
}

fn context_for(cfg: &Qwen4Config, map: &WeightMap) -> usize {
    context_cap(cfg.indexer_budget, dense_long_cap(), qsa_active(cfg, map))
}

/// `TACHYON_DENSE_LONG`, as the model reads it.
fn dense_long_cap() -> usize {
    match std::env::var("TACHYON_DENSE_LONG") {
        Ok(v) if v == "1" => usize::MAX,
        Ok(v) => v.parse().unwrap_or(0),
        Err(_) => 0,
    }
}

/// Every full-attention layer has its QSA indexer and QSA is on.
fn qsa_active(cfg: &Qwen4Config, map: &WeightMap) -> bool {
    if !tachyon_model::qwen4::qsa::enabled() {
        return false;
    }
    let mut full = 0;
    for (index, layer) in cfg.layer_types.iter().enumerate() {
        if *layer != LayerType::FullAttention {
            continue;
        }
        full += 1;
        if map
            .get(&format!(
                "model.layers.{index}.self_attn.indexer.index_qk_proj.weight"
            ))
            .is_none()
        {
            return false;
        }
    }
    full > 0
}

/// `TACHYON_PREFILL_CHUNK`, as the engine reads it.
fn prefill_chunk() -> usize {
    match std::env::var("TACHYON_PREFILL_CHUNK") {
        Ok(v) => match v.trim().parse::<usize>() {
            Ok(n) if (1..=MAX_PREFILL_CHUNK).contains(&n) => n,
            Ok(n) if n > MAX_PREFILL_CHUNK => MAX_PREFILL_CHUNK,
            _ => DEFAULT_PREFILL_CHUNK,
        },
        Err(_) => DEFAULT_PREFILL_CHUNK,
    }
}

/// Prefix snapshots the engine keeps without a budget (`TACHYON_PREFIX_SLOTS`,
/// default 8), none with `TACHYON_PREFIX=0`.
fn prefix_slots() -> usize {
    if std::env::var("TACHYON_PREFIX").is_ok_and(|v| v == "0") {
        return 0;
    }
    std::env::var("TACHYON_PREFIX_SLOTS")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(8)
        .max(1)
}

/// `TACHYON_CACHE_LIMIT_MB` (default 1024), as the engine reads it.
fn cache_limit() -> usize {
    std::env::var("TACHYON_CACHE_LIMIT_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(DEFAULT_CACHE_MB)
        << 20
}

fn machine() -> Machine {
    let memory = crate::report::device::memory();
    let get = |key: &str| memory[key].as_u64().and_then(|v| usize::try_from(v).ok());
    Machine {
        total: get("total_bytes"),
        available: get("available_bytes"),
    }
}

/// Read the checkpoint's headers and split the plan.
pub fn resolve(dir: &Path) -> Result<Plan, String> {
    let cfg = Qwen4Config::from_dir(dir).map_err(|e| e.to_string())?;
    let store = load_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let map = sanitize(&store, &SanitizeOptions::default())
        .map_err(|e| format!("{}: {e}", dir.display()))?;
    let layout = ExpertLayout::from_store(&store, &map, &cfg).map_err(|e| e.to_string())?;
    let expert_bytes = usize::try_from(
        layout
            .total_weight_bytes()
            .map_err(|e| e.to_string())?
            .checked_add(layout.total_side_bytes().map_err(|e| e.to_string())?)
            .ok_or("the checkpoint's expert bytes overflow")?,
    )
    .map_err(|_| "the checkpoint's expert bytes do not fit this build")?;
    let dense = usize::try_from(
        map.total_bytes
            .saturating_sub(expert_bytes as u64)
            .saturating_sub(host_mapped_bytes(
                &map,
                std::env::var("TACHYON_PLE_HOST").map_or(true, |v| v != "0"),
            )),
    )
    .map_err(|_| "the checkpoint's dense bytes do not fit this build")?;
    let host = process_footprint().unwrap_or(0);
    let sizes = ModelSizes::from_model(&cfg, &layout, dense, context_for(&cfg, &map), host)
        .map_err(|e| e.to_string())?;
    let sizes = Sizes {
        model: sizes,
        expert_bytes,
    };
    let machine = machine();
    match BudgetRequest::from_env().map_err(|e| e.to_string())? {
        Some(request) => {
            let split = tachyon_model::qwen4::budget::plan(&request, &sizes.model)
                .map_err(|e| e.to_string())?;
            Ok(Plan::budgeted(split, &sizes, machine))
        }
        None => Ok(Plan::resident(&sizes, machine)),
    }
}

/// What `serve` does with a plan.
#[derive(Clone, Debug, PartialEq)]
pub enum Verdict {
    Load,
    /// `--force-load`: the plan does not fit and the override was asked for.
    Override(String),
    Refuse(String),
}

pub fn verdict(plan: &Plan, force: bool) -> Verdict {
    if plan.fits {
        Verdict::Load
    } else if force {
        Verdict::Override(plan.failure())
    } else {
        Verdict::Refuse(plan.failure())
    }
}

/// No plan could be made (a malformed budget or a checkpoint whose headers do
/// not split): `--force-load` still asks to load, and the message is logged.
pub fn failed_verdict(error: &str, force: bool) -> Verdict {
    if force {
        Verdict::Override(error.to_string())
    } else {
        Verdict::Refuse(error.to_string())
    }
}

/// `tachyon-cli plan`: print the plan; `--json` for the desktop.
pub fn run() {
    let mut dir = crate::model_dir();
    let mut json = false;
    let mut args = std::env::args().skip(2);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--model" => dir = PathBuf::from(crate::next_arg(&mut args, "--model")),
            "--json" => json = true,
            "--help" | "-h" => {
                println!("usage: tachyon-cli plan [--model DIR] [--json]");
                return;
            }
            other => {
                eprintln!("tachyon plan: unknown argument {other:?}");
                std::process::exit(2);
            }
        }
    }
    match resolve(&dir) {
        Ok(plan) => {
            if json {
                println!("{}", plan.json());
            } else {
                println!("{}", plan.summary());
                if let Some(advice) = &plan.advice {
                    println!("{advice}");
                }
            }
            if !plan.fits {
                if !json {
                    eprintln!("tachyon plan: {}", plan.failure());
                }
                std::process::exit(1);
            }
        }
        Err(error) => {
            if json {
                println!(
                    "{}",
                    json!({"schema": 1, "fits": false, "summary": error, "failure": error})
                );
            } else {
                eprintln!("tachyon plan: {error}");
            }
            std::process::exit(2);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Qwen4-35B-A3B's numbers, as `budget.rs` tests them.
    fn sizes() -> Sizes {
        Sizes {
            model: ModelSizes {
                dense: 1_600_000_000,
                record_expert: 3 * 524_288 + 6 * 32_768,
                record_layer: 3 * 524_288,
                total_side: 40 * 256 * 6 * 32_768,
                n_experts: 256,
                top_k: 8,
                n_layers: 40,
                kv_bytes_per_token: 10 * 2 * 2 * 256 * 2,
                state_bytes: 30 * (32 * 128 * 128 * 4 + 3 * 8192 * 2),
                context_cap: 2048,
                host: 0,
            },
            expert_bytes: 40 * 256 * (3 * 524_288 + 6 * 32_768),
        }
    }

    fn view(bytes: &[u64]) -> tachyon_model::load::TensorView {
        tachyon_model::load::TensorView {
            dtype: tachyon_core::DType::U32,
            shape: vec![bytes.iter().map(|b| (b / 4) as usize).sum()],
            segments: bytes
                .iter()
                .map(|b| tachyon_model::load::Segment {
                    file: 0,
                    offset: 0,
                    len: *b,
                })
                .collect(),
            fold: Default::default(),
        }
    }

    #[test]
    fn host_mapped_ngram_tables_are_not_device_memory() {
        let mut tensors = std::collections::BTreeMap::new();
        tensors.insert(
            "model.layers.1.ple.ple_embedding.ngram_embedding.weight".into(),
            view(&[100, 200]),
        );
        tensors.insert(
            "model.layers.1.ple.ple_embedding.ngram_embedding.scales".into(),
            view(&[10]),
        );
        tensors.insert("model.layers.1.ple.key_proj.weight".into(), view(&[7]));
        let map = WeightMap {
            total_bytes: 317,
            tensors,
            source_tensors: 4,
            skipped_vision: 0,
            skipped_vision_bytes: 0,
            merged: 1,
        };
        assert_eq!(host_mapped_bytes(&map, true), 310);
        assert_eq!(host_mapped_bytes(&map, false), 0);
    }

    #[test]
    fn a_budgeted_plan_keeps_the_sum_inside_the_budget() {
        let sizes = sizes();
        let request = BudgetRequest {
            budget: 8_000_000_000,
            ..Default::default()
        };
        let split = tachyon_model::qwen4::budget::plan(&request, &sizes.model).unwrap();
        let plan = Plan::budgeted(split, &sizes, Machine::default());
        eprintln!("{}", plan.summary());
        assert!(plan.fits, "{}", plan.summary());
        assert!(plan.total <= plan.budget, "{}", plan.summary());
        assert_eq!(plan.records, 40 * 256);
        assert!(plan.records_resident < plan.records, "{}", plan.summary());
        assert!(plan.streamed_weights > 0, "{}", plan.summary());
        assert!(plan.summary().contains("read on demand"));
        assert_eq!(
            plan.streamed_weights,
            plan.dense + sizes.expert_bytes - plan.resident_weights
        );
    }

    #[test]
    fn an_over_budget_resident_plan_names_the_number_and_the_flag() {
        let mut sizes = sizes();
        // A 32 GB checkpoint on a 16 GB machine.
        sizes.expert_bytes = 30_500_000_000;
        let machine = Machine {
            total: Some(16_000_000_000),
            available: None,
        };
        let plan = Plan::resident(&sizes, machine);
        eprintln!("{}", plan.summary());
        assert!(!plan.fits);
        assert_eq!(plan.records_resident, plan.records);
        let failure = plan.failure();
        assert!(failure.contains("32.1"), "{failure}");
        assert!(failure.contains("14.00"), "{failure}");
        assert!(failure.contains("TACHYON_MEM_BUDGET"), "{failure}");
        assert!(failure.contains("--force-load"), "{failure}");
        assert!(!failure.contains("TACHYON_MAX_CONTEXT"), "{failure}");
    }

    #[test]
    fn a_budget_above_the_machine_still_fails_on_machine_memory() {
        let sizes = sizes();
        let request = BudgetRequest {
            budget: 32_000_000_000,
            ..Default::default()
        };
        let split = tachyon_model::qwen4::budget::plan(&request, &sizes.model).unwrap();
        let plan = Plan::budgeted(
            split,
            &sizes,
            Machine {
                total: Some(16_000_000_000),
                available: None,
            },
        );
        assert!(!plan.fits, "{}", plan.summary());
        let failure = plan.failure();
        assert!(
            failure.contains("this machine's 16.00 GB less 2 GB"),
            "{failure}"
        );
    }

    #[test]
    fn the_context_sets_the_kv_bytes() {
        let mut sizes = sizes();
        sizes.model.context_cap = 8192;
        let plan = Plan::resident(&sizes, Machine::default());
        assert_eq!(plan.max_context, 8192);
        assert_eq!(plan.kv, sizes.model.kv_bytes_per_token * 8192);
        assert!(
            plan.summary().contains("KV at 8192 tokens"),
            "{}",
            plan.summary()
        );
    }

    #[test]
    fn a_machine_with_less_free_memory_only_advises() {
        let sizes = sizes();
        let machine = Machine {
            total: Some(64_000_000_000),
            available: Some(4_000_000_000),
        };
        let plan = Plan::resident(&sizes, machine);
        assert!(plan.fits, "{}", plan.summary());
        assert!(plan.advice.is_some(), "{plan:?}");
        assert!(plan.advice.unwrap().contains("free right now"));
    }

    #[test]
    fn the_override_decides_only_when_forced() {
        let mut sizes = sizes();
        sizes.expert_bytes = 30_500_000_000;
        let plan = Plan::resident(
            &sizes,
            Machine {
                total: Some(16_000_000_000),
                available: None,
            },
        );
        assert!(matches!(verdict(&plan, false), Verdict::Refuse(_)));
        assert!(matches!(verdict(&plan, true), Verdict::Override(_)));
        assert!(matches!(
            verdict(&Plan::resident(&sizes, Machine::default()), true),
            Verdict::Load
        ));
        assert!(matches!(
            failed_verdict("too small", false),
            Verdict::Refuse(m) if m == "too small"
        ));
        assert!(matches!(
            failed_verdict("too small", true),
            Verdict::Override(m) if m == "too small"
        ));
    }
}
