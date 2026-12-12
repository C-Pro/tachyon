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
//!
//! This file is plain arithmetic and the decisions built on it (what `plan`
//! prints and exits with, whether `serve` loads), so it builds and is tested
//! without MLX. Reading the checkpoint headers needs the MLX build's model
//! crate and lives in `plan/headers.rs`.

// Without MLX nothing calls `serve`'s half of this file; the tests still do.
#![cfg_attr(not(feature = "mlx"), allow(dead_code))]

#[cfg(feature = "mlx")]
mod headers;

#[cfg(feature = "mlx")]
pub use headers::resolve;

use std::path::PathBuf;

use serde_json::{Value, json};

/// Kept free for the system and other apps when the plan is checked against
/// this machine's RAM: what the desktop's old start check reserved.
pub const SYSTEM_RESERVE: usize = 2_000_000_000;

/// This machine's memory, bytes.
#[derive(Clone, Copy, Debug, Default)]
pub struct Machine {
    pub total: Option<usize>,
    pub available: Option<usize>,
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
    /// The speculative draft model (`TACHYON_DFLASH`, else `TACHYON_MTP`): its
    /// weights are resident on top of the checkpoint's.
    pub drafter: usize,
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
    /// Memory the plan holds: resident weights, draft model, state and runtime.
    pub total: usize,
    pub fits: bool,
    pub advice: Option<String>,
    pub warnings: Vec<String>,
}

/// Why no plan came out; `serve` and `plan` treat the kinds differently.
#[derive(Clone, Debug, PartialEq)]
pub enum PlanError {
    /// A knob the plan reads has an invalid value (`TACHYON_MEM_BUDGET=abc`).
    /// The loader would reject it too.
    Invalid(String),
    /// The planner ran and the budget cannot hold the model: a computed
    /// over-budget plan, with the breakdown.
    DoesNotFit(String),
    /// The checkpoint's headers could not be turned into a plan (an unknown
    /// layout, an unreadable shard header): a gap in the planner, not a
    /// verdict on the machine. The loader gives the authoritative error.
    Unavailable(String),
}

impl PlanError {
    pub fn message(&self) -> &str {
        match self {
            Self::Invalid(m) | Self::DoesNotFit(m) | Self::Unavailable(m) => m,
        }
    }
}

/// Everything an unbudgeted plan needs, as plain numbers resolved from the
/// checkpoint and the environment.
#[derive(Clone, Debug, Default)]
pub struct Resident {
    pub dense: usize,
    pub expert_bytes: usize,
    /// Weight bytes the loader serves as file-backed views
    /// (`TACHYON_WEIGHTS_MMAP=1`); a subset of `dense + expert_bytes`.
    pub mapped: usize,
    pub drafter: usize,
    pub host: usize,
    pub records: usize,
    pub kv: usize,
    pub state: usize,
    pub snapshots: usize,
    pub scratch: usize,
    pub mlx_cache: usize,
    pub overhead: usize,
    pub max_context: usize,
    pub prefill_chunk: usize,
    pub prefix_slots: usize,
}

/// A budgeted plan: the split `TACHYON_MEM_BUDGET` produced and what it keeps
/// of the experts.
#[derive(Clone, Debug, Default)]
pub struct Budgeted {
    pub budget: usize,
    pub dense: usize,
    pub expert_bytes: usize,
    /// Expert bytes the cache holds in memory (pinned sides plus slots).
    pub resident_experts: usize,
    pub drafter: usize,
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
    pub warnings: Vec<String>,
}

pub fn gb(bytes: usize) -> f64 {
    bytes as f64 / 1e9
}

impl Plan {
    /// Everything but the weights: the KV/state copies, snapshots, scratch,
    /// MLX cache, read buffers, process overhead and host footprint.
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
        let drafter = if self.drafter == 0 {
            String::new()
        } else {
            format!(" + {:.2} GB draft model", gb(self.drafter))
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
            "memory plan: {:.2} GB resident = {:.2} GB weights{resident}{drafter} + {:.2} GB KV at {} tokens \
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
        let drafter = if self.drafter == 0 {
            String::new()
        } else {
            format!(", {:.2} GB draft model", gb(self.drafter))
        };
        format!(
            "the memory plan needs {:.2} GB ({:.2} GB weights resident{drafter}, {:.2} GB KV at {} tokens, \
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
            "drafter_bytes": self.drafter,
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
    pub fn budgeted(b: Budgeted, machine: Machine) -> Self {
        let resident_weights = b.dense + b.resident_experts;
        let streamed_weights = b.expert_bytes.saturating_sub(b.resident_experts);
        let total = resident_weights
            + b.drafter
            + b.state
            + b.snapshots
            + b.scratch
            + b.mlx_cache
            + b.prefetch
            + b.overhead
            + b.host;
        let mut plan = Self {
            budget: b.budget,
            source: "TACHYON_MEM_BUDGET",
            machine_total: machine.total,
            budgeted: true,
            dense: b.dense,
            expert_bytes: b.expert_bytes,
            resident_weights,
            streamed_weights,
            drafter: b.drafter,
            records: b.records,
            records_resident: b.records_resident,
            kv: b.kv,
            state: b.state,
            snapshots: b.snapshots,
            scratch: b.scratch,
            mlx_cache: b.mlx_cache,
            prefetch: b.prefetch,
            overhead: b.overhead,
            host: b.host,
            max_context: b.max_context,
            prefill_chunk: b.prefill_chunk,
            prefix_slots: b.prefix_slots,
            total,
            fits: true,
            advice: None,
            warnings: b.warnings,
        };
        // The budget sizes the loader's cache and does not know the draft
        // model, so only the machine limit sees it.
        plan.fits = total - b.drafter <= plan.budget
            && machine
                .total
                .is_none_or(|t| total <= t.saturating_sub(SYSTEM_RESERVE));
        if b.drafter > 0 {
            plan.warnings.push(format!(
                "the {:.2} GB draft model is held on top of TACHYON_MEM_BUDGET",
                gb(b.drafter)
            ));
        }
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

    /// Every weight in memory, except what the loader maps from the files:
    /// the no-budget plan.
    pub fn resident(r: Resident, machine: Machine) -> Self {
        let weights = r.dense + r.expert_bytes;
        // File-backed views are paged in and out by the kernel, not held in
        // memory the process owns, so they behave like streamed weights.
        let mapped = r.mapped.min(weights);
        let resident_weights = weights - mapped;
        let total = resident_weights
            + r.drafter
            + r.state
            + r.snapshots
            + r.scratch
            + r.mlx_cache
            + r.overhead
            + r.host;
        let budget = machine
            .total
            .map_or(total, |total| total.saturating_sub(SYSTEM_RESERVE));
        let mut plan = Self {
            budget,
            source: "this machine, 2 GB reserved",
            machine_total: None,
            budgeted: false,
            dense: r.dense,
            expert_bytes: r.expert_bytes,
            resident_weights,
            streamed_weights: mapped,
            drafter: r.drafter,
            records: r.records,
            records_resident: r.records,
            kv: r.kv,
            state: r.state,
            snapshots: r.snapshots,
            scratch: r.scratch,
            mlx_cache: r.mlx_cache,
            prefetch: 0,
            overhead: r.overhead,
            host: r.host,
            max_context: r.max_context,
            prefill_chunk: r.prefill_chunk,
            prefix_slots: r.prefix_slots,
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
        if mapped > 0 {
            plan.warnings.push(format!(
                "TACHYON_WEIGHTS_MMAP=1: {:.2} GB of weights are mapped from the checkpoint and paged by the system, not counted as resident; a machine below the plan's total runs with paging",
                gb(mapped)
            ));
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

pub fn machine() -> Machine {
    let memory = crate::report::device::memory();
    let get = |key: &str| memory[key].as_u64().and_then(|v| usize::try_from(v).ok());
    Machine {
        total: get("total_bytes"),
        available: get("available_bytes"),
    }
}

#[cfg(not(feature = "mlx"))]
pub fn resolve(_dir: &std::path::Path) -> Result<Plan, PlanError> {
    Err(PlanError::Unavailable("needs the mlx backend".into()))
}

/// What `serve` does with the outcome of planning.
#[derive(Clone, Debug, PartialEq)]
pub enum Decision {
    /// The plan fits: load.
    Load,
    /// `--force-load` and the plan does not fit (or its knobs are invalid):
    /// load, and say why the plan was ignored.
    Override(String),
    /// No plan could be made for a reason that is not the machine's: load
    /// without the check, and warn. The loader reports its own errors.
    Unplanned(String),
    /// Stop before reading a weight byte, with the exit code of the contract
    /// below.
    Refuse { why: String, code: i32 },
}

/// The exit contract of `plan` and of `serve`'s refusal: 0 fits (or no check
/// was possible), 1 the computed plan does not fit, 2 an error: a bad
/// argument, an invalid knob, or (for `plan` only) a checkpoint it cannot plan.
pub const EXIT_DOES_NOT_FIT: i32 = 1;
pub const EXIT_ERROR: i32 = 2;

pub fn decide(planned: &Result<Plan, PlanError>, force: bool) -> Decision {
    let (why, code) = match planned {
        Ok(plan) if plan.fits => return Decision::Load,
        Ok(plan) => (plan.failure(), EXIT_DOES_NOT_FIT),
        Err(PlanError::DoesNotFit(m)) => (m.clone(), EXIT_DOES_NOT_FIT),
        Err(PlanError::Invalid(m)) => (m.clone(), EXIT_ERROR),
        // Fail open: the planner is a pre-flight check, and its own gaps must
        // not block a serve the loader can run.
        Err(PlanError::Unavailable(m)) => return Decision::Unplanned(m.clone()),
    };
    if force {
        Decision::Override(why)
    } else {
        Decision::Refuse { why, code }
    }
}

/// What `tachyon-cli plan` writes and exits with.
#[derive(Debug, PartialEq)]
pub struct Rendered {
    pub stdout: String,
    pub stderr: String,
    pub code: i32,
}

pub fn render(planned: &Result<Plan, PlanError>, json: bool) -> Rendered {
    match planned {
        Ok(plan) if json => Rendered {
            stdout: format!("{}\n", plan.json()),
            stderr: String::new(),
            code: if plan.fits { 0 } else { EXIT_DOES_NOT_FIT },
        },
        Ok(plan) => {
            let mut stdout = format!("{}\n", plan.summary());
            if let Some(advice) = &plan.advice {
                stdout.push_str(advice);
                stdout.push('\n');
            }
            Rendered {
                stdout,
                stderr: if plan.fits {
                    String::new()
                } else {
                    format!("tachyon plan: {}\n", plan.failure())
                },
                code: if plan.fits { 0 } else { EXIT_DOES_NOT_FIT },
            }
        }
        Err(error) => {
            let code = match error {
                PlanError::DoesNotFit(_) => EXIT_DOES_NOT_FIT,
                _ => EXIT_ERROR,
            };
            let message = error.message();
            if json {
                let body =
                    json!({"schema": 1, "fits": false, "summary": message, "failure": message});
                Rendered {
                    stdout: format!("{body}\n"),
                    stderr: String::new(),
                    code,
                }
            } else {
                Rendered {
                    stdout: String::new(),
                    stderr: format!("tachyon plan: {message}\n"),
                    code,
                }
            }
        }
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
                std::process::exit(EXIT_ERROR);
            }
        }
    }
    let out = render(&resolve(&dir), json);
    print!("{}", out.stdout);
    eprint!("{}", out.stderr);
    if out.code != 0 {
        std::process::exit(out.code);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: usize = 1 << 30;

    /// Qwen4-35B-A3B 4-bit: the resident plan is 28.5 GB.
    fn qwen4() -> Resident {
        Resident {
            dense: 1_600_000_000,
            expert_bytes: 24_200_000_000,
            records: 40 * 256,
            kv: 600_000_000,
            state: 700_000_000,
            snapshots: 400_000_000,
            scratch: 400_000_000,
            mlx_cache: 1 << 30,
            overhead: 96 << 20,
            host: 0,
            max_context: 32_768,
            prefill_chunk: 2048,
            prefix_slots: 8,
            ..Default::default()
        }
    }

    fn machine_of(total: usize) -> Machine {
        Machine {
            total: Some(total),
            available: None,
        }
    }

    #[test]
    fn the_qwen4_plan_fits_a_32_gib_mac_and_not_a_24_gib_one() {
        let plan = Plan::resident(qwen4(), machine_of(32 * GIB));
        assert!(plan.fits, "{}", plan.summary());
        assert!((28.0e9..29.0e9).contains(&(plan.total as f64)), "{plan:?}");
        let small = Plan::resident(qwen4(), machine_of(24 * GIB));
        assert!(!small.fits, "{}", small.summary());
        let failure = small.failure();
        assert!(failure.contains("TACHYON_MEM_BUDGET"), "{failure}");
        assert!(failure.contains("--force-load"), "{failure}");
        assert!(failure.contains("TACHYON_PREFILL_CHUNK"), "{failure}");
        assert!(!failure.contains("TACHYON_MAX_CONTEXT"), "{failure}");
    }

    #[test]
    fn mapped_weights_are_paged_not_resident() {
        let weights = qwen4().dense + qwen4().expert_bytes;
        let plan = Plan::resident(
            Resident {
                mapped: weights - 100_000_000,
                ..qwen4()
            },
            machine_of(24 * GIB),
        );
        assert!(plan.fits, "{}", plan.summary());
        assert_eq!(plan.resident_weights, 100_000_000);
        assert_eq!(plan.streamed_weights, weights - 100_000_000);
        assert!(plan.summary().contains("read on demand"));
        assert!(plan.warnings.iter().any(|w| w.contains("WEIGHTS_MMAP")));
        // More mapped bytes than weights is clamped, never negative.
        let all = Plan::resident(
            Resident {
                mapped: usize::MAX,
                ..qwen4()
            },
            Machine::default(),
        );
        assert_eq!(all.resident_weights, 0);
    }

    #[test]
    fn a_draft_model_counts_in_the_resident_plan() {
        let without = Plan::resident(qwen4(), machine_of(32 * GIB));
        let with = Plan::resident(
            Resident {
                drafter: 4_500_000_000,
                ..qwen4()
            },
            machine_of(32 * GIB),
        );
        assert_eq!(with.total, without.total + 4_500_000_000);
        // 28.5 GB fits 32 GiB (34.4 GB less 2 GB); the draft model tips it over.
        assert!(without.fits && !with.fits, "{}", with.summary());
        assert!(with.summary().contains("4.50 GB draft model"));
        assert!(with.failure().contains("4.50 GB draft model"));
        assert_eq!(with.json()["drafter_bytes"], 4_500_000_000u64);
    }

    fn budgeted(drafter: usize) -> Budgeted {
        Budgeted {
            budget: 20_000_000_000,
            dense: 1_600_000_000,
            expert_bytes: 25_000_000_000,
            resident_experts: 12_000_000_000,
            drafter,
            records: 10240,
            records_resident: 5000,
            kv: 600_000_000,
            state: 700_000_000,
            snapshots: 100_000_000,
            scratch: 100_000_000,
            mlx_cache: 256 << 20,
            prefetch: 100_000_000,
            overhead: 96 << 20,
            host: 0,
            max_context: 32_768,
            prefill_chunk: 512,
            prefix_slots: 1,
            warnings: Vec::new(),
        }
    }

    #[test]
    fn a_budgeted_plan_counts_the_draft_model_against_the_machine_not_the_budget() {
        let plain = Plan::budgeted(budgeted(0), machine_of(32 * GIB));
        assert!(plain.fits, "{}", plain.summary());
        assert_eq!(plain.streamed_weights, 13_000_000_000);
        assert!(plain.summary().contains("read on demand"));
        // The budget does not know the draft model: it still fits the budget,
        // and the machine limit sees the extra bytes.
        let with = Plan::budgeted(budgeted(2_000_000_000), machine_of(32 * GIB));
        assert_eq!(with.total, plain.total + 2_000_000_000);
        assert!(with.fits, "{}", with.summary());
        assert!(with.warnings.iter().any(|w| w.contains("draft model")));
        let over = Plan::budgeted(budgeted(2_000_000_000), machine_of(16 * GIB));
        assert!(!over.fits);
        assert!(
            over.failure().contains("this machine's"),
            "{}",
            over.failure()
        );
    }

    #[test]
    fn a_budget_above_the_machine_still_fails_on_machine_memory() {
        let plan = Plan::budgeted(
            Budgeted {
                budget: 32_000_000_000,
                ..budgeted(0)
            },
            machine_of(16_000_000_000),
        );
        assert!(!plan.fits, "{}", plan.summary());
        assert!(
            plan.failure().contains("this machine's 16.00 GB less 2 GB"),
            "{}",
            plan.failure()
        );
        assert!(plan.failure().contains("TACHYON_MAX_CONTEXT"));
    }

    #[test]
    fn a_machine_with_less_free_memory_only_advises() {
        let plan = Plan::resident(
            qwen4(),
            Machine {
                total: Some(64_000_000_000),
                available: Some(4_000_000_000),
            },
        );
        assert!(plan.fits, "{}", plan.summary());
        assert!(plan.advice.as_ref().unwrap().contains("free right now"));
        assert_eq!(decide(&Ok(plan), false), Decision::Load);
    }

    fn over() -> Plan {
        Plan::resident(qwen4(), machine_of(16 * GIB))
    }

    #[test]
    fn serve_refuses_an_over_budget_plan_and_force_load_overrides_it() {
        let plan = over();
        assert!(!plan.fits);
        match decide(&Ok(plan.clone()), false) {
            Decision::Refuse { why, code } => {
                assert_eq!(code, 1);
                assert!(why.contains("--force-load"), "{why}");
            }
            other => panic!("{other:?}"),
        }
        match decide(&Ok(plan), true) {
            Decision::Override(why) => assert!(why.contains("memory plan needs"), "{why}"),
            other => panic!("{other:?}"),
        }
        let fits = Plan::resident(qwen4(), machine_of(48 * GIB));
        assert_eq!(decide(&Ok(fits.clone()), false), Decision::Load);
        assert_eq!(decide(&Ok(fits), true), Decision::Load);
    }

    #[test]
    fn a_planner_gap_fails_open_and_an_invalid_budget_does_not() {
        let gap: Result<Plan, PlanError> = Err(PlanError::Unavailable("no switch_mlp".into()));
        for force in [false, true] {
            assert_eq!(
                decide(&gap, force),
                Decision::Unplanned("no switch_mlp".into())
            );
        }
        let bad: Result<Plan, PlanError> = Err(PlanError::Invalid(
            "TACHYON_MEM_BUDGET=abc is not a positive GB value".into(),
        ));
        assert!(matches!(
            decide(&bad, false),
            Decision::Refuse { code: 2, .. }
        ));
        assert!(matches!(decide(&bad, true), Decision::Override(_)));
        let small: Result<Plan, PlanError> = Err(PlanError::DoesNotFit("budget too small".into()));
        assert!(matches!(
            decide(&small, false),
            Decision::Refuse { code: 1, .. }
        ));
        assert!(matches!(decide(&small, true), Decision::Override(_)));
    }

    #[test]
    fn plan_exits_0_when_it_fits_1_when_it_does_not_and_2_on_an_error() {
        let fits = render(&Ok(Plan::resident(qwen4(), machine_of(48 * GIB))), false);
        assert_eq!(fits.code, 0);
        assert!(fits.stdout.starts_with("memory plan:"), "{}", fits.stdout);
        assert!(fits.stderr.is_empty());

        let no = render(&Ok(over()), false);
        assert_eq!(no.code, 1);
        assert!(no.stderr.contains("--force-load"), "{}", no.stderr);
        let no_json = render(&Ok(over()), true);
        assert_eq!(no_json.code, 1);
        let v: Value = serde_json::from_str(&no_json.stdout).expect("json");
        assert_eq!(v["fits"], false);
        assert!(v["failure"].as_str().is_some());

        let computed = render(&Err(PlanError::DoesNotFit("too small".into())), false);
        assert_eq!(computed.code, 1);
        for error in [
            PlanError::Invalid("bad budget".into()),
            PlanError::Unavailable("no config.json".into()),
        ] {
            let text = render(&Err(error.clone()), false);
            assert_eq!(text.code, 2, "{error:?}");
            assert!(text.stderr.contains(error.message()), "{}", text.stderr);
            let json = render(&Err(error), true);
            assert_eq!(json.code, 2);
            let v: Value = serde_json::from_str(&json.stdout).expect("json");
            assert_eq!(v["fits"], false);
        }
    }
}
