//! `tachyon-cli doctor`: the machine checks that decide whether `serve` can
//! run here, one line each with a fix. It reads the probe `report` uses
//! (`device::facts`) and loads no model, so it costs about a second.

use std::path::Path;

use serde_json::{Map, Value, json};

use crate::report::device;

/// Version of the `--json` object.
const SCHEMA: u32 = 1;
/// Free memory below this is a warning: the 35B checkpoint is ~32 GB resident.
const MEMORY_WARN: u64 = 8 << 30;
/// Free memory below this is a failure: loading cannot make progress.
const MEMORY_FAIL: u64 = 1 << 30;
/// The 35B checkpoint is about 32 GB resident; less total memory reads it from disk.
const MEMORY_TOTAL: u64 = 33 << 30;
/// On-disk prefix snapshots pause below 8 GB free (`TACHYON_PREFIX_DISK_RESERVE_GB`).
const DISK_WARN: u64 = 8 << 30;
/// A volume with less than this cannot hold a snapshot or a report.
const DISK_FAIL: u64 = 1 << 30;
/// Swap use above this is a warning: decode reads pages back from disk.
const SWAP_WARN: u64 = 1 << 30;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Level {
    Ok,
    Warn,
    Fail,
}

impl Level {
    fn as_str(self) -> &'static str {
        match self {
            Self::Ok => "ok",
            Self::Warn => "warn",
            Self::Fail => "fail",
        }
    }

    fn rank(self) -> u8 {
        match self {
            Self::Ok => 0,
            Self::Warn => 1,
            Self::Fail => 2,
        }
    }
}

#[derive(Debug)]
struct Check {
    name: &'static str,
    level: Level,
    detail: String,
    /// What to change; absent when the check passes.
    fix: Option<&'static str>,
}

impl Check {
    fn new(
        name: &'static str,
        level: Level,
        detail: impl Into<String>,
        fix: Option<&'static str>,
    ) -> Self {
        Self {
            name,
            level,
            detail: detail.into(),
            fix,
        }
    }

    /// One terminal line: level, name, detail, and the fix when there is one.
    fn line(&self) -> String {
        let mut line = format!(
            "{:<4} {:<8} {}",
            self.level.as_str(),
            self.name,
            self.detail
        );
        if let Some(fix) = self.fix {
            line.push_str(&format!(" (fix: {fix})"));
        }
        line
    }

    fn json(&self) -> Value {
        let mut out = Map::new();
        out.insert("name".into(), json!(self.name));
        out.insert("status".into(), json!(self.level.as_str()));
        out.insert("detail".into(), json!(self.detail));
        if let Some(fix) = self.fix {
            out.insert("fix".into(), json!(fix));
        }
        Value::Object(out)
    }
}

/// The worst level of `checks`.
fn status(checks: &[Check]) -> Level {
    checks
        .iter()
        .map(|c| c.level)
        .max_by_key(|l| l.rank())
        .unwrap_or(Level::Ok)
}

fn report(checks: &[Check]) -> Value {
    json!({
        "schema": SCHEMA,
        "status": status(checks).as_str(),
        "checks": checks.iter().map(Check::json).collect::<Vec<_>>(),
    })
}

pub fn run() {
    let mut json_out = false;
    for arg in std::env::args().skip(2) {
        match arg.as_str() {
            "--json" => json_out = true,
            "--help" | "-h" => {
                println!("usage: tachyon-cli doctor [--json]");
                return;
            }
            other => {
                eprintln!("tachyon doctor: unknown argument {other:?}");
                eprintln!("usage: tachyon-cli doctor [--json]");
                std::process::exit(2);
            }
        }
    }
    let checks = checks();
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report(&checks)).expect("doctor report serializes")
        );
    } else {
        for check in &checks {
            println!("{}", check.line());
        }
        let count = |level| checks.iter().filter(|c| c.level == level).count();
        println!(
            "tachyon doctor: {} ok, {} warn, {} fail",
            count(Level::Ok),
            count(Level::Warn),
            count(Level::Fail)
        );
    }
    if status(&checks) == Level::Fail {
        std::process::exit(1);
    }
}

fn checks() -> Vec<Check> {
    let facts = device::facts();
    let arch = facts["os"]["arch"]
        .as_str()
        .unwrap_or(std::env::consts::ARCH);
    let features: Vec<String> = facts["cpu"]["features"]
        .as_array()
        .map(|a| {
            a.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();
    let mut out = vec![
        os_check(&facts),
        chip_check(&facts),
        memory_check(
            facts["memory"]["total_bytes"].as_u64(),
            facts["memory"]["available_bytes"].as_u64(),
        ),
        swap_check(
            facts["memory"]["swap_total_bytes"].as_u64(),
            facts["memory"]["swap_used_bytes"].as_u64(),
        ),
        disk_check(&crate::model_dir(), &device::private_strings()),
        portable_check(arch, &features, &portable_sets()),
    ];
    out.extend(mlx_checks());
    out
}

fn os_check(facts: &Value) -> Check {
    let field = |key: &str| facts["os"][key].as_str().unwrap_or_default();
    let (name, version, arch) = (field("name"), field("version"), field("arch"));
    let parts: Vec<&str> = [name, version, arch]
        .into_iter()
        .filter(|part| !part.is_empty())
        .collect();
    if name.is_empty() {
        Check::new(
            "os",
            Level::Warn,
            "the OS name is not reported by this platform",
            Some("attach `tachyon-cli doctor --json` to a bug report"),
        )
    } else {
        Check::new("os", Level::Ok, parts.join(" "), None)
    }
}

fn chip_check(facts: &Value) -> Check {
    let brand = facts["cpu"]["brand"].as_str().filter(|b| !b.is_empty());
    let logical = facts["cpu"]["logical"].as_u64();
    let detail = match (brand, logical) {
        (Some(brand), Some(n)) => format!("{brand}, {n} logical cores"),
        (Some(brand), None) => brand.to_string(),
        (None, Some(n)) => format!("{n} logical cores"),
        (None, None) => "the CPU is not reported on this platform".to_string(),
    };
    Check::new("chip", Level::Ok, detail, None)
}

fn memory_check(total: Option<u64>, free: Option<u64>) -> Check {
    let (Some(total), Some(free)) = (total, free) else {
        return Check::new(
            "memory",
            Level::Warn,
            "total and free memory are not reported on this platform",
            Some("check free memory with the system tools before loading a model"),
        );
    };
    let detail = format!("{} free of {}", gb(free), gb(total));
    if free < MEMORY_FAIL {
        Check::new(
            "memory",
            Level::Fail,
            detail,
            Some("close other apps or use a machine with more memory; loading will swap or fail"),
        )
    } else if free < MEMORY_WARN || total < MEMORY_TOTAL {
        Check::new(
            "memory",
            Level::Warn,
            detail,
            Some(
                "close other apps; the 35B checkpoint is about 32 GB resident, and portable runs read it from disk",
            ),
        )
    } else {
        Check::new("memory", Level::Ok, detail, None)
    }
}

fn swap_check(total: Option<u64>, used: Option<u64>) -> Check {
    let (Some(total), Some(used)) = (total, used) else {
        return Check::new(
            "swap",
            Level::Warn,
            "swap use is not reported on this platform",
            Some("check the system's swap before loading a model"),
        );
    };
    let detail = format!("{} used of {}", gb(used), gb(total));
    if used > SWAP_WARN {
        Check::new(
            "swap",
            Level::Warn,
            detail,
            Some("stop other memory-heavy apps; swapped pages slow every decode step"),
        )
    } else {
        Check::new("swap", Level::Ok, detail, None)
    }
}

fn disk_check(dir: &Path, private: &[(String, &'static str)]) -> Check {
    let shown = device::redact_str(&dir.display().to_string(), private);
    let free = device::disk_free(dir);
    disk_check_bytes(
        free.map(|(free, _)| free),
        free.map(|(_, total)| total),
        &shown,
    )
}

/// Disk space the checkpoint directory's volume reports; its own check so the
/// thresholds can be read without a real volume.
fn disk_check_bytes(free: Option<u64>, total: Option<u64>, shown: &str) -> Check {
    let (Some(free), Some(total)) = (free, total) else {
        return Check::new(
            "disk",
            Level::Warn,
            format!("free space of {shown} is not reported on this platform"),
            Some("keep the checkpoint's volume free by hand"),
        );
    };
    let detail = format!("{} free of {} in {shown}", gb(free), gb(total));
    if free < DISK_FAIL {
        Check::new(
            "disk",
            Level::Fail,
            detail,
            Some("free space before the checkpoint, prefix snapshots or a report is written"),
        )
    } else if free < DISK_WARN {
        Check::new(
            "disk",
            Level::Warn,
            detail,
            Some("prefix snapshots pause below 8 GB free; free space or set TACHYON_PREFIX_DISK=0"),
        )
    } else {
        Check::new("disk", Level::Ok, detail, None)
    }
}

fn portable_sets() -> Vec<&'static str> {
    #[cfg(feature = "portable")]
    {
        tachyon_portable::available()
    }
    #[cfg(not(feature = "portable"))]
    {
        Vec::new()
    }
}

fn portable_check(arch: &str, features: &[String], sets: &[&str]) -> Check {
    if sets.is_empty() {
        return Check::new(
            "portable",
            Level::Warn,
            "the portable backend is not in this build",
            Some("rebuild with --features portable, or use the MLX build on Apple Silicon"),
        );
    }
    let has = |name: &str| features.iter().any(|f| f.as_str() == name);
    if arch == "aarch64" {
        if sets.contains(&"neon-i8") {
            let detail = if has("i8mm") {
                "neon-i8 (dotprod, i8mm)"
            } else {
                "neon-i8 (dotprod)"
            };
            Check::new("portable", Level::Ok, detail, None)
        } else {
            Check::new(
                "portable",
                Level::Warn,
                "no dotprod: the portable backend runs its reference kernels",
                Some("none: it still runs, slower; an Apple Silicon MLX build is the fast path"),
            )
        }
    } else if arch == "x86_64" {
        Check::new(
            "portable",
            Level::Ok,
            "x86_64: the portable backend runs its reference kernels",
            None,
        )
    } else {
        Check::new(
            "portable",
            Level::Ok,
            format!("{arch}: the portable backend runs its reference kernels"),
            None,
        )
    }
}

#[cfg(feature = "mlx")]
fn mlx_checks() -> [Check; 2] {
    // No quantized matmul here: `report`'s probe measures one, doctor only
    // needs the linked version and the device.
    let version = tachyon_mlx::mlx_version();
    let backend = tachyon_mlx::compute_backend();
    let arch = tachyon_mlx::gpu_architecture();
    let mlx = if version.is_empty() {
        Check::new(
            "mlx",
            Level::Fail,
            "MLX is linked but reports no version",
            Some("reinstall the release bundle, or rebuild with --features mlx"),
        )
    } else if backend == "metal" {
        let detail = if arch.is_empty() {
            format!("MLX {version} on Metal")
        } else {
            format!("MLX {version} on Metal ({arch})")
        };
        Check::new("mlx", Level::Ok, detail, None)
    } else {
        Check::new(
            "mlx",
            Level::Warn,
            format!("MLX {version} runs on the CPU backend"),
            Some("Metal needs an Apple Silicon Mac and the release bundle's lib/"),
        )
    };
    let metal = if tachyon_mlx::metal_available() {
        let detail = if arch.is_empty() {
            "Metal device available".to_string()
        } else {
            format!("Metal device available ({arch})")
        };
        Check::new("metal", Level::Ok, detail, None)
    } else {
        Check::new(
            "metal",
            Level::Fail,
            "no Metal device, so MLX runs on the CPU",
            Some(
                "an Apple Silicon Mac; install the release bundle with lib/ or rebuild with --features mlx",
            ),
        )
    };
    [mlx, metal]
}

#[cfg(not(feature = "mlx"))]
fn mlx_checks() -> [Check; 2] {
    if std::env::consts::OS == "macos" {
        [
            Check::new(
                "mlx",
                Level::Warn,
                "MLX is not in this build",
                Some("rebuild with --features mlx (the default on Apple Silicon)"),
            ),
            Check::new(
                "metal",
                Level::Warn,
                "not checked: this build has no MLX",
                Some("rebuild with --features mlx"),
            ),
        ]
    } else {
        [
            Check::new(
                "mlx",
                Level::Ok,
                "not available on this OS; the portable backend runs",
                None,
            ),
            Check::new("metal", Level::Ok, "not available on this OS", None),
        ]
    }
}

fn gb(bytes: u64) -> String {
    format!("{:.1} GiB", bytes as f64 / (1u64 << 30) as f64)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1 << 30;

    #[test]
    fn memory_warns_under_eight_gib_and_fails_under_one() {
        assert_eq!(
            memory_check(Some(48 * GIB), Some(20 * GIB)).level,
            Level::Ok
        );
        assert_eq!(
            memory_check(Some(48 * GIB), Some(4 * GIB)).level,
            Level::Warn
        );
        assert_eq!(
            memory_check(Some(48 * GIB), Some(GIB / 2)).level,
            Level::Fail
        );
        assert_eq!(memory_check(None, None).level, Level::Warn);
        // 12 GiB free on a 16 GiB machine: enough now, but the checkpoint reads from disk.
        assert_eq!(
            memory_check(Some(16 * GIB), Some(12 * GIB)).level,
            Level::Warn
        );
    }

    #[test]
    fn swap_over_one_gib_is_a_warning() {
        assert_eq!(swap_check(Some(4 * GIB), Some(GIB / 2)).level, Level::Ok);
        assert_eq!(swap_check(Some(4 * GIB), Some(2 * GIB)).level, Level::Warn);
        assert!(swap_check(Some(4 * GIB), Some(2 * GIB)).fix.is_some());
    }

    #[test]
    fn disk_fails_under_one_gib_and_warns_under_the_snapshot_reserve() {
        let dir = "~/.cache/qwen4-35b";
        let fail = disk_check_bytes(Some(GIB / 2), Some(1000 * GIB), dir);
        assert_eq!(fail.level, Level::Fail);
        assert!(fail.detail.contains(dir));
        assert!(fail.fix.is_some());
        assert_eq!(
            disk_check_bytes(Some(3 * GIB), Some(1000 * GIB), dir).level,
            Level::Warn
        );
        assert_eq!(
            disk_check_bytes(Some(50 * GIB), Some(1000 * GIB), dir).level,
            Level::Ok
        );
        assert_eq!(disk_check_bytes(None, None, dir).level, Level::Warn);
    }

    #[test]
    fn portable_marks_dotprod_kernels_ok_and_their_absence_a_warning() {
        let neon = vec!["neon".to_string()];
        let dotprod = vec!["neon".to_string(), "dotprod".to_string()];
        assert_eq!(
            portable_check("aarch64", &neon, &["cpu"]).level,
            Level::Warn
        );
        assert_eq!(
            portable_check("aarch64", &dotprod, &["cpu", "neon-i8"]).level,
            Level::Ok
        );
        assert_eq!(portable_check("x86_64", &[], &["cpu"]).level, Level::Ok);
        assert_eq!(portable_check("aarch64", &dotprod, &[]).level, Level::Warn);
    }

    #[test]
    fn a_line_carries_the_level_name_detail_and_fix() {
        let warn = Check::new("swap", Level::Warn, "2.0 GiB used", Some("close apps"));
        assert_eq!(warn.line(), "warn swap     2.0 GiB used (fix: close apps)");
        let ok = Check::new("os", Level::Ok, "macOS 26.1 (aarch64)", None);
        assert_eq!(ok.line(), "ok   os       macOS 26.1 (aarch64)");
    }

    #[test]
    fn json_status_is_the_worst_check_and_only_keeps_a_fix() {
        let ok = Check::new("os", Level::Ok, "macOS", None);
        let warn = Check::new("swap", Level::Warn, "2.0 GiB used", Some("close apps"));
        let fail = Check::new("disk", Level::Fail, "0.5 GiB free", Some("free space"));
        let v = report(&[ok, warn, fail]);
        assert_eq!(v["schema"].as_u64(), Some(u64::from(SCHEMA)));
        assert_eq!(v["status"], "fail");
        assert_eq!(v["checks"][1]["status"], "warn");
        assert_eq!(v["checks"][2]["fix"], "free space");
        assert!(v["checks"][0].get("fix").is_none());
    }
}
