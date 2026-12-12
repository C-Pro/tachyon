//! The result JSON a probe leaves behind, end to end, against a scripted
//! stand-in for `tools/bench-guard.sh` (`TACHYON_BENCH_GUARD`): no model is
//! loaded and the host's real guard and lock are never consulted.

use std::path::{Path, PathBuf};
use std::process::{Command, Output};

use serde_json::Value;

/// A guard script: `check` refuses unless `--force`, and every `sample`
/// reports `step` more swap-out pages than the call before it.
fn fake_guard(dir: &Path, step: u64) -> PathBuf {
    let script = dir.join("fake-guard.sh");
    let busy = r#""busy":"model process 7 is running","refusals":["model process 7 is running"],"swapouts":0,"page_size":16384,"gpu_util":null"#;
    std::fs::write(
        &script,
        format!(
            r#"#!/bin/sh
count="{dir}/count"
case "$1" in
  check)
    case " $* " in
      *" --force "*)
        echo '{{"ok":true,"forced":true,"plan_mb":0,"free_mb":10,{busy}}}' ;;
      *)
        echo '{{"ok":false,"forced":false,"plan_mb":0,"free_mb":10,{busy}}}'
        exit 3 ;;
    esac ;;
  sample)
    n=$(cat "$count" 2>/dev/null || echo 0)
    echo $((n + {step})) > "$count"
    echo "{{\"swapouts\":$n,\"page_size\":16384,\"gpu_util\":12.5,\"free_mb\":100}}" ;;
esac
"#,
            dir = dir.display(),
            step = step,
            busy = busy,
        ),
    )
    .unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    script
}

fn run(dir: &Path, step: u64, extra: &[&str]) -> (Output, PathBuf) {
    let result = dir.join("out").join("result.json");
    let out = Command::new(env!("CARGO_BIN_EXE_guard_selftest"))
        .env("TACHYON_BENCH_GUARD", fake_guard(dir, step))
        .env_remove("TACHYON_BENCH_FORCE")
        .arg("--result-json")
        .arg(&result)
        .args(extra)
        .output()
        .expect("run guard_selftest");
    (out, result)
}

fn temp(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("guard-cli-{name}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn read(path: &Path) -> Value {
    serde_json::from_str(&std::fs::read_to_string(path).expect("result json")).unwrap()
}

#[test]
fn a_quiet_run_writes_a_valid_result() {
    let dir = temp("quiet");
    let (out, path) = run(&dir, 0, &["--force"]);
    assert!(
        out.status.success(),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = read(&path);
    assert_eq!(json["schema"], "tachyon-bench-result/1");
    assert_eq!(json["bench"], "guard_selftest");
    assert_eq!(json["valid"], true);
    assert_eq!(json["invalid"], false);
    assert_eq!(json["completed"], true);
    // The override is recorded with what it overrode.
    assert_eq!(json["guard"]["forced"], true);
    assert_eq!(json["guard"]["refusals"][0], "model process 7 is running");
    assert!(json["guard"]["samples"].as_array().unwrap().len() >= 2);
    assert_eq!(json["guard"]["gpu_util_max"], 12.5);
    // The guard's flags are not the probe's arguments.
    assert_eq!(json["results"]["selftest"]["args"], serde_json::json!([]));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_swapped_run_is_invalid_in_the_json_and_exits_4() {
    let dir = temp("swap");
    // 20000 pages of 16 KiB between two samples is past 256 MiB.
    let (out, path) = run(&dir, 20_000, &["--force"]);
    assert_eq!(
        out.status.code(),
        Some(4),
        "{}",
        String::from_utf8_lossy(&out.stderr)
    );
    let json = read(&path);
    assert_eq!(json["invalid"], true);
    assert_eq!(json["valid"], false);
    assert_eq!(json["guard"]["invalid"], true);
    assert!(json["guard"]["swapout_bytes"].as_u64().unwrap() > 256 * 1024 * 1024);
    assert!(json["invalid_reason"].as_str().unwrap().contains("swapped"));
    std::fs::remove_dir_all(&dir).unwrap();
}

#[test]
fn a_busy_host_refuses_without_force_and_writes_nothing() {
    let dir = temp("busy");
    let (out, path) = run(&dir, 0, &[]);
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("refusing"));
    assert!(!path.exists());
    std::fs::remove_dir_all(&dir).unwrap();
}
