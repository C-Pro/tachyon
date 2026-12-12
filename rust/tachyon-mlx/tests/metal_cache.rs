//! Compiled Metal pipelines survive a process restart.
//!
//! The first start compiles a kernel and, after it has been used, writes its
//! pipeline to an `MTLBinaryArchive`; a second start of the same build opens
//! that archive and creates the pipeline from it without compiling. A changed
//! source under the same library and function name is a new key that replaces
//! the old archive, and archives of another build in the directory stay.
//!
//! Each step that needs a fresh process runs this test binary again, with
//! `METAL_CACHE_CHILD` naming the step.

use std::path::{Path, PathBuf};
use std::process::Command;

use tachyon_core::DType;
use tachyon_mlx::{
    MathMode, MetalOutput, MlxArray, eval, fused_kernel, metal_available, metal_cache_flush,
    metal_cache_stats,
};

const LIBRARY: &str = "tachyon_test_metal_cache";
const FUNCTION: &str = "tachyon_cache_add";
const SOURCE: &str = r#"
#include <metal_stdlib>
using namespace metal;
[[kernel]] void tachyon_cache_add(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* o [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  o[gid] = a[gid] + b[gid];
}
"#;
/// The same kernel under the same names with another source hash.
const SOURCE_CHANGED: &str = r#"
#include <metal_stdlib>
using namespace metal;
[[kernel]] void tachyon_cache_add(
    const device float* a [[buffer(0)]],
    const device float* b [[buffer(1)]],
    device float* o [[buffer(2)]],
    uint gid [[thread_position_in_grid]]) {
  o[gid] = a[gid] + b[gid];
}
// changed source: same kernel, different cache key
"#;

fn check_kernel(source: &str) {
    let kernel = fused_kernel(LIBRARY, source, FUNCTION, MathMode::Safe).unwrap();
    let a = MlxArray::from_f32(&[8], &[0.5, -1.0, 2.25, 3.0, -4.5, 0.0, 1.75, -0.25]).unwrap();
    let b = MlxArray::from_f32(&[8], &[1.5, -0.5, -3.25, 4.0, 0.0, 2.0, -1.75, 0.5]).unwrap();
    let out = kernel
        .launch(
            &[&a, &b],
            &[MetalOutput {
                shape: vec![8],
                dtype: DType::F32,
            }],
            &[],
            [8, 1, 1],
            [8, 1, 1],
        )
        .unwrap();
    eval(&out).unwrap();
    assert_eq!(
        out[0].to_vec_f32().unwrap(),
        vec![2.0, -1.5, -1.0, 7.0, -4.5, 2.0, 0.0, 0.25]
    );
}

fn files(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

fn archives(dir: &Path) -> Vec<String> {
    files(dir)
        .into_iter()
        .filter(|n| n.ends_with(".archive"))
        .collect()
}

/// This binary again, running step `step`, with its output.
fn child(step: &str, dir: &Path, extra: &[(&str, &str)]) -> (String, String) {
    let mut command = Command::new(std::env::current_exe().unwrap());
    command
        .args(["--exact", "pipelines_survive_a_restart", "--nocapture"])
        .env("METAL_CACHE_CHILD", step)
        .env("TACHYON_METAL_CACHE_DIR", dir)
        .env("TACHYON_METAL_CACHE", "1");
    for (key, value) in extra {
        // An empty value unsets the variable.
        if value.is_empty() {
            command.env_remove(key);
        } else {
            command.env(key, value);
        }
    }
    let out = command.output().unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    assert!(
        out.status.success(),
        "step {step} failed: {stdout}\n{stderr}"
    );
    assert!(
        stdout.contains(&format!("step-ok {step}")),
        "{stdout}\n{stderr}"
    );
    (stdout, stderr)
}

fn run_child(step: &str) {
    match step {
        // Source changed under the same names: a miss that writes.
        "changed" => {
            check_kernel(SOURCE_CHANGED);
            metal_cache_flush();
            let stats = metal_cache_stats();
            assert_eq!(
                (stats.compiles, stats.writes, stats.loads, stats.failures),
                (1, 1, 0, 0),
                "{stats:?}"
            );
        }
        // The same source again: the archive serves it, nothing compiles.
        "warm" => {
            check_kernel(SOURCE_CHANGED);
            metal_cache_flush();
            let stats = metal_cache_stats();
            assert!(stats.enabled, "{stats:?}");
            assert_eq!(stats.compiles, 0, "a warm start compiled: {stats:?}");
            assert_eq!(stats.writes, 0, "{stats:?}");
            assert_eq!(stats.pipelines, 1, "{stats:?}");
            assert_eq!(stats.loads, 1, "{stats:?}");
            assert_eq!(stats.failures, 0, "{stats:?}");
        }
        // Not on unless asked: unset or an off word; the kernel still runs.
        "off" => {
            check_kernel(SOURCE);
            let stats = metal_cache_stats();
            assert!(!stats.enabled, "{stats:?}");
            assert_eq!((stats.loads, stats.writes, stats.compiles), (0, 0, 1));
        }
        "unset-is-off" => {
            check_kernel(SOURCE);
            let stats = metal_cache_stats();
            assert!(!stats.enabled, "{stats:?}");
            assert_eq!((stats.loads, stats.writes), (0, 0));
        }
        "on-words" => {
            check_kernel(SOURCE_CHANGED);
            assert!(metal_cache_stats().enabled);
        }
        // An unusable directory: logged once, counted, the kernel still runs.
        "unwritable" => {
            check_kernel(SOURCE);
            check_kernel(SOURCE);
            let stats = metal_cache_stats();
            assert!(!stats.enabled, "{stats:?}");
            assert!(stats.failures >= 1, "{stats:?}");
        }
        // Leave with writes still queued: the exit must not crash or leave a
        // temp file behind.
        "exit-unflushed" => check_kernel(SOURCE),
        other => panic!("unknown step {other}"),
    }
    println!("step-ok {step}");
}

#[test]
fn pipelines_survive_a_restart() {
    if !metal_available() {
        eprintln!("skipping: no Metal device");
        return;
    }
    if let Ok(step) = std::env::var("METAL_CACHE_CHILD") {
        run_child(&step);
        return;
    }

    let dir: PathBuf =
        std::env::temp_dir().join(format!("tachyon-metal-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // SAFETY: this is the only test in this binary and it runs alone.
    unsafe {
        std::env::set_var("TACHYON_METAL_CACHE_DIR", &dir);
        std::env::set_var("TACHYON_METAL_CACHE", "1");
    }

    // First start: compiles, returns at once, and the archive follows.
    check_kernel(SOURCE);
    metal_cache_flush();
    let stats = metal_cache_stats();
    assert!(stats.enabled, "{stats:?}");
    assert_eq!(stats.dir, dir.to_string_lossy(), "{stats:?}");
    assert_eq!(
        (stats.compiles, stats.writes, stats.loads, stats.failures),
        (1, 1, 0, 0),
        "{stats:?}"
    );
    let first = archives(&dir);
    assert_eq!(first.len(), 1, "one archive per kernel: {first:?}");

    // What the next write must leave alone or clean: an archive of another
    // build of the same kernel, and a temp file of a writer that is gone.
    let name = &first[0];
    let identity = &name[name.find("~m").expect("build identity in the name")..];
    let prefix = &name[..name.find("~h").unwrap()];
    let other_build =
        format!("{prefix}~hdeadbeefdeadbeef~n1~m0~mlx0.0.0~t0.0.0~other~os1.0.0.archive");
    let orphan = format!("{prefix}~hfeedfacefeedface~n1{identity}.tmp.2147483646");
    std::fs::write(dir.join(&other_build), b"other build").unwrap();
    std::fs::write(dir.join(&orphan), b"killed writer").unwrap();

    // Same library and function, new source: a new key; the old archive of
    // this build goes, the other build's stays, the dead writer's temp goes.
    child("changed", &dir, &[]);
    let after = archives(&dir);
    assert_eq!(after.len(), 2, "{after:?}");
    assert!(after.contains(&other_build), "{after:?}");
    assert!(!after.contains(name), "the stale archive stayed: {after:?}");
    assert!(
        !files(&dir).contains(&orphan),
        "orphan temp file stayed: {:?}",
        files(&dir)
    );

    // Second start with the new source: nothing compiles.
    child("warm", &dir, &[]);

    // Off by default, and the switch takes the boolean-knob words.
    child("off", &dir, &[("TACHYON_METAL_CACHE", "OFF")]);
    child("off", &dir, &[("TACHYON_METAL_CACHE", "0")]);
    child("unset-is-off", &dir, &[("TACHYON_METAL_CACHE", "")]);
    child("on-words", &dir, &[("TACHYON_METAL_CACHE", " Yes ")]);

    // A directory that cannot be created is reported once, with the reason.
    let (_, stderr) = child(
        "unwritable",
        Path::new("/dev/null/tachyon-metal-cache"),
        &[],
    );
    assert_eq!(
        stderr.matches("metal pipeline cache:").count(),
        1,
        "{stderr}"
    );

    // A process that exits while its archive writes are queued ends cleanly.
    let quick = dir.join("quick");
    child("exit-unflushed", &quick, &[]);
    assert!(
        files(&quick).iter().all(|n| !n.contains(".tmp.")),
        "{:?}",
        files(&quick)
    );

    let _ = std::fs::remove_dir_all(&dir);
}
