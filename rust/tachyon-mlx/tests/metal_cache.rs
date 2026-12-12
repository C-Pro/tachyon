//! Compiled Metal pipelines survive a process restart.
//!
//! The first start compiles a kernel and writes its pipeline to an
//! `MTLBinaryArchive`; a second start of the same build opens that archive and
//! creates the pipeline from it. A changed source key must be a miss.

use std::path::Path;
use std::process::Command;

use tachyon_core::DType;
use tachyon_mlx::{
    MathMode, MetalOutput, MlxArray, eval, fused_kernel, metal_available, metal_cache_stats,
};

const LIBRARY: &str = "tachyon_test_metal_cache";
const LIBRARY_STALE: &str = "tachyon_test_metal_cache_stale";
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
const SOURCE_STALE: &str = r#"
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

fn check_kernel(library: &str, source: &str) {
    let kernel = fused_kernel(library, source, FUNCTION, MathMode::Safe).unwrap();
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

fn archive_count(dir: &Path) -> usize {
    std::fs::read_dir(dir)
        .unwrap()
        .filter(|entry| {
            entry
                .as_ref()
                .unwrap()
                .path()
                .extension()
                .is_some_and(|ext| ext == "archive")
        })
        .count()
}

#[test]
fn second_start_loads_the_archive() {
    if !metal_available() {
        eprintln!("skipping: no Metal device");
        return;
    }
    if std::env::var_os("METAL_CACHE_CHILD").is_some() {
        check_kernel(LIBRARY, SOURCE);
        let stats = metal_cache_stats();
        assert!(stats.enabled, "{stats:?}");
        assert_eq!(
            stats.writes, 0,
            "the second start must not write: {stats:?}"
        );
        assert!(stats.loads >= 1, "the second start must load: {stats:?}");
        assert_eq!(stats.failures, 0, "{stats:?}");
        println!(
            "cache-second-start loads={} writes={}",
            stats.loads, stats.writes
        );
        return;
    }

    let dir = std::env::temp_dir().join(format!("tachyon-metal-cache-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    // SAFETY: this is the only test in this binary and it runs alone.
    unsafe {
        std::env::set_var("TACHYON_METAL_CACHE_DIR", &dir);
        std::env::remove_var("TACHYON_METAL_CACHE");
    }

    check_kernel(LIBRARY, SOURCE);
    let stats = metal_cache_stats();
    assert!(stats.enabled, "{stats:?}");
    assert_eq!(stats.dir, dir.to_string_lossy(), "{stats:?}");
    assert_eq!(stats.writes, 1, "{stats:?}");
    assert_eq!(stats.loads, 0, "{stats:?}");
    assert_eq!(stats.failures, 0, "{stats:?}");
    assert_eq!(archive_count(&dir), 1, "one archive per kernel");

    // A changed source is a different key: it compiles and writes, never loads.
    check_kernel(LIBRARY_STALE, SOURCE_STALE);
    let stats = metal_cache_stats();
    assert_eq!(stats.writes, 2, "{stats:?}");
    assert_eq!(stats.loads, 0, "{stats:?}");
    assert_eq!(stats.failures, 0, "{stats:?}");

    let out = Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "second_start_loads_the_archive", "--nocapture"])
        .env("METAL_CACHE_CHILD", "1")
        .env("TACHYON_METAL_CACHE_DIR", &dir)
        .env_remove("TACHYON_METAL_CACHE")
        .output()
        .unwrap();
    let stdout = String::from_utf8_lossy(&out.stdout);
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        out.status.success(),
        "second start failed: {stdout}\n{stderr}"
    );
    assert!(stdout.contains("cache-second-start"), "{stdout}\n{stderr}");
}
