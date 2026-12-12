//! `tachyon-cli doctor` as the binary exposes it: the JSON shape tools read,
//! the exit status a script gates on, and the usage error.

use serde_json::Value;

fn doctor(args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_tachyon-cli"))
        .args(args)
        .output()
        .expect("run tachyon-cli doctor")
}

#[test]
fn json_names_every_check_and_a_status() {
    let out = doctor(&["doctor", "--json"]);
    let v: Value =
        serde_json::from_slice(&out.stdout).expect("doctor --json writes one JSON object");
    assert_eq!(v["schema"].as_u64(), Some(1));
    assert!(matches!(v["status"].as_str(), Some("ok" | "warn" | "fail")));
    let checks = v["checks"].as_array().expect("checks array");
    for name in [
        "os", "chip", "memory", "swap", "disk", "prefix", "portable", "mlx", "metal",
    ] {
        assert!(
            checks.iter().any(|c| c["name"] == name),
            "missing {name}: {v}"
        );
    }
    // The exit status is the worst check; a failure is the only non-zero.
    assert_eq!(out.status.success(), v["status"] != "fail");
}

#[test]
fn an_unknown_argument_is_a_usage_error() {
    let out = doctor(&["doctor", "--nope"]);
    assert_eq!(out.status.code(), Some(2));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(err.contains("usage: tachyon-cli doctor [--json]"), "{err}");
    let help = doctor(&["doctor", "--help"]);
    assert!(help.status.success());
    assert!(String::from_utf8_lossy(&help.stdout).contains("usage: tachyon-cli doctor"));
}

#[test]
fn model_names_the_volume_the_disk_check_reads() {
    let dir = std::env::temp_dir().join("tachyon-doctor-model-arg");
    let out = doctor(&["doctor", "--json", "--model", &dir.display().to_string()]);
    let v: Value = serde_json::from_slice(&out.stdout).expect("one JSON object");
    let disk = v["checks"]
        .as_array()
        .and_then(|c| c.iter().find(|c| c["name"] == "disk"))
        .expect("disk check");
    let detail = disk["detail"].as_str().unwrap_or_default();
    assert!(detail.contains("tachyon-doctor-model-arg"), "{detail}");
}

#[test]
fn model_needs_a_directory() {
    let out = doctor(&["doctor", "--model"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("--model needs a directory"));
}
