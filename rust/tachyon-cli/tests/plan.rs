//! `tachyon-cli plan` as the desktop calls it: an informational command with a
//! usage error, and the flag `serve` names for an override. The plan's own
//! arithmetic and exit codes are unit-tested in `src/plan.rs`, which builds
//! without MLX; these tests run the binary and need no checkpoint.

fn run(args: &[&str]) -> std::process::Output {
    std::process::Command::new(env!("CARGO_BIN_EXE_tachyon-cli"))
        .args(args)
        .output()
        .expect("run tachyon-cli")
}

#[test]
fn plan_help_names_the_model_and_json() {
    let out = run(&["plan", "--help"]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(
        text.contains("tachyon-cli plan [--model DIR] [--json]"),
        "{text}"
    );
}

#[test]
fn a_missing_checkpoint_is_an_error_before_a_load() {
    let out = run(&["plan", "--model", "/nonexistent-tachyon-checkpoint"]);
    // No config.json: the command cannot make a plan, and it says so instead
    // of starting a server.
    assert_eq!(out.status.code(), Some(2));
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(
        // The portable build has no planner and says so with the same code.
        err.contains("config.json")
            || err.contains("No such file")
            || err.contains("needs the mlx"),
        "{err}"
    );
}

#[test]
fn serve_names_the_override_that_ignores_an_over_budget_plan() {
    let out = run(&["serve", "--help"]);
    assert!(out.status.success());
    let text = String::from_utf8_lossy(&out.stdout);
    assert!(text.contains("--force-load"), "{text}");
    assert!(
        text.contains("over-budget plan fails before a weight byte"),
        "{text}"
    );
}

#[test]
fn an_unknown_argument_is_a_usage_error() {
    let out = run(&["plan", "--nope"]);
    assert_eq!(out.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&out.stderr).contains("unknown argument"));
}

#[test]
fn json_reports_an_error_as_a_plan_that_does_not_fit() {
    let out = run(&[
        "plan",
        "--json",
        "--model",
        "/nonexistent-tachyon-checkpoint",
    ]);
    assert_eq!(out.status.code(), Some(2));
    let v: serde_json::Value = serde_json::from_slice(&out.stdout).expect("one JSON object");
    assert_eq!(v["fits"], false);
    assert!(v["failure"].as_str().is_some_and(|f| !f.is_empty()));
}
