#![cfg(any(feature = "portable", feature = "mlx"))]

use std::process::Command;

/// Removes the directory when the test ends, also when an assertion fails.
struct TempDir(std::path::PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn unsupported_checkpoint_is_rejected_before_weights_or_tokenizer() {
    let dir = std::env::temp_dir().join(format!("tachyon-unsupported-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let _cleanup = TempDir(dir.clone());
    std::fs::write(
        dir.join("config.json"),
        r#"{"architectures":["LlamaForCausalLM"]}"#,
    )
    .unwrap();
    #[cfg(feature = "portable")]
    {
        let error = tachyon_portable::PortableGraph::load(&dir, "cpu")
            .err()
            .expect("unsupported family")
            .to_string();
        assert!(
            error.contains("LlamaForCausalLM") && !error.contains("ZayaForCausalLM"),
            "{error}"
        );
    }
    let cases: &[(&[&str], bool)] = &[
        #[cfg(feature = "portable")]
        (&["--backend", "cpu"], false),
        #[cfg(feature = "mlx")]
        (&["--backend", "mlx"], true),
        #[cfg(feature = "mesh")]
        (&["--backend", "mlx", "--mesh", "127.0.0.1:1"], false),
    ];
    for &(args, supports_zaya) in cases {
        let out = Command::new(env!("CARGO_BIN_EXE_tachyon-cli"))
            .args(["serve", "--model"])
            .arg(&dir)
            .args(args)
            .output()
            .unwrap();
        assert!(!out.status.success(), "{args:?}");
        let err = String::from_utf8(out.stderr).unwrap();
        assert!(err.contains("LlamaForCausalLM"), "{args:?}: {err}");
        assert!(
            err.contains("Qwen4MoeForConditionalGeneration"),
            "{args:?}: {err}"
        );
        assert_eq!(
            err.contains("ZayaForCausalLM"),
            supports_zaya,
            "{args:?}: {err}"
        );
    }
}
