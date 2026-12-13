//! The Qwen3.5 family entry of the model-family registry
//! ([`crate::family`]).
//!
//! The portable backend (`tachyon-portable`) runs Qwen3.5; this crate has no
//! Qwen3.5 model, so the entry has no loader. Its goldens come from the tiny
//! Qwen3.5 fixture of `tachyon-torch` (weights from `gen_tiny_qwen3_5.py`,
//! logits from mlx_lm), and its template cases from the checkpoints'
//! `chat_template.jinja`.

use std::path::PathBuf;

use tachyon_core::Error;
use tachyon_core::architecture::Architecture;

use crate::chat_template::TemplateFamily;
use crate::family::{Family, Geometry, Tolerances};

pub const FAMILY: Family = Family {
    architecture: Architecture::Qwen35,
    run_env: "TACHYON_RUN_QWEN35",
    default_dir,
    template: TemplateFamily::Qwen35,
    golden_dir: "src/qwen3_5/golden",
    config: "config.json",
    template_cases: "template_cases.json",
    logits: "logits.json",
    parse_config,
    render: |template, messages, tools| template.render(messages, tools),
    tolerances,
    load: None,
};

/// The tiny fixture the goldens were captured from.
fn default_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../tachyon-torch/fixtures/tiny-qwen3_5")
}

fn parse_config(text: &str) -> Result<Geometry, Error> {
    let value: serde_json::Value =
        serde_json::from_str(text).map_err(|e| Error::InvalidConfig(e.to_string()))?;
    let cfg = super::Qwen35Config::from_value(&value)?;
    Ok(Geometry {
        vocab: cfg.vocab,
        hidden: cfg.hidden,
        layers: cfg.n_layers,
        // Dense: one MLP, always used.
        experts: 1,
        top_k: 1,
        eos: cfg.eos,
    })
}

/// No loader here measures this family, so drift is logged, not gated; the
/// portable backend's own parity tests bound it.
fn tolerances(_bits: Option<u8>) -> Tolerances {
    Tolerances {
        argmax_margin: 0.0,
        expert_agreement: None,
        greedy: 1.0,
        logit: None,
    }
}
