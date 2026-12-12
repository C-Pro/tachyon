//! The Qwen4 family entry of the model-family registry
//! ([`crate::family`]).

#[cfg(feature = "mlx")]
use std::path::Path;

use tachyon_core::Error;
use tachyon_core::architecture::Architecture;

use crate::chat_template::{ChatTemplate, Message, TemplateError, TemplateFamily, ToolSpec};
use crate::family::{Family, Geometry, Tolerances};

pub const FAMILY: Family = Family {
    architecture: Architecture::Qwen4,
    id: "qwen4",
    run_env: "TACHYON_RUN_QWEN4",
    checkpoint_env: "TACHYON_QWEN4_DIR",
    default_dir: crate::default_checkpoint_dir,
    template: TemplateFamily::Qwen,
    golden_dir: "src/qwen4/golden",
    config: "qwen4_35b_config.json",
    template_cases: "template_cases.json",
    logits: "logits.json",
    parse_config,
    render,
    tolerances,
    load: LOAD,
};

#[cfg(feature = "mlx")]
const LOAD: Option<crate::family::LoadFn> = Some(load);

#[cfg(not(feature = "mlx"))]
const LOAD: Option<crate::family::LoadFn> = None;

fn parse_config(text: &str) -> Result<Geometry, Error> {
    let cfg = super::config::Qwen4Config::from_json_str(text)?;
    Ok(Geometry {
        vocab: cfg.vocab,
        hidden: cfg.hidden,
        layers: cfg.n_layers,
        experts: cfg.n_experts,
        top_k: cfg.top_k,
        eos: vec![cfg.eos],
    })
}

fn render(
    template: &ChatTemplate,
    messages: &[Message],
    tools: &[ToolSpec],
) -> Result<String, TemplateError> {
    template.render(messages, tools)
}

/// The 4-bit checkpoint is the oracle itself; every row matched it exactly
/// when the golden was captured, so the bound is one f32 step, not a
/// tolerance chosen to fit.
fn tolerances(_bits: Option<u8>) -> Tolerances {
    Tolerances {
        argmax_margin: 0.0,
        expert_agreement: None,
        greedy: 1.0,
        logit: Some(1e-3),
    }
}

#[cfg(feature = "mlx")]
fn load(dir: &Path) -> Result<Box<dyn crate::family::ParityModel>, Error> {
    struct Parity {
        model: super::model::Model,
        cache: super::cache::Cache,
    }

    impl crate::family::ParityModel for Parity {
        fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>, Error> {
            self.cache = self.model.new_cache();
            self.model
                .forward_cached(&mut self.cache, ids)?
                .to_vec_f32()
        }

        fn step(&mut self, token: u32) -> Result<Vec<f32>, Error> {
            let all = self
                .model
                .forward_cached(&mut self.cache, &[token])?
                .to_vec_f32()?;
            let vocab = self.model.cfg.vocab;
            Ok(all[all.len() - vocab..].to_vec())
        }

        fn bits(&self) -> Option<u8> {
            None
        }
    }

    let model = super::model::Model::load_dir(dir)?;
    let cache = model.new_cache();
    Ok(Box::new(Parity { model, cache }))
}
