//! The ZAYA family entry of the model-family registry
//! ([`crate::family`]).

#[cfg(feature = "mlx")]
use std::path::Path;

use tachyon_core::Error;
use tachyon_core::architecture::Architecture;

use crate::chat_template::TemplateFamily;
use crate::family::{Family, Geometry, Tolerances};

pub const FAMILY: Family = Family {
    architecture: Architecture::Zaya,
    id: "zaya",
    run_env: "TACHYON_RUN_ZAYA",
    checkpoint_env: "TACHYON_ZAYA_DIR",
    default_dir: super::default_dir,
    template: TemplateFamily::Zaya,
    golden_dir: "src/zaya/golden",
    config: "config.json",
    template_cases: "template_cases.json",
    logits: "logits.json",
    parse_config,
    render: super::template::render,
    tolerances,
    load: LOAD,
};

#[cfg(feature = "mlx")]
const LOAD: Option<crate::family::LoadFn> = Some(load);

#[cfg(not(feature = "mlx"))]
const LOAD: Option<crate::family::LoadFn> = None;

fn parse_config(text: &str) -> Result<Geometry, Error> {
    let cfg = super::config::ZayaConfig::from_json_str(text)?;
    Ok(Geometry {
        vocab: cfg.vocab_size,
        hidden: cfg.hidden,
        layers: cfg.n_layers,
        experts: cfg.n_experts,
        top_k: 1,
        eos: cfg.eos_token_ids,
    })
}

/// Tolerances by load precision, from the measured parity table in
/// `docs/ZAYA.md`: (argmax margin in reference logits, minimum expert
/// agreement, minimum teacher-forced greedy agreement). bf16 is exact up to
/// rounding; quantized loads may flip near-ties.
pub fn tolerances(bits: Option<u8>) -> Tolerances {
    match bits {
        None | Some(16) => Tolerances {
            argmax_margin: 0.0,
            expert_agreement: Some(0.98),
            greedy: 1.0,
            logit: None,
        },
        Some(8) => Tolerances {
            argmax_margin: 0.5,
            expert_agreement: Some(0.95),
            greedy: 0.9,
            logit: None,
        },
        _ => Tolerances {
            argmax_margin: 1.5,
            expert_agreement: Some(0.85),
            greedy: 0.75,
            logit: None,
        },
    }
}

#[cfg(feature = "mlx")]
fn load(dir: &Path) -> Result<Box<dyn crate::family::ParityModel>, Error> {
    struct Parity {
        model: super::Model,
        cache: super::Cache,
        bits: Option<u8>,
    }

    impl crate::family::ParityModel for Parity {
        fn prefill(&mut self, ids: &[u32]) -> Result<Vec<f32>, Error> {
            self.cache = self.model.new_cache();
            self.model.forward(&mut self.cache, ids)?.to_vec_f32()
        }

        fn step(&mut self, token: u32) -> Result<Vec<f32>, Error> {
            self.model
                .forward_last(&mut self.cache, &[token])?
                .to_vec_f32()
        }

        fn bits(&self) -> Option<u8> {
            self.bits
        }
    }

    // The parity capture is bf16; `TACHYON_ZAYA_BITS` opts into the
    // quantized loads whose near-ties the tolerances above cover.
    let opts = match std::env::var("TACHYON_ZAYA_BITS") {
        Ok(_) => super::ZayaLoad::from_env()?,
        Err(_) => super::ZayaLoad::default(),
    };
    let model = super::Model::load(dir, &opts)?;
    let cache = model.new_cache();
    Ok(Box::new(Parity {
        model,
        cache,
        bits: opts.bits,
    }))
}
