//! Architecture names declared by checkpoint configs and the models each loader implements.

use serde_json::Value;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Architecture {
    Qwen4,
    Zaya,
    /// Qwen3.5 dense text models (the vision tower is not read).
    Qwen35,
}

impl Architecture {
    fn names(self) -> &'static [&'static str] {
        match self {
            Self::Qwen4 => &["Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"],
            Self::Zaya => &["ZayaForCausalLM"],
            Self::Qwen35 => &["Qwen3_5ForConditionalGeneration", "Qwen3_5ForCausalLM"],
        }
    }
}

pub const QWEN4: &[Architecture] = &[Architecture::Qwen4];
pub const MLX: &[Architecture] = &[Architecture::Qwen4, Architecture::Zaya];
pub const TORCH: &[Architecture] = &[Architecture::Qwen4, Architecture::Zaya];
pub const PORTABLE: &[Architecture] = &[Architecture::Qwen4, Architecture::Qwen35];
const ALL: &[Architecture] = &[
    Architecture::Qwen4,
    Architecture::Zaya,
    Architecture::Qwen35,
];

pub fn identify<'a>(
    names: impl Iterator<Item = &'a str>,
    supported: &[Architecture],
) -> Option<Architecture> {
    let mut known =
        names.filter_map(|name| ALL.iter().copied().find(|a| a.names().contains(&name)));
    let family = known.next()?;
    // Aliases can describe one model, but two different families cannot.
    (supported.contains(&family) && known.all(|a| a == family)).then_some(family)
}

pub fn require(config: &Value, supported: &[Architecture]) -> Result<Architecture, String> {
    identify(names(config), supported).ok_or_else(|| {
        let choices: Vec<_> = supported
            .iter()
            .flat_map(|a| a.names().iter().copied())
            .collect();
        format!(
            "unsupported checkpoint architecture: config.json architectures = {}; supported: {}",
            config["architectures"],
            if choices.is_empty() {
                "none".into()
            } else {
                choices.join(", ")
            }
        )
    })
}

pub fn names(config: &Value) -> impl Iterator<Item = &str> {
    config["architectures"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn recognized_classes_are_backend_specific() {
        for class in ["Qwen4MoeForConditionalGeneration", "Qwen4MoeForCausalLM"] {
            let cfg = json!({"architectures": [class]});
            assert_eq!(require(&cfg, QWEN4).unwrap(), Architecture::Qwen4);
            assert_eq!(require(&cfg, MLX).unwrap(), Architecture::Qwen4);
        }
        let cfg = json!({"architectures": ["ZayaForCausalLM"]});
        assert_eq!(require(&cfg, MLX).unwrap(), Architecture::Zaya);
        assert_eq!(require(&cfg, TORCH).unwrap(), Architecture::Zaya);
        let error = require(&cfg, QWEN4).unwrap_err();
        let (_, choices) = error.split_once("supported: ").unwrap();
        assert!(choices.contains("Qwen4MoeForConditionalGeneration"));
        assert!(!choices.contains("ZayaForCausalLM"));
    }

    #[test]
    fn qwen3_5_is_portable_only() {
        let cfg = json!({"architectures": ["Qwen3_5ForConditionalGeneration"]});
        assert_eq!(require(&cfg, PORTABLE).unwrap(), Architecture::Qwen35);
        for other in [QWEN4, MLX, TORCH] {
            assert!(require(&cfg, other).is_err());
        }
        let mixed = json!({"architectures": ["Qwen3_5ForCausalLM", "Qwen4MoeForCausalLM"]});
        assert!(require(&mixed, PORTABLE).is_err());
    }

    #[test]
    fn model_type_is_not_a_fallback_for_missing_or_unknown_architectures() {
        for cfg in [
            json!({"model_type": "zaya"}),
            json!({"architectures": []}),
            json!({"architectures": ["Qwen4MoeForSequenceClassification"]}),
            json!({"architectures": ["Qwen4MoeForCausalLM", "ZayaForCausalLM"]}),
        ] {
            assert!(require(&cfg, MLX).is_err());
        }
    }
}
