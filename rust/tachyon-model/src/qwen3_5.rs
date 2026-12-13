//! Qwen3.5 dense text config (`Qwen3_5ForConditionalGeneration`), as
//! `mlx_lm/models/qwen3_5` reads it: the text model only; the vision tower
//! and the multi-token prediction head are not read.
//!
//! The core [`tachyon_core::config::ModelConfig`] requires the Qwen4 MoE and
//! hyper-connection fields, which a dense Qwen3.5 config does not have, so
//! this config parses its own fields.

use std::path::Path;

use serde::Deserialize;
use serde_json::Value;
use tachyon_core::config::{LayerType, LinearAttnConfig};
use tachyon_core::{Error, QuantSpec, architecture};

pub mod family;
pub mod template;

#[derive(Clone, Debug, PartialEq)]
pub struct Qwen35Config {
    pub hidden: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub n_kv_heads: usize,
    pub head_dim: usize,
    /// Width of the dense SwiGLU MLP.
    pub intermediate: usize,
    pub vocab: usize,
    pub eps: f32,
    pub layer_types: Vec<LayerType>,
    pub rope_theta: f32,
    /// `head_dim * partial_rotary_factor`.
    pub rope_dim: usize,
    pub linear: LinearAttnConfig,
    /// `q_proj` also produces a per-head sigmoid gate for the attention output.
    pub attn_output_gate: bool,
    pub tie_word_embeddings: bool,
    pub quant: Option<QuantSpec>,
    /// Every id in `eos_token_id`.
    pub eos: Vec<u32>,
}

#[derive(Deserialize)]
struct RawRope {
    rope_theta: Option<f64>,
    partial_rotary_factor: Option<f64>,
}

#[derive(Deserialize)]
struct RawQuant {
    group_size: usize,
    bits: u8,
    mode: String,
}

#[derive(Deserialize)]
struct RawText {
    hidden_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    #[serde(default)]
    head_dim: Option<usize>,
    intermediate_size: usize,
    vocab_size: usize,
    rms_norm_eps: f64,
    #[serde(default)]
    layer_types: Option<Vec<LayerType>>,
    #[serde(default)]
    full_attention_interval: Option<usize>,
    #[serde(default)]
    rope_parameters: Option<RawRope>,
    #[serde(default)]
    rope_theta: Option<f64>,
    #[serde(default)]
    partial_rotary_factor: Option<f64>,
    linear_num_key_heads: usize,
    linear_num_value_heads: usize,
    linear_key_head_dim: usize,
    linear_value_head_dim: usize,
    linear_conv_kernel_dim: usize,
    #[serde(default = "yes")]
    attn_output_gate: bool,
    #[serde(default)]
    tie_word_embeddings: Option<bool>,
    #[serde(default)]
    num_experts: usize,
    #[serde(default)]
    attention_bias: bool,
    #[serde(default)]
    eos_token_id: Option<Value>,
}

fn yes() -> bool {
    true
}

impl Qwen35Config {
    pub fn from_dir(dir: impl AsRef<Path>) -> Result<Self, Error> {
        let root = tachyon_core::config::read_checkpoint(dir.as_ref())?;
        architecture::require(&root, &[architecture::Architecture::Qwen35])
            .map_err(Error::InvalidConfig)?;
        Self::from_value(&root)
    }

    pub fn from_value(root: &Value) -> Result<Self, Error> {
        let text = match root.get("text_config") {
            Some(v) if v.is_object() => v,
            Some(_) => return Err(Error::InvalidConfig("text_config is not an object".into())),
            None => root,
        };
        let raw: RawText = serde_json::from_value(text.clone())
            .map_err(|e| Error::InvalidConfig(format!("text config: {e}")))?;
        let bad = |m: String| Err(Error::InvalidConfig(m));
        if raw.num_experts > 0 {
            return bad(format!(
                "this Qwen3.5 checkpoint has {} experts; only the dense models are supported",
                raw.num_experts
            ));
        }
        if raw.attention_bias {
            return bad("attention projections with biases are not supported".into());
        }
        if raw.num_hidden_layers == 0
            || raw.num_attention_heads == 0
            || raw.num_key_value_heads == 0
        {
            return bad("zero layers or attention heads".into());
        }
        let head_dim = raw
            .head_dim
            .filter(|&d| d > 0)
            .unwrap_or(raw.hidden_size / raw.num_attention_heads);
        let layer_types = match raw.layer_types {
            Some(t) if t.len() == raw.num_hidden_layers => t,
            Some(t) => {
                return bad(format!(
                    "layer_types has {} entries for {} layers",
                    t.len(),
                    raw.num_hidden_layers
                ));
            }
            None => {
                let every = raw.full_attention_interval.unwrap_or(4).max(1);
                (0..raw.num_hidden_layers)
                    .map(|i| {
                        if (i + 1) % every == 0 {
                            LayerType::FullAttention
                        } else {
                            LayerType::LinearAttention
                        }
                    })
                    .collect()
            }
        };
        // The defaults are mlx_lm's for a config that leaves them out.
        let rope = raw.rope_parameters.as_ref();
        let partial = rope
            .and_then(|r| r.partial_rotary_factor)
            .or(raw.partial_rotary_factor)
            .unwrap_or(0.25);
        let rope_theta = rope
            .and_then(|r| r.rope_theta)
            .or(raw.rope_theta)
            .unwrap_or(100_000.0);
        let rope_dim = ((head_dim as f64) * partial).round() as usize;
        if rope_dim == 0 || rope_dim > head_dim || !rope_dim.is_multiple_of(2) {
            return bad(format!("rope_dim {rope_dim} for head_dim {head_dim}"));
        }
        let quant = match root
            .get("quantization_config")
            .or_else(|| root.get("quantization"))
            .or_else(|| text.get("quantization_config"))
            .or_else(|| text.get("quantization"))
        {
            Some(v) => {
                let q: RawQuant = serde_json::from_value(v.clone())
                    .map_err(|e| Error::InvalidQuant(format!("{e}")))?;
                if q.group_size == 0 || q.bits == 0 || q.bits > 8 {
                    return Err(Error::InvalidQuant(format!(
                        "{} bits in groups of {}",
                        q.bits, q.group_size
                    )));
                }
                Some(QuantSpec {
                    group_size: q.group_size,
                    bits: q.bits,
                    mode: q.mode,
                })
            }
            None => None,
        };
        let eos = match raw
            .eos_token_id
            .as_ref()
            .or_else(|| root.get("eos_token_id"))
        {
            Some(Value::Number(n)) => n.as_u64().map(|v| vec![v as u32]).unwrap_or_default(),
            Some(Value::Array(a)) => a
                .iter()
                .filter_map(Value::as_u64)
                .map(|v| v as u32)
                .collect(),
            _ => Vec::new(),
        };
        let tie_word_embeddings = raw
            .tie_word_embeddings
            .or_else(|| root.get("tie_word_embeddings").and_then(Value::as_bool))
            .unwrap_or(false);
        Ok(Self {
            hidden: raw.hidden_size,
            n_layers: raw.num_hidden_layers,
            n_heads: raw.num_attention_heads,
            n_kv_heads: raw.num_key_value_heads,
            head_dim,
            intermediate: raw.intermediate_size,
            vocab: raw.vocab_size,
            eps: raw.rms_norm_eps as f32,
            layer_types,
            rope_theta: rope_theta as f32,
            rope_dim,
            linear: LinearAttnConfig {
                num_key_heads: raw.linear_num_key_heads,
                num_value_heads: raw.linear_num_value_heads,
                key_head_dim: raw.linear_key_head_dim,
                value_head_dim: raw.linear_value_head_dim,
                conv_kernel_dim: raw.linear_conv_kernel_dim,
            },
            attn_output_gate: raw.attn_output_gate,
            tie_word_embeddings,
            quant,
            eos,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    /// The published Qwen3.5 2B config without its vision part, cut to 8 layers.
    fn two_b() -> Value {
        json!({
            "architectures": ["Qwen3_5ForConditionalGeneration"],
            "model_type": "qwen3_5",
            "quantization": {"group_size": 64, "bits": 4, "mode": "affine"},
            "text_config": {
                "attn_output_gate": true,
                "eos_token_id": 248044,
                "full_attention_interval": 4,
                "head_dim": 256,
                "hidden_size": 2048,
                "intermediate_size": 6144,
                "layer_types": [
                    "linear_attention", "linear_attention", "linear_attention", "full_attention",
                    "linear_attention", "linear_attention", "linear_attention", "full_attention"
                ],
                "linear_conv_kernel_dim": 4,
                "linear_key_head_dim": 128,
                "linear_num_key_heads": 16,
                "linear_num_value_heads": 16,
                "linear_value_head_dim": 128,
                "max_position_embeddings": 262144,
                "num_attention_heads": 8,
                "num_hidden_layers": 8,
                "num_key_value_heads": 2,
                "rms_norm_eps": 1e-06,
                "tie_word_embeddings": true,
                "vocab_size": 248320,
                "rope_parameters": {
                    "mrope_interleaved": true,
                    "mrope_section": [11, 11, 10],
                    "rope_type": "default",
                    "rope_theta": 10000000,
                    "partial_rotary_factor": 0.25
                }
            },
            "tie_word_embeddings": true
        })
    }

    #[test]
    fn the_published_config_parses() {
        let c = Qwen35Config::from_value(&two_b()).unwrap();
        assert_eq!(
            (c.hidden, c.n_layers, c.n_heads, c.n_kv_heads),
            (2048, 8, 8, 2)
        );
        assert_eq!((c.head_dim, c.rope_dim, c.intermediate), (256, 64, 6144));
        assert_eq!(c.rope_theta, 1e7);
        assert_eq!(c.layer_types[3], LayerType::FullAttention);
        assert_eq!(c.layer_types[4], LayerType::LinearAttention);
        assert!(c.attn_output_gate && c.tie_word_embeddings);
        assert_eq!(
            c.quant.as_ref().map(|q| (q.bits, q.group_size)),
            Some((4, 64))
        );
        assert_eq!(c.eos, vec![248044]);
    }

    #[test]
    fn layer_types_follow_the_interval_when_absent() {
        let mut v = two_b();
        v["text_config"]
            .as_object_mut()
            .unwrap()
            .remove("layer_types");
        let c = Qwen35Config::from_value(&v).unwrap();
        let full: Vec<usize> = (0..8)
            .filter(|&i| c.layer_types[i] == LayerType::FullAttention)
            .collect();
        assert_eq!(full, vec![3, 7]);
    }

    #[test]
    fn moe_and_short_layer_lists_are_refused() {
        let mut v = two_b();
        v["text_config"]["num_experts"] = json!(256);
        assert!(Qwen35Config::from_value(&v).is_err());
        let mut v = two_b();
        v["text_config"]["num_hidden_layers"] = json!(24);
        assert!(Qwen35Config::from_value(&v).is_err());
    }
}
