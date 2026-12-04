//! Which Hugging Face architectures this reader converts, and the
//! metadata the converter writes for them.
//!
//! One row per architecture. A row is added only with the evidence
//! `tests/hf_matches_converter.rs` produces: the directory read here is
//! byte-identical to what the pinned `convert_hf_to_gguf.py` wrote from
//! the same checkpoint. Everything not in [`ARCHS`] is refused by name.

use std::collections::HashMap;
use std::path::Path;

use serde_json::Value;

use super::config::{as_f32, as_u32, kind, Config, CONFIG};
use super::HfError;
use crate::GgufValue;

pub(crate) struct HfArch {
    /// `config.json` `architectures[0]`.
    pub hf: &'static str,
    /// `general.architecture`.
    pub gguf: &'static str,
    /// The GGUF tensor bases llama.cpp's `MODEL_TENSORS[arch]` lists
    /// that a checkpoint of this architecture can carry. A Hugging Face
    /// tensor that maps to a base outside this list is one the
    /// converter cannot map either.
    pub tensors: &'static [&'static str],
    /// `config.json` keys the converter reads through `transformers`'
    /// `AutoConfig`, which fills a missing one with a class default this
    /// reader does not reproduce. Absent means refused.
    pub required: &'static [&'static str],
}

const QWEN2_TENSORS: &[&str] = &[
    "token_embd",
    "output_norm",
    "output",
    "attn_norm",
    "attn_q",
    "attn_k",
    "attn_v",
    "attn_output",
    "ffn_norm",
    "ffn_gate",
    "ffn_down",
    "ffn_up",
];

const QWEN3_TENSORS: &[&str] = &[
    "token_embd",
    "output_norm",
    "output",
    "attn_norm",
    "attn_q",
    "attn_q_norm",
    "attn_k",
    "attn_k_norm",
    "attn_v",
    "attn_output",
    "ffn_norm",
    "ffn_gate",
    "ffn_down",
    "ffn_up",
];

/// Every row's tokenizer is the converter's `_set_vocab_gpt2`
/// (byte-level BPE from `tokenizer.json`, see `super::vocab`), which
/// `Qwen2Model.set_vocab` falls back to when there is no
/// `tokenizer.model`. A row with another tokenizer needs that path
/// first.
pub(crate) const ARCHS: &[HfArch] = &[
    // conversion/qwen.py `Qwen2Model`, registered for
    // `Qwen2ForCausalLM` (and others this reader does not take).
    HfArch {
        hf: "Qwen2ForCausalLM",
        gguf: "qwen2",
        tensors: QWEN2_TENSORS,
        required: &[],
    },
    // conversion/qwen.py `Qwen3Model(Qwen2Model)`.
    HfArch {
        hf: "Qwen3ForCausalLM",
        gguf: "qwen3",
        tensors: QWEN3_TENSORS,
        // `Qwen3Config(head_dim=128)`: a config without it converts
        // with 128, whatever hidden_size / num_attention_heads is.
        required: &["head_dim"],
    },
];

/// `architectures[0]`, which the converter picks its model class by.
fn hf_architecture(config: &Config) -> Option<&str> {
    match config.get("architectures") {
        Some(Value::Array(a)) => a.first().and_then(Value::as_str),
        _ => None,
    }
}

/// The row `config.json` names, if any.
pub(crate) fn named_row(config: &Config) -> Option<&'static HfArch> {
    let hf = hf_architecture(config)?;
    ARCHS.iter().find(|a| a.hf == hf)
}

pub(crate) fn resolve(config: &Config, dir: &Path) -> Result<&'static HfArch, HfError> {
    let hf = hf_architecture(config).ok_or_else(|| HfError::Missing {
        file: CONFIG,
        key: "architectures".into(),
        why: "the converter picks its model class from architectures[0]",
    })?;
    let arch = named_row(config).ok_or_else(|| {
        let known: Vec<&str> = ARCHS.iter().map(|a| a.hf).collect();
        HfError::Unsupported(format!(
            "architecture '{hf}' is not one this reader converts yet (it converts {}); \
             convert it with llama.cpp's convert_hf_to_gguf.py and load the GGUF",
            known.join(", ")
        ))
    })?;
    refuse_unread_config(config)?;
    if let Some(key) = arch.required.iter().find(|k| !config.has(k)) {
        return Err(HfError::Missing {
            file: CONFIG,
            key: (*key).into(),
            why: "the converter would fill it with a transformers default this reader does \
                  not reproduce",
        });
    }
    if arch.gguf == "qwen3" {
        refuse_qwen3_reranker(config, dir)?;
    }
    // `Qwen2Model.set_gguf_parameters` sets a pooling type from a
    // sentence-transformers `modules.json`: an embedding model, whose
    // GGUF carries keys this reader does not write.
    if dir.join("modules.json").is_file() {
        return Err(HfError::Unsupported(
            "modules.json is present, so the converter would write a pooling type for an \
             embedding model; embedding checkpoints are not read from a directory yet"
                .into(),
        ));
    }
    Ok(arch)
}

/// Keys `TextModel.set_gguf_parameters` (or `prepare_tensors`) turns
/// into metadata or a different tensor layout that this reader does
/// not reproduce. Present and not null means refused: ignoring one
/// would load a different model than the converter's GGUF describes.
const UNREAD: &[(&str, &str)] = &[
    (
        "quantization_config",
        "a quantized checkpoint (FP8, GPTQ, AWQ: #539)",
    ),
    ("num_local_experts", "a mixture-of-experts expert count"),
    ("num_experts", "a mixture-of-experts expert count"),
    ("n_routed_experts", "a mixture-of-experts expert count"),
    ("num_experts_per_tok", "a mixture-of-experts expert count"),
    ("num_experts_per_token", "a mixture-of-experts expert count"),
    ("top_k_experts", "a mixture-of-experts expert count"),
    ("n_group", "expert groups"),
    ("topk_group", "expert groups"),
    ("no_rope_layers", "a per-layer RoPE pattern"),
    ("layer_norm_eps", "a LayerNorm epsilon"),
    ("layer_norm_epsilon", "a LayerNorm epsilon"),
    ("norm_epsilon", "a LayerNorm epsilon"),
    ("local_rope_theta", "a sliding-window RoPE base"),
    ("rope_local_theta", "a sliding-window RoPE base"),
    ("rope_theta_local", "a sliding-window RoPE base"),
    ("swa_rope_theta", "a sliding-window RoPE base"),
    ("rope_local_base_freq", "a sliding-window RoPE base"),
];

fn refuse_unread_config(config: &Config) -> Result<(), HfError> {
    for (key, what) in UNREAD {
        if config.has(key) {
            return Err(HfError::Unsupported(format!(
                "{CONFIG} sets '{key}', {what}, which this reader does not convert"
            )));
        }
    }
    if config.get("is_causal") == Some(&Value::Bool(false))
        || config.get("use_bidirectional_attention") == Some(&Value::Bool(true))
    {
        return Err(HfError::Unsupported(format!(
            "{CONFIG} declares non-causal attention, which this reader does not convert"
        )));
    }
    Ok(())
}

/// `Qwen3Model._is_qwen3_reranker`: the converter turns a reranker's
/// head into a two-row classifier and writes a rank pooling type. Not
/// reproduced here, so refused on the same evidence the converter uses.
fn refuse_qwen3_reranker(config: &Config, dir: &Path) -> Result<(), HfError> {
    let readme = std::fs::read_to_string(dir.join("README.md"))
        .unwrap_or_default()
        .to_lowercase();
    let mut hints: Vec<String> = Vec::new();
    if let Some(n) = dir.file_name() {
        hints.push(n.to_string_lossy().to_lowercase());
    }
    for key in ["_name_or_path", "model_type"] {
        if let Some(s) = config.get(key).and_then(Value::as_str) {
            hints.push(s.to_lowercase());
        }
    }
    // The converter also checks architectures[0] for
    // "SequenceClassification"; only `Qwen3ForCausalLM` reaches here.
    let reranker = readme.contains("# qwen3-reranker")
        || readme.contains("# qwen3-vl-reranker")
        || hints
            .iter()
            .any(|h| h.contains("qwen3-reranker") || h.contains("qwen3-vl-reranker"));
    if reranker {
        return Err(HfError::Unsupported(
            "this is a Qwen3 reranker, whose converted GGUF carries a classifier head and \
             a rank pooling type this reader does not write"
                .into(),
        ));
    }
    Ok(())
}

/// The keys `TextModel.set_gguf_parameters` writes, for the rows in
/// [`ARCHS`]. Each `find` list is the converter's, in its order, and a
/// key the converter treats as optional is required here when leaving
/// it out would make the converter fall back to a `transformers`
/// default this reader does not reproduce.
pub(crate) fn write_hparams(
    arch: &HfArch,
    config: &Config,
    meta: &mut HashMap<String, GgufValue>,
) -> Result<(), HfError> {
    let a = arch.gguf;
    let mut u32_key = |suffix: &str, v: u32| {
        meta.insert(format!("{a}.{suffix}"), GgufValue::U32(v));
    };
    u32_key(
        "block_count",
        config.find_u32(
            &["n_layers", "num_hidden_layers", "n_layer", "num_layers"],
            "the layer count",
        )?,
    );
    u32_key(
        "context_length",
        config.find_u32(
            &[
                "max_position_embeddings",
                "n_ctx",
                "n_positions",
                "max_length",
                "max_sequence_length",
                "model_max_length",
            ],
            "the training context length",
        )?,
    );
    u32_key(
        "embedding_length",
        config.find_u32(&["hidden_size", "n_embd", "dim"], "the embedding width")?,
    );
    u32_key(
        "feed_forward_length",
        config.find_u32(
            &[
                "prefix_dense_intermediate_size",
                "dense_intermediate_size",
                "intermediate_size",
                "n_inner",
                "hidden_dim",
            ],
            "the feed-forward width",
        )?,
    );
    u32_key(
        "attention.head_count",
        config.find_u32(
            &["num_attention_heads", "n_head", "n_heads"],
            "the attention head count",
        )?,
    );
    u32_key(
        "attention.head_count_kv",
        config.find_u32(
            &["num_key_value_heads", "n_kv_heads"],
            "the key/value head count",
        )?,
    );
    if let Some(v) = config.get("head_dim") {
        let d = as_u32("head_dim", v)?;
        u32_key("attention.key_length", d);
        u32_key("attention.value_length", d);
    }

    let rope_theta = rope_theta(config)?;
    meta.insert(format!("{a}.rope.freq_base"), GgufValue::F32(rope_theta));
    let eps = config.find_f32(&["rms_norm_eps", "norm_eps"], "the RMSNorm epsilon")?;
    meta.insert(
        format!("{a}.attention.layer_norm_rms_epsilon"),
        GgufValue::F32(eps),
    );
    Ok(())
}

/// The converter's `rope_parameters` (`rope_parameters`, else
/// `rope_scaling`, with `rope_theta` mirrored in). Only plain RoPE is
/// read: any scaling type, a per-attention-type split or M-RoPE
/// sections are written by the converter as keys this reader does not
/// produce, so they are refused by name.
fn rope_theta(config: &Config) -> Result<f32, HfError> {
    let params = config
        .get("rope_parameters")
        .or_else(|| config.get("rope_scaling"));
    let params = match params {
        None => None,
        Some(Value::Object(m)) => Some(m),
        Some(other) => {
            return Err(HfError::Invalid {
                file: CONFIG,
                key: "rope_parameters".into(),
                value: kind(other).into(),
                why: "RoPE parameters are a JSON object",
            })
        }
    };
    if let Some(m) = params {
        for key in ["full_attention", "sliding_attention", "mrope_section"] {
            if m.contains_key(key) {
                return Err(HfError::Unsupported(format!(
                    "{CONFIG} RoPE parameters carry '{key}', which this reader does not convert"
                )));
            }
        }
        let ty = m
            .get("rope_type")
            .or_else(|| m.get("type"))
            .filter(|v| !v.is_null());
        if let Some(ty) = ty {
            if ty.as_str() != Some("default") {
                return Err(HfError::Unsupported(format!(
                    "{CONFIG} sets RoPE scaling type {ty}, which this reader does not convert \
                     yet (only plain RoPE)"
                )));
            }
        }
        if let Some(theta) = m.get("rope_theta").filter(|v| !v.is_null()) {
            return as_f32(CONFIG, "rope_parameters.rope_theta", theta);
        }
    }
    config.find_f32(
        &[
            "global_rope_theta",
            "rope_global_theta",
            "rope_theta_global",
            "rope_theta",
            "rotary_emb_base",
        ],
        "the RoPE base frequency",
    )
}

/// The converter's `TensorNameMap` for the decoder-only names these
/// rows use: a Hugging Face module path to a GGUF tensor base, with
/// `{bid}` the block index. One table for every row, because the
/// converter's map is one table for every architecture; which bases a
/// row admits is [`HfArch::tensors`].
const NAME_MAP: &[(&str, &str)] = &[
    ("model.embed_tokens", "token_embd"),
    ("model.norm", "output_norm"),
    ("lm_head", "output"),
    ("model.layers.{bid}.input_layernorm", "attn_norm"),
    ("model.layers.{bid}.self_attn.q_proj", "attn_q"),
    ("model.layers.{bid}.self_attn.k_proj", "attn_k"),
    ("model.layers.{bid}.self_attn.v_proj", "attn_v"),
    ("model.layers.{bid}.self_attn.o_proj", "attn_output"),
    ("model.layers.{bid}.self_attn.q_norm", "attn_q_norm"),
    ("model.layers.{bid}.self_attn.k_norm", "attn_k_norm"),
    ("model.layers.{bid}.post_attention_layernorm", "ffn_norm"),
    ("model.layers.{bid}.mlp.gate_proj", "ffn_gate"),
    ("model.layers.{bid}.mlp.up_proj", "ffn_up"),
    ("model.layers.{bid}.mlp.down_proj", "ffn_down"),
];

/// Names the converter's `prepare_tensors` drops before mapping.
pub(crate) fn is_skipped(name: &str) -> bool {
    name.ends_with(".attention.masked_bias")
        || name.ends_with(".attention.bias")
        || name.ends_with(".rotary_emb.inv_freq")
}

/// `name` as the GGUF tensor the converter writes, or `None` when the
/// converter could not map it either (it raises "Can not map tensor").
/// A block index at or past `n_layer` does not map: the converter's map
/// is built for exactly `block_count` blocks.
pub(crate) fn map_tensor(arch: &HfArch, name: &str, n_layer: u32) -> Option<String> {
    let (stem, suffix) = name
        .strip_suffix(".weight")
        .map(|s| (s, "weight"))
        .or_else(|| name.strip_suffix(".bias").map(|s| (s, "bias")))?;
    for (pattern, base) in NAME_MAP {
        if !arch.tensors.contains(base) {
            continue;
        }
        let gguf = match pattern.split_once("{bid}") {
            None if *pattern == stem => base.to_string(),
            None => continue,
            Some((pre, post)) => {
                let Some(digits) = stem
                    .strip_prefix(pre)
                    .and_then(|rest| rest.strip_suffix(post))
                else {
                    continue;
                };
                // The converter's map holds `str(bid)` for each block,
                // so only a canonical decimal (no sign, no leading
                // zero) can match.
                let canonical = !digits.is_empty()
                    && digits.bytes().all(|b| b.is_ascii_digit())
                    && (digits == "0" || !digits.starts_with('0'));
                let bid: u32 = digits.parse().ok().filter(|_| canonical)?;
                if bid >= n_layer {
                    return None;
                }
                format!("blk.{bid}.{base}")
            }
        };
        return Some(format!("{gguf}.{suffix}"));
    }
    None
}
