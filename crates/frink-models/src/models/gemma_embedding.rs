//! `gemma-embedding` (EmbeddingGemma): `src/models/gemma-embedding.cpp` at
//! the pinned commit.
//!
//! [`super::gemma3`]'s hyper-parameters, tensors and layers as an embedding
//! model. Its graph differs in four places:
//!
//! - **No head and no cache**: the answer is `t_embd`, the stream after
//!   `output_norm` (`:174-177`), pooled as `pooling_type` says.
//! - **The mask** (`:4-7`): every token sees every other, and on a sliding
//!   layer those within half the window on either side
//!   ([`RowAttention::Symmetric`]). `attention.causal` is overwritten. The
//!   window is required, where Gemma 3 may have none.
//! - **Two dense layers after the pooling**, `dense_2` then `dense_3`,
//!   without bias or activation (`llama-graph.cpp:4917-4944`), in a file
//!   converted with `--sentence-transformers-dense-modules` (`:13-20`).
//! - **No 27B**: the query scale is `1 / sqrt(head width)` at any depth
//!   (`:26`).
//!
//! The file is read under `gemma3` ([`renamed`]).
//!
//! Evidence: `tests/gemma_embedding_graphs.rs` against libllama's vectors,
//! and `tests/gemma_embedding_metal.rs`.

use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::{GgufValue, ShardedGguf};

use crate::decoder::RowAttention;
use crate::decoder_encoder::{renamed, DecoderEncoder};
use crate::gemma4_gguf_loader::fits;
use crate::loader::{load_weight_matrix, LoadError};
use crate::required_tensors::{layer, missing_required, Required};
use crate::ModelConfig;

/// `general.architecture`.
pub const ARCH: &str = "gemma-embedding";

/// Read upstream (`:10-11`) and not optional there.
const REQUIRED_KEYS: [&str; 2] = [
    "attention.sliding_window",
    "attention.layer_norm_rms_epsilon",
];

/// Created with flag 0 (`:56-65`), where the generic loader treats each as
/// optional.
const REQUIRED: &[Required] = &[
    layer("post_attention_norm.weight", "gemma-embedding.cpp:56"),
    layer("attn_k_norm.weight", "gemma-embedding.cpp:57"),
    layer("attn_q_norm.weight", "gemma-embedding.cpp:58"),
    layer("post_ffw_norm.weight", "gemma-embedding.cpp:64"),
];

fn refused(why: impl Into<String>) -> LoadError {
    LoadError::UnsupportedFeature(ARCH.into(), why.into())
}

/// `gemma3`'s file: its mask is this graph's own, and a window of 0, which
/// Gemma 3 reads as none, is one of 1 here, both leaving a row itself.
fn as_gemma3(file: &ShardedGguf) -> Result<ShardedGguf, LoadError> {
    renamed(file, ARCH, "gemma3", |suffix, value| match suffix {
        "attention.causal" => None,
        "attention.sliding_window" if value.as_u64() == Some(0) => Some(GgufValue::U32(1)),
        _ => Some(value.clone()),
    })
}

/// `dense_2` and `dense_3`, those the file has, as `:45-46` shape them.
fn load_dense(file: &ShardedGguf, n_embd: usize) -> Result<Vec<WeightMatrix>, LoadError> {
    let size = |key: &str| file.metadata_u64(&format!("{ARCH}.{key}")).unwrap_or(0) as usize;
    for key in ["dense_2_feat_in", "dense_3_feat_out"] {
        if ![0, n_embd].contains(&size(key)) {
            return Err(refused(format!(
                "{key} is {}, and gemma-embedding.cpp:19-20 want the model's width {n_embd}",
                size(key)
            )));
        }
    }
    let mut dense = Vec::new();
    let mut width = n_embd;
    for (name, rows, cols) in [
        ("dense_2.weight", size("dense_2_feat_out"), n_embd),
        ("dense_3.weight", n_embd, size("dense_3_feat_in")),
    ] {
        if file.find_tensor(name).is_none() {
            continue;
        }
        let m = load_weight_matrix(file, name)?;
        fits(ARCH, name, &m, rows, cols)?;
        if cols != width {
            return Err(refused(format!(
                "{name} reads {cols} values and is given {width}"
            )));
        }
        width = rows;
        dense.push(m);
    }
    if width != n_embd {
        return Err(refused(format!(
            "its dense layers end {width} wide, and llama.cpp reads {n_embd} values of the answer"
        )));
    }
    Ok(dense)
}

/// Gemma 3's hyper-parameters without its 27B's query scale, which that
/// graph picks by a depth of 62 and this one never does.
fn config_of(gemma3: &ShardedGguf) -> Result<ModelConfig, LoadError> {
    let mut config = ModelConfig::from_gguf(gemma3)?;
    config.attention_scale = None;
    Ok(config)
}

pub(crate) fn load(file: &ShardedGguf) -> Result<DecoderEncoder, LoadError> {
    let key = |name: &str| format!("{ARCH}.{name}");
    if let Some(name) = REQUIRED_KEYS
        .iter()
        .find(|k| file.metadata(&key(k)).is_none())
    {
        return Err(LoadError::MissingHparam(key(name)));
    }
    let view = as_gemma3(file)?;
    let config = config_of(&view)?;
    if let Some(why) = missing_required(file, ARCH, config.n_layers, REQUIRED) {
        return Err(refused(why));
    }
    let n_embd = config.hidden_dim;
    if let Some(out) = file.metadata_u64(&key("embedding_length_out")) {
        if ![0, n_embd].contains(&(out as usize)) {
            return Err(refused(format!(
                "embedding_length_out is {out}, and its answer is {n_embd} wide"
            )));
        }
    }
    let dense = load_dense(&view, n_embd)?;
    DecoderEncoder::load(file, ARCH, &view, config, RowAttention::Symmetric, dense)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::encoder::TextEncoder;

    /// The dense fixture without the tensor `hidden`, `key` set to `value`.
    fn changed(hidden: &str, key: &str, value: u32) -> ShardedGguf {
        let path = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/gemma_embedding_dense_tiny.gguf"
        );
        let name = |name: &str| {
            let kept = if name == hidden { "" } else { name };
            vec![kept.to_string()]
        };
        let keys = [(format!("{ARCH}.{key}"), GgufValue::U32(value))];
        ShardedGguf::open(path).unwrap().view(name, &keys).unwrap()
    }

    #[test]
    fn a_file_llama_cpp_does_not_load_is_refused_by_name() {
        for (hidden, key, value, why) in [
            ("blk.3.attn_k_norm.weight", "x", 0, "attn_k_norm"),
            ("blk.0.post_ffw_norm.weight", "x", 0, "post_ffw_norm"),
            ("", "dense_2_feat_in", 5, "dense_2_feat_in is 5"),
            ("", "dense_3_feat_out", 5, "dense_3_feat_out is 5"),
            ("", "dense_3_feat_in", 32, "dense_3.weight is 32 by 40"),
            ("", "pooling_type", 4, "RANK"),
        ] {
            let refused = load(&changed(hidden, key, value));
            let refused = refused.err().expect(why).to_string();
            assert!(refused.contains(why), "{refused}");
        }
    }

    #[test]
    fn a_depth_of_62_does_not_change_the_query_scale() {
        let view = as_gemma3(&changed("", "block_count", 62)).unwrap();
        let gemma3 = ModelConfig::from_gguf(&view).unwrap();
        assert!(gemma3.attention_scale.is_some());
        assert!(config_of(&view).unwrap().attention_scale.is_none());
    }

    /// `is_masked_swa` with a window of 0 or 1 leaves a row itself, and with
    /// 2 its two neighbours: never no window at all.
    #[test]
    fn a_window_of_zero_is_a_window() {
        let rows = |window| {
            let file = changed("", "attention.sliding_window", window);
            let tokens = [1, 5, 9, 13, 17, 21];
            load(&file).unwrap().encode_tokens(&tokens).unwrap()
        };
        assert_eq!(rows(0), rows(1));
        assert_ne!(rows(1), rows(2));
        assert_ne!(rows(0), rows(64));
    }
}
