//! `modern-bert`: `src/models/modern-bert.cpp` at the pinned commit.
//!
//! The pre-norm encoder of [`crate::bert_encoder`] with LayerNorms that
//! have no bias ([`BertTopology::PreNormLayerNorm`]), one matrix for Q, K
//! and V, and one for the gate and the hidden values. What is its own:
//!
//! - **Layers with a window** (`:7-14`), when the file has
//!   `attention.sliding_window`: symmetric, half of it to either side, on
//!   the layers `load_swa_pattern(ml, 3, true)` names, which turn by
//!   `rope.freq_base_swa` (10000 without the key). Without a window every
//!   layer sees the whole text and turns by `rope.freq_base`.
//! - **The FFN's activation** (`:18-25`), by `hidden_activation`: the
//!   exact GELU without the key or for a name llama.cpp does not know, and
//!   SiLU for the Granite embedding models.
//! - **The rank head** (`:27-36`) pools the mean and activates with the
//!   exact GELU, unless the file names others ([`crate::rank_head`]).
//!
//! Refused: `decision.block_count`. Those files end in a head of their own
//! that scores each token for three question types (`:229-289`), which is a
//! scorer and neither an embedding nor a rerank.
//!
//! [`BertTopology::PreNormLayerNorm`]: crate::bert_encoder::BertTopology

use frink_gguf::TensorSource;

use crate::bert_encoder::BertFfn;
use crate::loader::LoadError;
use crate::mtp_blocks::TrunkLayers;
use crate::swa_layers::{read_swa_layers, SwaLayers};

/// `general.architecture`.
pub const ARCH: &str = "modern-bert";

/// The layers that see a window, and how.
#[derive(Debug, Clone)]
pub struct SlidingLayers {
    /// `attention.sliding_window`; a token sees half of it to either side.
    pub window: usize,
    pub rope_theta: f32,
    pub layers: SwaLayers,
}

/// The window of a file that has one.
pub(crate) fn read_sliding(
    file: &impl TensorSource,
    n_layer: usize,
) -> Result<Option<SlidingLayers>, LoadError> {
    let key = |suffix: &str| format!("{ARCH}.{suffix}");
    let window = file
        .metadata_u64(&key("attention.sliding_window"))
        .unwrap_or(0) as usize;
    if window == 0 {
        return Ok(None);
    }
    Ok(Some(SlidingLayers {
        window,
        rope_theta: file
            .metadata_f32(&key("rope.freq_base_swa"))
            .unwrap_or(10_000.0),
        layers: read_swa_layers(
            file,
            ARCH,
            &key("attention.sliding_window_pattern"),
            &TrunkLayers::all(n_layer),
            crate::capability::default_swa_layout(ARCH),
        )?,
    }))
}

/// `llm_ffn_op_type_from_string` for a gated FFN
/// (`llama-model.cpp:1332-1365`), over a gate that is in `ffn_up`.
pub(crate) fn read_ffn(file: &impl TensorSource) -> BertFfn {
    let key = format!("{ARCH}.hidden_activation");
    match file.metadata_str(&key) {
        None | Some("gelu" | "gelu_python") => BertFfn::GegluErfFusedUp,
        Some(
            "gelu_pytorch_tanh" | "gelu_new" | "gelu_fast" | "gelu_accurate" | "gelu_python_tanh"
            | "geglu",
        ) => BertFfn::GegluFusedUp,
        Some("silu" | "swish" | "swiglu") => BertFfn::SwigluFusedUp,
        Some("relu" | "reglu") => BertFfn::RegluFusedUp,
        Some(name) => {
            eprintln!(
                "frink: NOTE {key} is `{name}`, which is not known; using gelu, as llama.cpp"
            );
            BertFfn::GegluErfFusedUp
        }
    }
}

/// Refuses a decision model by name.
pub(crate) fn check(file: &impl TensorSource) -> Result<(), LoadError> {
    let key = format!("{ARCH}.decision.block_count");
    match file.metadata_u64(&key) {
        None | Some(0) => Ok(()),
        Some(n) => Err(LoadError::UnsupportedFeature(
            ARCH.to_string(),
            format!(
                "{key} is {n}: a decision model, whose last blocks score each token for three \
                 question types (modern-bert.cpp:229-289); it is a scorer, not an embedding"
            ),
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;
    use frink_gguf::GgufValue;

    fn with(key: &str, value: GgufValue) -> StubSource {
        StubSource::default().with_key(&format!("{ARCH}.{key}"), value)
    }

    #[test]
    fn a_decision_model_is_refused_by_name() {
        assert!(check(&with("decision.block_count", GgufValue::U32(0))).is_ok());
        let err = check(&with("decision.block_count", GgufValue::U32(3))).unwrap_err();
        assert!(err.to_string().contains("decision model"), "{err}");
    }

    #[test]
    fn the_activation_is_the_files_and_the_exact_gelu_without_one() {
        let named = |s: &str| read_ffn(&with("hidden_activation", GgufValue::String(s.into())));
        assert_eq!(read_ffn(&StubSource::default()), BertFfn::GegluErfFusedUp);
        for (name, ffn) in [
            ("gelu", BertFfn::GegluErfFusedUp),
            ("gelu_new", BertFfn::GegluFusedUp),
            ("silu", BertFfn::SwigluFusedUp),
            ("relu", BertFfn::RegluFusedUp),
            ("mish", BertFfn::GegluErfFusedUp),
        ] {
            assert_eq!(named(name), ffn, "{name}");
        }
    }

    /// Without `rope.freq_base_swa` the window's layers turn by 10000,
    /// whatever the others do (`llama-model.cpp`).
    #[test]
    fn the_window_brings_its_layers_and_their_rotation() {
        assert!(read_sliding(&StubSource::default(), 4).unwrap().is_none());
        let file = with("attention.sliding_window", GgufValue::U32(8))
            .with_key(&format!("{ARCH}.rope.freq_base"), GgufValue::F32(5.0));
        let s = read_sliding(&file, 4).unwrap().unwrap();
        assert_eq!((s.window, s.rope_theta), (8, 10_000.0));
    }
}
