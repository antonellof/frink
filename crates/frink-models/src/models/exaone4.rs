//! `exaone4` (EXAONE-4.0): `src/models/exaone4.cpp` at the pinned commit.
//!
//! - **Post-norm only**, the same topology as `olmo2`
//!   ([`NormSites::POST_NORM_ONLY`]).
//! - **SWA from the file.** Since llama.cpp `752103e9` (`:4-18`) the
//!   window is `attention.sliding_window`, OPTIONAL: a positive value
//!   loads the pattern (period 4 by default), and when any layer then
//!   slides the type is STANDARD, the sliding layers' RoPE base AND
//!   scale are seeded from the model's. `:16` then reads
//!   `rope.freq_base_swa`, but `get_rope_params` (`:79-87`) gives every
//!   layer the model's base and scale, so that key is dead. Without a
//!   window no layer slides. The old
//!   gate on `n_layer() == 64`, which seeded 4096 on the 32B trunk and
//!   dropped the window on any other (#440, #441), is gone, so the
//!   window is [`SwaWindowOverride::Honour`]ed like every unlisted
//!   graph's.
//! - **RoPE on the sliding layers only** (`rope_pattern = is_swa_impl`,
//!   `:11`), so with a window the full-attention layers rotate nothing
//!   and without one everything rotates ([`rope_layers`]). A positive
//!   window whose pattern leaves no layer sliding takes upstream's
//!   NONE branch, where every layer rotates; frink's rule keys on the
//!   window, so [`load_checks`] refuses that file by name.
//! - **NextN blocks** are tensors of the trailing `nextn` layers,
//!   created with `TENSOR_SKIP` and subtracted from the layer count.
//!
//! Evidence: `tests/post_norm_only_graphs.rs` (1.2B shape) and
//! `tests/no_rope_layer_graphs.rs` (the 64-layer shape), against
//! libllama.
//!
//! # Evidence notes: `exaone4`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `exaone4` (exaone4.cpp:60-67,118,152-169): the same graph with
//! PER-HEAD QK-norm instead: the norms are sized `{n_embd_head_k}`
//! and applied to what `build_qkv` already reshaped. NOT the audited
//! `exaone` row, which is EXAONE 3.x and a plain pre-norm llama.

use super::facts::{ArchFacts, HparamRules, ScalingFacts, SwaFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::capability::SwaPattern;
#[cfg(doc)]
use crate::capability::SwaWindowOverride;
use crate::norm_sites::NormSites;
use crate::rope_layers::RopeLayers;
use frink_gguf::{GgufValue, TensorSource};

/// `exaone4.cpp:4-18` at `752103e9`: the window is the file's, and
/// with one only the sliding layers rotate (`:11`).
pub fn rope_layers(_arch: &str, _n_layers: usize, has_window: bool, _dense: usize) -> RopeLayers {
    crate::rope_layers::sliding_layers_rotate(has_window)
}

/// A positive window whose pattern leaves every layer dense: upstream
/// takes the `is_swa_any()` false branch (`exaone4.cpp:9,18`), type
/// NONE, and ropes every layer; [`rope_layers`] would rope none.
/// Either spelling of the pattern can say so: a bool array with no
/// `true`, or a scalar period of 1 (`set_swa_pattern`,
/// `llama-hparams.cpp:15`, `il % 1 < 0` never holds).
pub fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let window = file.metadata_u64(&format!("{arch}.attention.sliding_window"))?;
    if window == 0 {
        return None;
    }
    let key = format!("{arch}.attention.sliding_window_pattern");
    let none_slides = match file.metadata(&key)? {
        GgufValue::Array(items) => !items
            .iter()
            .take(n_layers)
            .any(|v| matches!(v, GgufValue::Bool(true))),
        _ => file.metadata_u64(&key) == Some(1),
    };
    none_slides.then(|| {
        format!(
            "`{key}` leaves no layer sliding under a window of {window}: llama.cpp then \
             attends densely and ropes EVERY layer (exaone4.cpp:9,18), a branch frink's \
             sliding-layers-only RoPE rule does not take"
        )
    })
}

pub const FACTS: ArchFacts = ArchFacts {
    swa: SwaFacts {
        pattern_key_read: crate::swa_layers::PatternKeyRead::ArrayThenScalar,
        default_layout: Some(SwaPattern {
            period: 4,
            dense_first: false,
        }),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        // `:16` reads `rope.freq_base_swa`, but `get_rope_params`
        // (`:79-87`) hands every layer the model's base and scale, so
        // the key is dead, as `flint`'s is.
        rope_base_key_unread: Some("exaone4.cpp:79-87"),
        ..ArchFacts::DEFAULT.swa
    },
    topology: TopologyFacts {
        reads_nextn: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        norm_sites: NormSites::POST_NORM_ONLY,
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        rope_layers,
        load_checks,
        ..HparamRules::LEGACY
    },
    scaling: ScalingFacts {
        rope_factors: crate::rope_factors::RopeFactors::Applied(
            crate::rope_factors::FactorTensors::Freqs,
            "exaone4.cpp:52,117,128,131",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["exaone4"],
    source: "src/models/exaone4.cpp",
    profile: ArchProfile::gqa_neox("exaone4"),
    facts: FACTS,
    evidence: Some(
        "tests/post_norm_only_graphs.rs and tests/no_rope_layer_graphs.rs: the 1.2B and the \
         64-layer shapes against libllama's logits, the latter also without its window key \
         (every layer dense and rotated) and with an MTP block appended",
    ),
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    fn file(window: Option<u32>, pattern: Option<GgufValue>) -> StubSource {
        let mut f = StubSource::with_tensors(&[]);
        if let Some(w) = window {
            f = f.with_key("exaone4.attention.sliding_window", GgufValue::U32(w));
        }
        if let Some(p) = pattern {
            f = f.with_key("exaone4.attention.sliding_window_pattern", p);
        }
        f
    }

    /// A positive window under which no layer slides is the one file
    /// where `exaone4.cpp:9,18` ropes every layer while frink's rule,
    /// keyed on the window, would rope none: refused, by both of the
    /// pattern's spellings. Every other combination loads.
    #[test]
    fn a_window_with_no_sliding_layer_is_refused_and_nothing_else_is() {
        let dense = GgufValue::Array(vec![GgufValue::Bool(false); 4]);
        let mixed = GgufValue::Array([true, true, true, false].map(GgufValue::Bool).to_vec());
        for (f, why) in [
            (file(Some(3), Some(dense.clone())), "an all-dense array"),
            (file(Some(3), Some(GgufValue::U32(1))), "period 1"),
        ] {
            let err = load_checks(&f, "exaone4", 4).expect(why);
            assert!(err.contains("exaone4.cpp:9,18"), "{why}: {err}");
        }
        for (f, why) in [
            (file(None, None), "no window"),
            (file(Some(0), Some(dense.clone())), "a zero window"),
            (file(Some(3), None), "the default period"),
            (file(Some(3), Some(mixed)), "a mixed array"),
            (file(Some(3), Some(GgufValue::U32(4))), "period 4"),
            (
                file(Some(3), Some(GgufValue::U32(0))),
                "period 0, every layer slides",
            ),
        ] {
            assert_eq!(load_checks(&f, "exaone4", 4), None, "{why}");
        }
    }
}
