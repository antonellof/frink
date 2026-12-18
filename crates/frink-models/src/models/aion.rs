//! `aion`: `src/models/aion.cpp` at the pinned commit (`752103e9`).
//!
//! `llama_model_aion : llama_model_qwen3` (`models.h:627-631`): Qwen3's
//! tensors and graph, with a per-layer sliding window. What it adds:
//!
//! - **The window and the pattern, both REQUIRED.** `:5` reads
//!   `attention.sliding_window` with no default; `:7-11` read the
//!   length of `attention.sliding_window_pattern` with `get_arr_n` and
//!   throw unless it has one flag per layer (`n_layer_all`) and the
//!   window is positive and fits an `int32`; `:12` reads the flags into
//!   `is_swa_impl`. `:13` sets STANDARD SWA when any layer slides, and
//!   `qwen3.cpp`'s `build_backbone` then builds the `iswa` input
//!   (`:81-83`).
//! - **The sliding layers' RoPE base, REQUIRED** (`:15`), and their
//!   scale left at `llama_hparams`' 1.
//! - **The sliding layers rotate unscaled** (`get_rope_params`,
//!   `:20-31`): `ext_factor = 0`, `attn_factor = 1`, `beta = 0`, the
//!   original context the trained one. The full layers take the
//!   model's YaRN. frink carries one RoPE scaling for the whole model,
//!   so a file declaring a scaling is refused
//!   ([`SwaFacts::layers_unscaled_rope`]); without one both branches
//!   are the same plain RoPE at their own bases.
//! - **`RSTRIP` on its chat markers**: `llama-vocab.cpp:3562-3567` drops
//!   the whitespace after ten specials when `general.architecture` is
//!   `aion` (`crate::tokenizer::special`).
//!
//! Every layer rotates (`qwen3.cpp:104,109`), NEOX (`llama-model.cpp`'s
//! `llama_model_rope_type`), per-head QK RMS norm, `output.weight`
//! optional with the embedding as fallback, all as `qwen3`.
//!
//! Evidence: `tests/aion_graphs.rs`, against libllama.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{ArchFacts, HparamRules, SwaFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind, QkNormStyle};
use crate::swa_layers::PatternKeyRead;

/// `aion.cpp:7-11`'s throw, beyond the REQUIRED window (`:5`, which
/// [`SwaFacts::window_required`] states): the pattern must be an array
/// with one flag per layer, and the window must fit an `int32`.
fn load_checks(file: &dyn TensorSource, arch: &str, _n_layers: usize) -> Option<String> {
    let key = format!("{arch}.attention.sliding_window_pattern");
    let n_layer_all = file.metadata_u64(&format!("{arch}.block_count"))?;
    let throw = "aion.cpp:7-11 throws (\"Aion requires a positive sliding window and one \
                 attention flag per layer\")";
    match file.metadata(&key) {
        Some(GgufValue::Array(flags)) if flags.len() as u64 == n_layer_all => {}
        Some(GgufValue::Array(flags)) => {
            return Some(format!(
                "`{key}` has {} entries for {n_layer_all} layers: {throw}",
                flags.len()
            ))
        }
        Some(_) => {
            return Some(format!(
                "`{key}` is not an array, which `get_arr_n` requires (aion.cpp:8)"
            ))
        }
        None => return Some(format!("`{key}` is absent: aion.cpp:8 reads it REQUIRED")),
    }
    let window = file.metadata_u64(&format!("{arch}.attention.sliding_window"))?;
    (window > i32::MAX as u64).then(|| format!("a sliding window of {window}: {throw}"))
}

pub const FACTS: ArchFacts = ArchFacts {
    swa: SwaFacts {
        window_required: Some("aion.cpp:5"),
        rope_base_required: Some("aion.cpp:15"),
        layers_unscaled_rope: Some("aion.cpp:20-31"),
        pattern_key_read: PatternKeyRead::PerLayerBool,
        ..ArchFacts::DEFAULT.swa
    },
    rules: HparamRules {
        load_checks,
        required_keys: &[("attention.layer_norm_rms_epsilon", "aion.cpp:4")],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["aion"],
    source: "src/models/aion.cpp",
    profile: ArchProfile::gqa_neox("aion")
        .with_family(DecoderFamily::Qwen3Family)
        .with_memory(MemoryKind::KvIswa)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some(
        "tests/aion_graphs.rs: a fixture with sliding and full layers at their own RoPE bases \
         against libllama's logits and a 32-step greedy decode",
    ),
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    fn file(pattern: Option<GgufValue>, window: u32) -> StubSource {
        let mut f = StubSource::with_tensors(&[])
            .with_key("aion.block_count", GgufValue::U32(3))
            .with_key("aion.attention.sliding_window", GgufValue::U32(window));
        if let Some(p) = pattern {
            f = f.with_key("aion.attention.sliding_window_pattern", p);
        }
        f
    }

    fn flags(n: usize) -> GgufValue {
        GgufValue::Array((0..n).map(|i| GgufValue::Bool(i % 2 == 0)).collect())
    }

    /// Each half of `aion.cpp:7-11`'s condition refuses on its own, and
    /// a file meeting all of it loads.
    #[test]
    fn the_pattern_must_be_one_flag_per_layer_and_the_window_an_int32() {
        assert_eq!(load_checks(&file(Some(flags(3)), 4), "aion", 3), None);
        for (f, want) in [
            (file(Some(flags(2)), 4), "2 entries for 3 layers"),
            (file(Some(flags(4)), 4), "4 entries for 3 layers"),
            (file(Some(GgufValue::U32(2)), 4), "not an array"),
            (file(None, 4), "is absent"),
            (file(Some(flags(3)), u32::MAX), "a sliding window of"),
        ] {
            let got = load_checks(&f, "aion", 3);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "{got:?} should name {want:?}"
            );
        }
    }
}
