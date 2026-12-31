//! `dots3note` (dots3-note, the text model): `src/models/dots3note.cpp` at
//! the pin (`447c7e64`), on the shared engine of latent attention with an
//! indexer ([`crate::mla_dsa`]).
//!
//! What is its own beside `deepseek32`: two kinds of layer. One reads the
//! history through an indexer; the other reads a sliding window, and has a
//! head count, widths and a rope base of its own (`:28-36,83-92`). In both
//! the rotated part of a key is normed before its rotation (`:352-355`) and
//! each head's answer is multiplied by a sigmoid of the layer's input
//! before `attn_output` (`:403-416`). `exp_probs_b` is required (`:126`),
//! and no YaRN magnitude reaches the scores (`:248`).

use frink_gguf::{ShardedGguf, TensorSource};

use crate::loader::required::req_u64;
use crate::loader::LoadError;
use crate::mla_dsa::engine::{Header, MlaDsaEngine};
use crate::mla_dsa::header::{Family, IndexKind, KeyEps, Layers, Trunk, Turned};
use crate::mla_dsa::load::GateWidth;
use crate::mla_dsa::Pairing;

/// The architecture this file reads.
pub const DOTS3NOTE_ARCH: &str = "dots3note";

pub const DOTS3NOTE: Family = Family {
    arch: DOTS3NOTE_ARCH,
    name: "dots3-note",
    source: "dots3note.cpp",
    index: Some(IndexKind {
        pairs: Pairing::Neox,
        turned: Turned::First,
        eps: KeyEps::Fixed(1e-6),
        hadamard: true,
        optional: false,
    }),
    rotates: true,
    weights_normed: false,
    query_latent: true,
    learned_freqs: false,
    yarn: Err(
        "dots3note.cpp:248 leaves YaRN's magnitude out of the attention's scale, and its \
         converter writes no scaling, so there is no run to hold it to",
    ),
    gating_default: None,
    bias_optional: false,
    shared_optional: false,
};

/// The two kinds of layer (`:28-41`).
fn layers(file: &impl TensorSource, trunk: &Trunk) -> Result<Layers, LoadError> {
    let f = DOTS3NOTE;
    let slides = f.flag_array(file, "attention.sliding_window_pattern", trunk.n_layer)?;
    let own_indexer = f.flag_array(file, "attention.indexer.types", trunk.n_layer)?;
    let of_full = trunk.attn.shape.rope.as_ref();
    let n_rot = of_full.map_or(0, |r| r.n_rot);
    let mut full = trunk.attn.clone();
    full.tail_normed = true;
    full.gate = Some(GateWidth::Head);
    let mut windowed = full.clone();
    windowed.kv_lora = f.count(file, "attention.kv_lora_rank_swa")?;
    windowed.k_head = f.count(file, "attention.key_length_mla_swa")?;
    windowed.v_head = f.count(file, "attention.value_length_mla_swa")?;
    f.check_head("attention.key_length_mla_swa", windowed.k_head, n_rot)?;
    let windowed = f.windowed(file, windowed)?;
    Layers::windowed_or_indexed(f, trunk, [full, windowed], &slides, own_indexer)
}

pub fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    req_u64(file, &DOTS3NOTE.key("leading_dense_block_count"))?;
    DOTS3NOTE.read(file, |trunk| layers(file, trunk))
}

/// Reads a `dots3note` file into its engine.
pub fn load_dots3note_engine(file: &ShardedGguf) -> Result<MlaDsaEngine, LoadError> {
    crate::mla_dsa::engine::load(file, read_hparams(file)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use frink_gguf::GgufValue::{self, Array, Bool, F32, U32};

    fn read(edits: &[(&str, Option<GgufValue>)]) -> Result<Header, LoadError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let file = ShardedGguf::open(format!("{dir}/dots3note_tiny.gguf")).unwrap();
        let edits = edits.iter().map(|(k, v)| (DOTS3NOTE.key(k), v.clone()));
        let edits = edits.collect();
        read_hparams(&Edited { file: &file, edits })
    }

    #[test]
    fn the_two_kinds_of_layer_have_their_own_keys() {
        let h = read(&[]).expect("a converter-written file loads");
        assert_eq!(h.own_indexer, [false, true, false, true]);
        assert!(!h.bias_optional);
        for (il, a) in h.attn.iter().enumerate() {
            let rope = a.shape.rope.as_ref().unwrap();
            let got = (a.shape.n_head, a.kv_lora, a.k_head, a.v_head);
            let (want, window, theta) = match h.own_indexer[il] {
                true => ((4, 12, 16, 8), None, 10_000.0),
                false => ((2, 4, 20, 6), Some(5), 500.0),
            };
            assert_eq!((got, a.shape.window), (want, window), "layer {il}");
            assert_eq!((rope.n_rot, rope.cfg.theta), (8, theta), "layer {il}");
            assert!((a.shape.kq_scale - 1.0 / (want.2 as f32).sqrt()).abs() < 1e-7);
        }
    }

    #[test]
    fn what_dots3note_cpp_requires_is_asked_for_by_name() {
        for name in [
            "leading_dense_block_count",
            "expert_gating_func",
            "attention.head_count",
            "attention.sliding_window",
            "attention.sliding_window_pattern",
            "attention.indexer.types",
            "attention.kv_lora_rank_swa",
            "attention.key_length_mla_swa",
            "attention.value_length_mla_swa",
            "rope.freq_base_swa",
        ] {
            let err = read(&[(name, None)]).expect_err(name).to_string();
            assert!(err.contains(&DOTS3NOTE.key(name)), "{name}: {err}");
        }
    }

    #[test]
    fn a_layer_of_neither_kind_and_widths_that_disagree_are_refused() {
        let refusal = |name, value| read(&[(name, Some(value))]).expect_err(name).to_string();
        let every = |flag| Array(vec![Bool(flag); 4]);
        let err = refusal("attention.indexer.types", every(true));
        assert!(err.contains("layer 0 has a window and an indexer"), "{err}");
        let err = refusal("attention.indexer.types", every(false));
        assert!(err.contains("layer 1 has neither"), "{err}");
        let err = refusal("attention.sliding_window_pattern", U32(2));
        assert!(err.contains("a flag a layer"), "{err}");
        let err = refusal("rope.dimension_count_swa", U32(4));
        assert!(err.contains("rope.dimension_count_swa` = 4"), "{err}");
        let err = refusal("attention.key_length_swa", U32(20));
        assert!(err.contains("attention.key_length_swa` = 20"), "{err}");
        let err = refusal("attention.key_length_mla_swa", U32(8));
        assert!(err.contains("must exceed the rope width"), "{err}");
        let err = read(&[
            ("rope.scaling.type", Some(GgufValue::String("yarn".into()))),
            ("rope.scaling.factor", Some(F32(4.0))),
            ("rope.scaling.original_context_length", Some(U32(128))),
        ]);
        let err = err.expect_err("YaRN").to_string();
        assert!(err.contains("dots3note.cpp:248"), "{err}");
    }
}
