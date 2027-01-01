//! The declaration readers and the refusal for engines that build no
//! RoPE scaling (#712).

use frink_gguf::GgufValue as V;

use super::*;
use crate::loader::LoadError;
use crate::test_source::StubSource;

fn file(keys: &[(&str, V)]) -> StubSource {
    keys.iter()
        .fold(StubSource::with_tensors(&[]), |f, (k, v)| {
            f.with_key(k, v.clone())
        })
}

/// An absent `rope.scaling.type` is `"linear"` and the legacy
/// `rope.scale_linear` key is the factor when `rope.scaling.factor` is
/// absent (`llama-model.cpp:1714-1715,1728-1733`). frink read neither,
/// so such a file rotated at unscaled positions.
///
/// Sabotage to confirm: make `scaling_type` return `""` when the key is
/// absent and the first assertion fails.
#[test]
fn linear_scaling_is_the_default_type_and_reads_the_legacy_key() {
    let f = file(&[("llama.rope.scaling.factor", V::F32(4.0))]);
    assert_eq!(
        linear_scaling_from_gguf(&f, "llama", &RopeOverrides::NONE),
        Ok(Some(4.0))
    );
    let f = file(&[("llama.rope.scale_linear", V::F32(2.0))]);
    assert_eq!(
        linear_scaling_from_gguf(&f, "llama", &RopeOverrides::NONE),
        Ok(Some(2.0))
    );
    // `rope.scaling.factor` wins, and 0 means undeclared.
    let f = file(&[
        ("llama.rope.scaling.factor", V::F32(0.0)),
        ("llama.rope.scale_linear", V::F32(2.0)),
    ]);
    assert_eq!(
        linear_scaling_from_gguf(&f, "llama", &RopeOverrides::NONE),
        Ok(None)
    );
    let f = file(&[
        ("llama.rope.scaling.type", V::String("yarn".into())),
        ("llama.rope.scaling.factor", V::F32(4.0)),
    ]);
    assert_eq!(
        linear_scaling_from_gguf(&f, "llama", &RopeOverrides::NONE),
        Ok(None)
    );
}

/// A linear factor below 1 compresses positions in llama.cpp; frink
/// treated it as no scaling. It is refused now, as is a non-finite one.
#[test]
fn a_compressing_or_non_finite_linear_factor_is_refused() {
    for v in [0.5, -2.0, f32::INFINITY] {
        let f = file(&[("llama.rope.scaling.factor", V::F32(v))]);
        let why = linear_scaling_from_gguf(&f, "llama", &RopeOverrides::NONE).expect_err("refused");
        assert!(why.contains("rope.scaling.factor"), "{v}: {why}");
    }
    let f = file(&[("llama.rope.scaling.factor", V::F32(1.0))]);
    assert_eq!(
        linear_scaling_from_gguf(&f, "llama", &RopeOverrides::NONE),
        Ok(None)
    );
}

/// What an engine with no RoPE scaling must refuse: a factor that
/// rescales the rotation, or a magnitude other than 1. What moves
/// nothing at factor 1 loads.
///
/// Sabotage to confirm: return `None` from `unscaled_engine_refusal`
/// unconditionally and the refused arms fail.
#[test]
fn an_unscaled_engine_refuses_only_what_moves_the_rotation() {
    let refused = |keys: &[(&str, V)]| unscaled_engine_refusal(&file(keys), "gemma4", "E");
    let yarn = ("gemma4.rope.scaling.type", V::String("yarn".into()));
    for keys in [
        vec![("gemma4.rope.scaling.factor", V::F32(8.0))],
        vec![yarn.clone(), ("gemma4.rope.scaling.factor", V::F32(8.0))],
        vec![("gemma4.rope.scale_linear", V::F32(2.0))],
        vec![("gemma4.rope.scaling.attn_factor", V::F32(0.8))],
        // ext_factor 0 under a non-YaRN type: the key is the magnitude.
        vec![("gemma4.rope.scaling.yarn_attn_factor", V::F32(0.7))],
        vec![("gemma4.rope.scaling.yarn_ext_factor", V::F32(f32::NAN))],
    ] {
        let why = refused(&keys).unwrap_or_else(|| panic!("{keys:?} loads"));
        assert!(
            why.contains("gemma4.rope.scaling") || why.contains("E"),
            "{why}"
        );
    }
    for keys in [
        vec![],
        vec![("gemma4.rope.scaling.factor", V::F32(1.0))],
        // `none` forces freq_scale = 1 (llama-context.cpp:259-265).
        vec![
            ("gemma4.rope.scaling.type", V::String("none".into())),
            ("gemma4.rope.scaling.factor", V::F32(8.0)),
        ],
        // ext_factor 1 under YaRN: the yarn_attn_factor key is dead,
        // and at factor 1 the term is 1.
        vec![
            yarn.clone(),
            ("gemma4.rope.scaling.yarn_attn_factor", V::F32(0.7)),
        ],
        vec![
            yarn.clone(),
            ("gemma4.rope.scaling.original_context_length", V::U32(8192)),
            ("gemma4.rope.scaling.yarn_beta_fast", V::F32(4.0)),
        ],
    ] {
        assert_eq!(refused(&keys), None, "{keys:?}");
    }
}

/// The Gemma-4 engine asks: a YaRN declaration on a `gemma4` file is
/// refused by name before anything else is read from it.
///
/// Sabotage to confirm: delete the call in `read_gemma4_hparams` and
/// the file is refused for its missing tensors instead.
#[test]
fn the_gemma4_engine_refuses_a_scaling_declaration_by_name() {
    let f = file(&[
        ("general.architecture", V::String("gemma4".into())),
        ("gemma4.block_count", V::U32(2)),
        ("gemma4.embedding_length", V::U32(16)),
        ("gemma4.feed_forward_length", V::U32(32)),
        ("gemma4.attention.head_count", V::U32(2)),
        ("gemma4.attention.key_length", V::U32(8)),
        ("gemma4.attention.layer_norm_rms_epsilon", V::F32(1e-6)),
        ("gemma4.attention.sliding_window", V::U32(4)),
        (
            "gemma4.attention.sliding_window_pattern",
            V::Array(vec![V::Bool(true), V::Bool(false)]),
        ),
        ("gemma4.rope.scaling.type", V::String("yarn".into())),
        ("gemma4.rope.scaling.factor", V::F32(8.0)),
    ]);
    match crate::gemma4_gguf_loader::read_gemma4_hparams(&f) {
        Err(LoadError::UnsupportedFeature(arch, why)) => {
            assert_eq!(arch, "gemma4");
            assert!(why.contains("Gemma-4 engine"), "{why}");
            assert!(why.contains("factor 8"), "{why}");
        }
        other => panic!("expected a refusal by name, got {other:?}"),
    }
}
