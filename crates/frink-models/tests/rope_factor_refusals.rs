//! A RoPE factor tensor the graph's tensor loader does not create is
//! refused, as libllama refuses it (#669).
//!
//! The graphs that create factor tensors create one kind:
//! `rope_freqs.weight`, or LongRoPE's `rope_factors_long.weight` /
//! `rope_factors_short.weight`, per graph or by `rope.scaling.type`
//! (`frink_models::rope_factors::FactorTensors`). frink read whichever
//! the file carried, so a file with the other kind loaded (and, where
//! `rope_freqs` was the stray, was rotated by it) while libllama failed
//! its tensor count (`done_getting_tensors: wrong number of tensors`,
//! `llama-model-loader.cpp:1406-1408`). One fixture per branch, each a
//! `both-fail` row in `tools/oracle/fixtures.tsv`; libllama's message is
//! measured at the pin on each:
//!
//! | fixture | rule | stray tensor | libllama |
//! |---|---|---|---|
//! | `mistral3_longrope_pair` | by scaling type, key absent (`linear`) | the pair | expected 23, got 21 |
//! | `mistral3_longrope_freqs` | by scaling type, `longrope` | `rope_freqs` | expected 22, got 21 |
//! | `exaone_longrope_pair` | `rope_freqs` only, even under `longrope` | the pair | expected 22, got 20 |
//! | `phimoe_rope_freqs` | the pair only | `rope_freqs` | expected 56, got 55 |
//!
//! The files without the stray tensor (`mistral3_tiny`, `exaone_tiny`,
//! `phimoe_tiny`) are byte-identical otherwise and match libllama in
//! their own graph tests.

mod common;
use common::graph_fixture_path;
use frink_models::config::ModelConfig;
use frink_models::loader::LoadError;

/// `fixture` is refused by `ModelConfig::from_gguf`, naming `stray` and
/// the condition under which the loader creates something else.
fn assert_refused(fixture: &str, stray: &str, condition: &str) {
    let file = frink_gguf::GgufFile::open(graph_fixture_path(fixture)).expect("fixture opens");
    match ModelConfig::from_gguf(&file) {
        Err(LoadError::UnsupportedFeature(_, msg)) => {
            assert!(
                msg.starts_with(&format!("{stray} is present")),
                "{fixture}: {msg}"
            );
            assert!(msg.contains(condition), "{fixture}: {msg}");
            assert!(msg.contains("wrong number of tensors"), "{fixture}: {msg}");
        }
        Err(other) => panic!("{fixture}: expected {stray} refused by name, got {other:?}"),
        Ok(_) => panic!("{fixture}: a file carrying {stray} loaded"),
    }
}

/// `mistral3.cpp:65-71`: no `rope.scaling.type` reads as `linear`
/// (`llama-model.cpp:1499-1502`), so only `rope_freqs` is created and
/// the LongRoPE pair is a stray.
#[test]
fn a_longrope_pair_without_the_longrope_scaling_type_is_refused() {
    assert_refused(
        "mistral3_longrope_pair",
        "rope_factors_long.weight",
        "creates only rope_freqs.weight when rope.scaling.type is \"linear\"",
    );
}

/// `mistral3.cpp:65-67`: under `longrope` only the pair is created, so
/// `rope_freqs` is a stray.
#[test]
fn rope_freqs_under_the_longrope_scaling_type_is_refused() {
    assert_refused(
        "mistral3_longrope_freqs",
        "rope_freqs.weight",
        "creates only rope_factors_long.weight and rope_factors_short.weight when \
         rope.scaling.type is \"longrope\"",
    );
}

/// `exaone.cpp:35` creates `rope_freqs` whatever the key says; this file
/// says `longrope` and carries the pair.
#[test]
fn a_longrope_pair_on_a_rope_freqs_only_graph_is_refused() {
    assert_refused(
        "exaone_longrope_pair",
        "rope_factors_long.weight",
        "creates only rope_freqs.weight,",
    );
}

/// `phimoe.cpp:43-44` create only the pair. frink let `rope_freqs`
/// outrank it, as `get_rope_factors` does among created tensors, and so
/// rotated by a tensor libllama never loads.
#[test]
fn rope_freqs_on_a_longrope_pair_only_graph_is_refused() {
    assert_refused(
        "phimoe_rope_freqs",
        "rope_freqs.weight",
        "creates only rope_factors_long.weight and rope_factors_short.weight,",
    );
}
