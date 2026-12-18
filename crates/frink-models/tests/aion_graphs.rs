//! Aion, checked against llama.cpp itself (`src/models/aion.cpp` at
//! `752103e9`, `crate::models::aion` for the facts).
//!
//! `aion` is `qwen3` with a per-layer sliding window. The fixture
//! carries flags `[true, false, true]` under a window of 3 (narrower
//! than the six-token prompt, so the mask bites), a model RoPE base of
//! 10000 beside a REQUIRED sliding base of 50 (`:15`), per-head QK RMS
//! norms and no `output.weight`. `each_seam_is_visible_in_the_logits`
//! measures that each moves the logits.
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` array is llama.cpp's own graph over the fixture, through
//! `scripts/gptoss_reference_logits.cpp` linked against a `libllama`
//! built at `752103e9` (CPU, F32 KV, flash attention off); CI
//! regenerates it (`tools/oracle/goldens.tsv`). The 32-step greedy
//! decode is `fixtures/decode_steps/aion.txt`, run by
//! `tests/decode_step_graphs.rs`.
//!
//! | fixture | what it carries |
//! |---|---|
//! | `aion` | the served shape |
//! | `aion_short_pattern` | two flags for three layers: `aion.cpp:9-11` throws, and frink refuses it |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_aion_fixture.py \
//!     crates/frink-models/tests/fixtures/aion_tiny.gguf [--short-pattern]
//! /tmp/ref_logits crates/frink-models/tests/fixtures/aion_tiny.gguf 3 7 11 19 23 5
//! ```

mod common;
use common::{
    assert_all_three_paths_match, assert_decoder_matches_on_all_three_paths, graph_caches,
    graph_fixture_path, kl_vs_golden, load_graph_fixture, worst_vs, GRAPH_PROMPT, GRAPH_TOL,
};
use frink_models::capability::{resolve_architecture, ArchPath, QkNormStyle};
use frink_models::config::RopeLayout;
use frink_models::rope_layers::RopeLayers;
use frink_models::{Decoder, LoadError, ModelConfig};

const AION: &str = "aion";
const AION_SHORT_PATTERN: &str = "aion_short_pattern";

const AION_GOLDEN: [f32; 48] = [
    -0.5478115,
    -0.78616107,
    3.9095123,
    1.4127731,
    0.8307793,
    -1.0991359,
    0.68014365,
    1.6193143,
    -1.6137311,
    -2.535822,
    -1.6569691,
    3.6498938,
    -4.6844034,
    1.6606809,
    3.1739607,
    1.8251796,
    -1.0753508,
    -3.9250681,
    2.702053,
    -2.6588247,
    4.5361094,
    8.550491,
    0.6044184,
    -1.3479986,
    0.6182123,
    3.4330182,
    -6.278201,
    0.82586646,
    -1.8063087,
    4.0600457,
    2.0588646,
    0.2017402,
    -0.407816,
    -0.31227624,
    3.514695,
    2.3341494,
    -3.0327032,
    5.036051,
    0.10478389,
    -1.8077083,
    5.062289,
    0.82541806,
    1.4759893,
    -0.38616896,
    5.6852336,
    -3.7273538,
    -3.1281474,
    -2.625585,
];

fn decode(decoder: &Decoder) -> Vec<f32> {
    let mut kv = graph_caches(decoder);
    let mut out = Vec::new();
    for (pos, &tok) in GRAPH_PROMPT.iter().enumerate() {
        out = decoder.forward_token(tok, pos, &mut kv);
    }
    out
}

#[test]
fn aion_matches_llama_cpp_on_all_three_paths() {
    assert_all_three_paths_match(AION, &AION_GOLDEN);
}

#[test]
fn report_kl_against_llama_cpp() {
    let out = decode(&load_graph_fixture(AION));
    println!(
        "aion: KL(llama.cpp || frink) = {:.3e}, max |delta| = {:.3e}",
        kl_vs_golden(&out, &AION_GOLDEN),
        worst_vs(&out, &AION_GOLDEN)
    );
}

/// What the loader built from the file.
#[test]
fn the_loaded_decoder_is_the_graph() {
    assert!(matches!(
        resolve_architecture(AION),
        Some(ArchPath::GenericGqa {
            rope: RopeLayout::Neox
        })
    ));
    let c = load_graph_fixture(AION).config;
    assert_eq!(c.qk_norm_style, QkNormStyle::PerHead);
    assert_eq!(c.n_layers, 3);
    assert_eq!(c.rope_theta, 10_000.0);
    assert_eq!(c.rope_theta_swa, Some(50.0), "aion.cpp:15");
    assert_eq!(
        c.rope_layers,
        RopeLayers::All,
        "qwen3.cpp ropes every layer"
    );
    assert_eq!(c.layer_sliding_window(0), Some(3));
    assert_eq!(c.layer_sliding_window(1), None);
    assert_eq!(c.layer_sliding_window(2), Some(3));
}

/// Each seam moves the logits on its own, so a loader that dropped any
/// of them is caught by the golden rather than agreeing with it by
/// accident.
#[test]
fn each_seam_is_visible_in_the_logits() {
    let base = load_graph_fixture(AION);
    assert_decoder_matches_on_all_three_paths(&base, &AION_GOLDEN, GRAPH_TOL, "baseline");
    let diverges = |d: &Decoder, what: &str| {
        let worst = worst_vs(&decode(d), &AION_GOLDEN);
        println!("{what}: max |delta| {worst:.3e}");
        assert!(worst > 1e-2, "{what} not seen: {worst}");
    };

    // The sliding layers at the model's base.
    let mut d = load_graph_fixture(AION);
    d.config.rope_theta_swa = Some(10_000.0);
    diverges(&d, "rope.freq_base_swa");

    // No window.
    let mut d = load_graph_fixture(AION);
    d.config.sliding_window = None;
    diverges(&d, "the sliding window");

    // The full layer rotated at the sliding base, i.e. the pattern
    // ignored: every layer sliding.
    let mut d = load_graph_fixture(AION);
    d.config.swa_layers = frink_models::swa_layers::SwaLayers::All;
    diverges(&d, "the per-layer pattern");
}

/// `aion.cpp:7-11` throws unless the pattern has one flag per layer;
/// `crate::models::aion`'s load checks are what refuse it here.
#[test]
fn a_pattern_of_the_wrong_length_is_refused_by_name() {
    let path = graph_fixture_path(AION_SHORT_PATTERN);
    let file = frink_gguf::GgufFile::open(&path).expect("fixture opens");
    let err = ModelConfig::from_gguf(&file).expect_err("refused");
    assert!(matches!(err, LoadError::UnsupportedFeature(..)), "{err}");
    let msg = format!("{err}");
    assert!(msg.contains("2 entries for 3 layers"), "{msg}");
    assert!(msg.contains("aion.cpp:7-11"), "{msg}");
}
