//! `llama-embed` against llama.cpp's own embedding
//! (`src/models/llama-embed.cpp` at `447c7e64`; `crate::models::llama_embed`
//! for the facts): llama's layers with no head and no cache, through
//! [`EmbeddingModel`], the type `/v1/embeddings` serves.
//!
//! # Where the numbers come from
//!
//! The `GOLDEN` arrays are what `tools/llama_logits.c --embed` prints:
//! `t_embd`, pooled as the file says, after llama.cpp's own tokenizer. CI
//! regenerates them (`tools/oracle/goldens.tsv`). The four files hold the
//! same weights and differ in their keys:
//!
//! | fixture | `attention.causal` | pooling | EOS |
//! |---|---|---|---|
//! | `llama_embed_mean` | false | MEAN | added |
//! | `llama_embed_cls` | false | CLS | no |
//! | `llama_embed_causal` | no key, so causal | LAST | no |
//! | `llama_embed_none` | false | no key, so none | no |
//!
//! ```text
//! PYTHONPATH=$LLAMA/gguf-py python3 scripts/make_llama_embed_fixture.py \\
//!     crates/frink-models/tests/fixtures/llama_embed_mean_tiny.gguf \\
//!     [--causal | --cls | --none | --q8]
//! ```

mod common;
use common::{graph_fixture_path, worst_vs, GRAPH_TOL};
use frink_models::embedding_model::{is_embedding_arch, EmbedError};
use frink_models::pooling::{l2_normalize, pool, PoolingType};
use frink_models::EmbeddingModel;

/// Its order matters: "u p t l" is another vector.
const TEXT: &str = "l t p u";
/// 70 tokens and the BOS: ggml's flash attention runs tiled from 64.
const LONG: &str = "a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a";

const MEAN_GOLDEN: [f32; 32] = [
    0.43692508,
    0.69802105,
    -0.25228667,
    0.36319506,
    -0.20428836,
    -0.39718196,
    0.45832637,
    0.0072446563,
    0.20149152,
    0.5360783,
    -0.5579623,
    0.21762541,
    -0.12693654,
    -0.096786484,
    -0.05902217,
    -0.6616429,
    -0.27706683,
    0.048987065,
    -1.5030383,
    0.3695754,
    -0.024035038,
    -0.012672463,
    0.30237898,
    -0.016869303,
    -0.032279097,
    -0.0580545,
    -0.014362378,
    -0.26031023,
    -0.5488559,
    -0.27872008,
    -0.058666117,
    1.1060838,
];

const CLS_GOLDEN: [f32; 32] = [
    1.8883287,
    1.0135235,
    0.1887566,
    1.0800078,
    -0.45672768,
    -1.74442,
    0.9431246,
    -0.29757273,
    -1.1302574,
    -0.8196913,
    -0.5089423,
    2.1966558,
    -0.7959815,
    1.327275,
    1.3487236,
    -0.56722,
    0.4380417,
    0.74043965,
    -2.23273,
    -0.39088416,
    -0.27892712,
    -0.51942974,
    0.13989286,
    -0.94717866,
    0.5175948,
    0.5675554,
    0.24879183,
    -0.31512335,
    -0.78715634,
    -0.73833996,
    -0.10927921,
    1.1986988,
];

const CAUSAL_GOLDEN: [f32; 32] = [
    2.090752,
    1.8772693,
    1.0090512,
    0.04866143,
    0.40099323,
    0.14623588,
    0.86905193,
    -1.5919445,
    1.0813255,
    0.29696,
    -0.2812878,
    0.6435937,
    -0.32203782,
    -1.0354674,
    -1.8690304,
    0.5193233,
    0.070166096,
    -0.49126384,
    -1.4846475,
    -0.7899268,
    -0.28629756,
    -0.098730534,
    -1.4701967,
    0.63009506,
    -0.24493869,
    1.4519252,
    -0.19704053,
    -1.3441651,
    0.8388106,
    -0.48107737,
    -0.65037256,
    0.4451804,
];

const LONG_GOLDEN: [f32; 32] = [
    -0.61919874,
    -0.2776807,
    -0.30306894,
    1.0968533,
    -0.4508739,
    0.7471026,
    -0.94753855,
    -0.45836997,
    0.13895614,
    0.8558434,
    0.13451211,
    -0.70554346,
    0.34021458,
    -0.98729193,
    -0.4957145,
    0.29043132,
    -0.60053796,
    -0.045971543,
    0.46846214,
    2.9535475,
    0.18163815,
    -0.02723852,
    0.33630916,
    0.46459675,
    0.14949504,
    0.3114987,
    0.1721996,
    0.11586015,
    -0.39676017,
    -0.24457422,
    0.32925358,
    -0.36423588,
];

const CAUSAL_LONG_GOLDEN: [f32; 32] = [
    1.8434557,
    -0.29528815,
    1.2706515,
    -0.059399087,
    0.63213176,
    1.0707108,
    1.2242538,
    -0.97834367,
    0.0833639,
    0.020795932,
    0.50687236,
    -1.5663794,
    0.023032455,
    -2.0893867,
    1.2676939,
    -0.01051522,
    -1.2307634,
    0.56365675,
    -0.7209784,
    3.351565,
    -0.13923807,
    -0.66563445,
    1.4614409,
    1.3192899,
    0.78196603,
    0.2907193,
    -0.29753107,
    -0.09053917,
    -0.30685097,
    0.5994734,
    -0.032528933,
    0.38734183,
];

/// On the CPU, whose goldens these are: unpinned, a Metal build ran part of
/// each text on the GPU, and GitHub's was 4.4e-5 off (#1161).
fn load(name: &str) -> EmbeddingModel {
    common::pin_backend(common::Backend::Cpu);
    EmbeddingModel::from_gguf_path(graph_fixture_path(name))
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn assert_matches(name: &str, text: &str, golden: &[f32]) {
    let ours = load(name).embed(text, false).expect("embeds");
    assert_eq!(ours.len(), golden.len(), "{name}");
    let worst = worst_vs(&ours, golden);
    println!(
        "{name}, {} letters: max |delta| {worst:.3e}",
        text.len().div_ceil(2)
    );
    assert!(worst < GRAPH_TOL, "{name}: {worst}");
}

#[test]
fn the_pooled_vector_is_llama_cpps() {
    assert_matches("llama_embed_mean", TEXT, &MEAN_GOLDEN);
    assert_matches("llama_embed_cls", TEXT, &CLS_GOLDEN);
    assert_matches("llama_embed_causal", TEXT, &CAUSAL_GOLDEN);
}

/// From 64 rows ggml's attention is the tiled one, and so is frink's for
/// both masks. The mean is 4.8e-7 away with it and 1.1e-5 without, both
/// inside the tolerance: this holds the masks over a long text, not the
/// choice of kernel.
#[test]
fn a_long_text_is_llama_cpps_both_ways() {
    assert_matches("llama_embed_mean", LONG, &LONG_GOLDEN);
    assert_matches("llama_embed_causal", LONG, &CAUSAL_LONG_GOLDEN);
}

/// The vocabulary's BOS goes before the text and its EOS after it only
/// where the file says so.
#[test]
fn the_text_is_wrapped_as_the_vocabulary_says() {
    assert_eq!(
        load("llama_embed_mean").token_ids(TEXT),
        [1, 15, 23, 19, 24, 2]
    );
    let cls = load("llama_embed_cls");
    assert_eq!(cls.token_ids(TEXT), [1, 15, 23, 19, 24]);
    assert_eq!(cls.decode_tokens(&[15, 23]), " l t");
    assert_eq!(cls.tokenizer_kind(), "gguf-spm");
}

/// Without `attention.causal` the first token is blind to the text after
/// it; with it false, it is not. The mask is the file's, not the name's.
#[test]
fn the_mask_follows_the_key() {
    let first = |name: &str, text: &str| {
        let m = load(name);
        m.hidden_states(text).unwrap()[..m.n_embd()].to_vec()
    };
    let moved = |name: &str| worst_vs(&first(name, "l t p u"), &first(name, "l t p v"));
    assert_eq!(moved("llama_embed_causal"), 0.0);
    assert!(moved("llama_embed_cls") > 1e-2);
}

/// A file without `pooling_type` has a row for every token and no vector
/// for the text, until the caller names a pooling.
#[test]
fn no_pooling_is_refused_and_its_rows_are_llama_cpps() {
    let m = load("llama_embed_none");
    assert_eq!(m.pooling_type(), PoolingType::None);
    assert!(matches!(
        m.embed(TEXT, true),
        Err(EmbedError::NoPooling { .. })
    ));
    let rows = m.hidden_states(TEXT).unwrap();
    assert_eq!(rows.len(), 5 * m.n_embd());
    let first = pool(&rows, m.n_embd(), PoolingType::Cls).unwrap();
    assert!(worst_vs(&first, &CLS_GOLDEN) < GRAPH_TOL);
}

#[test]
fn a_normalized_vector_has_length_one_and_the_same_direction() {
    let mut want = MEAN_GOLDEN.to_vec();
    l2_normalize(&mut want);
    let got = load("llama_embed_mean").embed(TEXT, true).unwrap();
    assert!((got.iter().map(|x| x * x).sum::<f32>() - 1.0).abs() < 1e-5);
    assert!(worst_vs(&got, &want) < GRAPH_TOL);
}

#[test]
fn a_text_past_the_context_is_refused() {
    let err = load("llama_embed_cls")
        .embed(&"a ".repeat(200), true)
        .unwrap_err();
    assert!(err.to_string().contains("exceeds the 128"), "{err}");
}

/// The other half of `llama_embed_is_refused_by_name_because_llama_cpp_
/// builds_no_head` (`tests/proj_bias_graphs.rs`): what cannot generate is
/// routed here.
#[test]
fn the_name_is_routed_to_the_embedding_path() {
    assert!(is_embedding_arch("llama-embed"));
    let err = common::try_load_graph_fixture("llama_embed_mean")
        .err()
        .expect("no logits");
    assert!(err.contains("no output head"), "{err}");
}
