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
const LONG: &str = "a i s i a q m k k m q a i s i a q m k k m q a i s i a q m k k m q a i s i a q m k k m q a i s i a q m k k m q a i s i a q m k k m q a i s i";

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
    -0.51700795,
    -0.48736578,
    -0.2975184,
    1.5277389,
    -0.4587637,
    0.78105223,
    -1.2529371,
    -0.33559495,
    -0.0045596175,
    1.0791299,
    0.25486678,
    -1.0309336,
    0.37505734,
    -1.4078652,
    -0.7328585,
    0.4221741,
    -0.6604815,
    -0.043215353,
    0.68415207,
    3.1637797,
    0.16228878,
    0.056598566,
    0.37197646,
    0.31115097,
    0.071548425,
    0.20469627,
    0.1406019,
    0.11364286,
    -0.17177522,
    -0.22928332,
    0.35107392,
    -0.09442541,
];

const CAUSAL_LONG_GOLDEN: [f32; 32] = [
    -2.3982882,
    -0.43026662,
    0.07875052,
    0.79326123,
    -1.3478729,
    0.78228366,
    -2.2585194,
    -1.0162953,
    -0.44646087,
    1.2955073,
    -0.6283215,
    -0.1191072,
    0.107388794,
    -1.6117055,
    1.1530131,
    0.6006375,
    -0.2695387,
    -0.4427666,
    0.9111295,
    3.2480628,
    0.46268862,
    0.06299179,
    -0.1343534,
    0.437735,
    -0.1445824,
    1.2166221,
    0.45222142,
    0.623696,
    -0.6184736,
    -0.47126025,
    0.08936128,
    -0.10976288,
];

fn load(name: &str) -> EmbeddingModel {
    EmbeddingModel::from_gguf_path(graph_fixture_path(name))
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn assert_matches(name: &str, text: &str, golden: &[f32]) {
    let ours = load(name).embed(text, false).expect("embeds");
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
/// both masks. The mean is 5.1e-6 away with it and 1.3e-5 without, both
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
