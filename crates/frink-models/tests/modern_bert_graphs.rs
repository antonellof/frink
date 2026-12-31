//! `modern-bert` against llama.cpp's own embedding
//! (`src/models/modern-bert.cpp` at `447c7e64`;
//! `crate::models::modern_bert` for the facts), through
//! [`EmbeddingModel`], the type `/v1/embeddings` and `/v1/rerank` serve.
//!
//! The `GOLDEN` arrays are what `tools/llama_logits.c --embed` prints:
//! `t_embd`, pooled as the file says, or the head's score, after
//! llama.cpp's own tokenizer. CI regenerates them
//! (`tools/oracle/goldens.tsv`). `scripts/make_modern_bert_fixture.py` says
//! how the files differ.

mod common;
use common::{graph_fixture_path, pin_backend, worst_vs, Backend, GELU_STEP_TOL};
use frink_models::pooling::PoolingType;
use frink_models::EmbeddingModel;

/// Longer than half the window on either side of its middle.
const TEXT: &str = "ab c d ab  e";
/// 94 tokens: ggml's flash attention runs tiled from 64 rows.
const LONG: &str = "q a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m";

const MEAN_GOLDEN: [f32; 32] = [
    -0.7892639,
    -0.35753316,
    0.27890602,
    0.26412612,
    -0.8085119,
    0.031515386,
    0.032440647,
    0.6374339,
    -0.124372356,
    -0.57234484,
    -0.87630796,
    0.25840732,
    0.41965196,
    0.32808483,
    1.0227407,
    -0.23880127,
    0.6049225,
    0.44495317,
    -0.07372292,
    0.16191648,
    0.36412808,
    0.5278176,
    0.42859775,
    -0.2888087,
    0.46188843,
    -0.13756508,
    -0.38759542,
    -0.70204854,
    -0.010809373,
    0.16534469,
    -0.83222765,
    -0.36834055,
];

const LONG_GOLDEN: [f32; 32] = [
    -0.47931278,
    0.58996636,
    0.84138596,
    -1.1484487,
    -0.34948146,
    0.81107247,
    0.29127464,
    1.285507,
    0.14757252,
    -0.5048558,
    -1.0184667,
    0.25503966,
    0.113588326,
    -0.9126931,
    0.47990066,
    0.15030783,
    -0.22153285,
    -0.35089725,
    -0.14499253,
    -0.20512934,
    0.023931505,
    0.025991946,
    -0.23119953,
    -0.17499083,
    -0.3341242,
    -0.5692991,
    0.65708727,
    0.24246952,
    0.29258552,
    -0.18505861,
    0.11403425,
    -0.19709738,
];

const CLS_GOLDEN: [f32; 32] = [
    -0.45608565,
    1.3213477,
    -1.2620758,
    1.9535413,
    -0.5276461,
    -0.2319377,
    1.1428393,
    0.24062715,
    0.17041522,
    -1.6509675,
    -1.9296292,
    -0.038936548,
    -0.94971496,
    -1.1434735,
    0.80541,
    0.064530306,
    0.40288168,
    1.7117304,
    -0.7040261,
    -0.61028504,
    -0.075834215,
    1.1156162,
    0.567111,
    -1.9288406,
    -0.40382802,
    2.5702631,
    -1.0991902,
    1.0136621,
    -0.2558784,
    -0.78753257,
    -0.7904489,
    1.1365411,
];

const LAST_GOLDEN: [f32; 32] = [
    0.47529665,
    -0.63960254,
    -0.19861229,
    1.3140051,
    -0.5735492,
    0.5428595,
    -0.16991717,
    0.42436883,
    -0.5636249,
    1.2442964,
    -1.6469854,
    -0.3985083,
    0.527241,
    -0.3275336,
    0.75265557,
    -0.20298995,
    1.0350187,
    -0.75484043,
    -0.5510648,
    0.71465117,
    0.5389319,
    2.4355927,
    0.30334097,
    3.5253472,
    0.11601342,
    0.44724476,
    -0.1365887,
    -1.2800475,
    -0.5519103,
    -1.1744611,
    -1.5326029,
    -0.9282828,
];

const NONE_GOLDEN: [f32; 32] = [
    0.28483787,
    0.6495265,
    -0.48156527,
    -0.21388964,
    0.2879113,
    0.5909021,
    -0.027801936,
    1.2604189,
    0.14068618,
    -1.1403716,
    -4.4980717,
    0.29104543,
    0.2701709,
    -0.60156065,
    0.68919134,
    1.3698025,
    -0.4051887,
    -1.7547829,
    -1.0361111,
    0.8879922,
    -0.10259269,
    0.46601987,
    -1.3143382,
    0.5193483,
    0.057504885,
    -0.40525365,
    0.54717463,
    0.56631595,
    0.86288255,
    -0.5678055,
    1.2850556,
    -1.458142,
];

const MMBERT_GOLDEN: [f32; 32] = [
    0.30778927,
    -0.5630638,
    0.19594055,
    1.0091411,
    -0.117211856,
    -0.021406323,
    0.6597822,
    0.28057706,
    -0.43387407,
    -0.16863488,
    0.4618536,
    -1.0182512,
    -0.2922232,
    0.12701952,
    0.5165069,
    0.50037616,
    0.11432473,
    -0.96976113,
    -1.0933002,
    -0.4538096,
    -0.17680357,
    -0.06984486,
    0.4739995,
    0.5487187,
    -0.063695654,
    0.80351347,
    -0.35152408,
    -0.8830517,
    -0.6812271,
    0.43690482,
    -0.18061146,
    0.6997837,
];

const GRANITE_GOLDEN: [f32; 32] = [
    0.5378469,
    -0.18680602,
    -0.0146074295,
    0.9066705,
    -0.9410279,
    0.16848008,
    -0.05566979,
    0.7288554,
    0.06054826,
    0.11636321,
    0.19927868,
    -0.005824305,
    -0.06135053,
    0.3203491,
    -0.24149725,
    -0.05220066,
    0.6488002,
    -1.2834294,
    -0.1342546,
    -0.6256876,
    -0.42039466,
    0.68729794,
    -0.256298,
    -0.8346125,
    0.15218008,
    0.3996871,
    0.25133035,
    -0.4859543,
    -0.017349675,
    0.0010069981,
    0.17363465,
    0.35162368,
];

const RANK_GOLDEN: [f32; 1] = [0.9150526];

const RANK_CLS_GOLDEN: [f32; 1] = [0.46447718];

fn load(name: &str) -> EmbeddingModel {
    pin_backend(Backend::Cpu);
    EmbeddingModel::from_gguf_path(graph_fixture_path(name))
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// At `GELU_STEP_TOL`, though only the mmBERT file has a GELU of ggml's
/// table: flash attention rounds K and V to f16 too, and a value next to
/// the middle of two f16 ones becomes the other when its last bit differs.
/// On an arm64 Mac, flipping last bits of the embeddings moved these
/// answers by up to 5e-4 (1e-4 to 2e-4 at the median of the long text), and
/// by 3e-5 at most with K and V left in f32. So a difference of 1e-4 here
/// says nothing about the graph; another window, rotation or order moves
/// an answer 1e-2 at the least. No seed was picked.
fn assert_near(what: &str, ours: &[f32], golden: &[f32]) {
    assert_eq!(ours.len(), golden.len(), "{what}");
    let worst = worst_vs(ours, golden);
    println!("{what}: max |delta| {worst:.3e}");
    assert!(worst < GELU_STEP_TOL, "{what}: {worst}");
}

#[test]
fn the_pooled_vector_is_llama_cpps() {
    for (name, text, golden) in [
        ("modern_bert_mean", TEXT, &MEAN_GOLDEN),
        ("modern_bert_mean", LONG, &LONG_GOLDEN),
        ("modern_bert_cls", TEXT, &CLS_GOLDEN),
        ("modern_bert_last", TEXT, &LAST_GOLDEN),
        ("modern_bert_mmbert", TEXT, &MMBERT_GOLDEN),
        ("modern_bert_granite", TEXT, &GRANITE_GOLDEN),
    ] {
        let ours = load(name).embed(text, false).expect("embeds");
        assert_near(name, &ours, golden);
    }
}

/// No window and no pooling: the rows as they are, of which the golden is
/// the first.
#[test]
fn a_file_with_no_window_sees_the_whole_text() {
    let m = load("modern_bert_none");
    assert_eq!(m.pooling_type(), PoolingType::None);
    let rows = m.hidden_states(LONG).unwrap();
    assert_near("modern_bert_none", &rows[..32], &NONE_GOLDEN);
}

/// The head reads the mean and activates with the exact GELU, unless the
/// file names the CLS row and `tanh`.
#[test]
fn the_rank_head_is_llama_cpps() {
    for (name, golden) in [
        ("modern_bert_rank", &RANK_GOLDEN),
        ("modern_bert_rank_cls", &RANK_CLS_GOLDEN),
    ] {
        let m = load(name);
        let pair = m.rerank_input("ab c", "d e ab").unwrap();
        // `<bos> ab c <eos><sep> d e ab <eos>`, as llama-server builds it.
        assert_eq!(pair.tokens.len(), 9);
        assert_eq!((pair.tokens[3], pair.tokens[4]), (2, 3));
        assert_near(name, &[m.rerank_score(&pair).unwrap()], golden);
    }
}

/// libllama's ids for the three vocabularies (`--embed` prints them): the
/// byte map's, mmBERT's, whose every line starts with the metaspace, and
/// Granite's, whose every line does not. "[MASK]" takes the space before
/// it, and the byte map's file has no token for a letter outside it.
#[test]
fn the_tokens_are_llama_cpps() {
    let mask = "ab [MASK] c\n\nd e   [MASK]f";
    let bytes = " a\n b  \u{e9} g";
    for (name, text, ids) in [
        (
            "modern_bert_mean",
            mask,
            &[1, 51, 4, 31, 5, 5, 10, 33, 4, 12, 2][..],
        ),
        ("modern_bert_mean", bytes, &[1, 29, 5, 30, 6, 6, 35, 2][..]),
        (
            "modern_bert_mmbert",
            mask,
            &[
                1, 53, 7, 147, 133, 121, 139, 131, 149, 32, 6, 33, 34, 7, 7, 7, 147, 133, 121, 139,
                131, 149, 13, 2,
            ][..],
        ),
        (
            "modern_bert_mmbert",
            bytes,
            &[1, 30, 5, 31, 7, 7, 251, 225, 36, 2][..],
        ),
        (
            "modern_bert_granite",
            mask,
            &[1, 52, 4, 32, 6, 11, 34, 4, 13, 2][..],
        ),
        (
            "modern_bert_granite",
            bytes,
            &[1, 30, 5, 7, 54, 7, 251, 225, 36, 2][..],
        ),
    ] {
        assert_eq!(load(name).token_ids(text), ids, "{name}: {text:?}");
    }
}
