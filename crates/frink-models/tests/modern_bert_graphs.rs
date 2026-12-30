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
use common::{graph_fixture_path, worst_vs, GELU_STEP_TOL};
use frink_models::pooling::PoolingType;
use frink_models::EmbeddingModel;

/// Longer than half the window on either side of its middle.
const TEXT: &str = "ab c d ab  e";
/// 94 tokens: ggml's flash attention runs tiled from 64 rows.
const LONG: &str = "q a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m";

const MEAN_GOLDEN: [f32; 32] = [
    -0.78925014,
    -0.35755575,
    0.278884,
    0.26412365,
    -0.80853045,
    0.03152488,
    0.032455377,
    0.6374055,
    -0.124374,
    -0.5723476,
    -0.87629724,
    0.25841355,
    0.41964817,
    0.32807958,
    1.0227339,
    -0.23879142,
    0.60492,
    0.4449765,
    -0.07372965,
    0.16189882,
    0.364138,
    0.52780735,
    0.42859682,
    -0.28882158,
    0.46189985,
    -0.13753861,
    -0.38761526,
    -0.7020554,
    -0.010797922,
    0.16535375,
    -0.832211,
    -0.36832955,
];

const LONG_GOLDEN: [f32; 32] = [
    -0.47931567,
    0.58990216,
    0.8413393,
    -1.1484319,
    -0.34949955,
    0.8110975,
    0.29123935,
    1.2855303,
    0.14758684,
    -0.5048492,
    -1.0184221,
    0.25505126,
    0.11358405,
    -0.91266704,
    0.47989145,
    0.15030424,
    -0.22152077,
    -0.35091093,
    -0.14496602,
    -0.20514983,
    0.023944879,
    0.025975013,
    -0.23117445,
    -0.1750039,
    -0.33411592,
    -0.56926227,
    0.65705353,
    0.24246107,
    0.29257736,
    -0.18506318,
    0.11402815,
    -0.1970694,
];

const CLS_GOLDEN: [f32; 32] = [
    -0.45607278,
    1.3213259,
    -1.2621416,
    1.9536147,
    -0.52765024,
    -0.23184206,
    1.1429236,
    0.24059726,
    0.17033169,
    -1.6509663,
    -1.9296073,
    -0.038976397,
    -0.9498078,
    -1.1434401,
    0.80546016,
    0.064623356,
    0.40291694,
    1.7116718,
    -0.70407474,
    -0.6102591,
    -0.075842895,
    1.1155982,
    0.56701803,
    -1.9288323,
    -0.4037315,
    2.5703285,
    -1.0992892,
    1.013634,
    -0.25595415,
    -0.7874883,
    -0.7904118,
    1.1364571,
];

const LAST_GOLDEN: [f32; 32] = [
    0.47529718,
    -0.6395987,
    -0.19861066,
    1.3140045,
    -0.57354677,
    0.54286116,
    -0.16991773,
    0.4243707,
    -0.5636254,
    1.2442952,
    -1.646984,
    -0.398509,
    0.5272417,
    -0.3275328,
    0.75265795,
    -0.20299087,
    1.0350155,
    -0.754842,
    -0.5510671,
    0.7146526,
    0.53892684,
    2.435593,
    0.30334044,
    3.5253472,
    0.116014585,
    0.44724172,
    -0.13658607,
    -1.2800481,
    -0.5519101,
    -1.1744632,
    -1.532602,
    -0.9282831,
];

const NONE_GOLDEN: [f32; 32] = [
    0.28487557,
    0.64954764,
    -0.48149782,
    -0.21388495,
    0.28791505,
    0.5909343,
    -0.027733415,
    1.2604866,
    0.14068215,
    -1.1403834,
    -4.498132,
    0.29097596,
    0.27020258,
    -0.6015465,
    0.6891444,
    1.3698012,
    -0.40518162,
    -1.7548672,
    -1.0360807,
    0.88793457,
    -0.10264137,
    0.46594432,
    -1.3142996,
    0.5194231,
    0.057495195,
    -0.40525073,
    0.547201,
    0.56629825,
    0.86285716,
    -0.56788546,
    1.2851317,
    -1.4580369,
];

const MMBERT_GOLDEN: [f32; 32] = [
    0.30783165,
    -0.56309843,
    0.19593936,
    1.0091965,
    -0.11731924,
    -0.02139011,
    0.65974057,
    0.2805794,
    -0.4338569,
    -0.1685772,
    0.46184143,
    -1.0182924,
    -0.29226512,
    0.12702581,
    0.51649594,
    0.500365,
    0.11434744,
    -0.96982944,
    -1.0932764,
    -0.4537915,
    -0.17678037,
    -0.06978765,
    0.4740362,
    0.5487504,
    -0.06367664,
    0.8035496,
    -0.3514868,
    -0.88314664,
    -0.6812209,
    0.4368917,
    -0.1806179,
    0.6997824,
];

const GRANITE_GOLDEN: [f32; 32] = [
    0.5378461,
    -0.18680744,
    -0.014607336,
    0.906668,
    -0.94102466,
    0.1684801,
    -0.055670295,
    0.7288557,
    0.060547553,
    0.11636142,
    0.1992785,
    -0.005825745,
    -0.061350305,
    0.32034793,
    -0.2414972,
    -0.05220149,
    0.6488011,
    -1.2834272,
    -0.13425303,
    -0.62569,
    -0.42039493,
    0.6872981,
    -0.2562994,
    -0.83461225,
    0.15217993,
    0.39968628,
    0.25133178,
    -0.4859557,
    -0.017349288,
    0.0010100399,
    0.17363353,
    0.35162827,
];

const RANK_GOLDEN: [f32; 1] = [0.91512054];

const RANK_CLS_GOLDEN: [f32; 1] = [0.46449178];

fn load(name: &str) -> EmbeddingModel {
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
