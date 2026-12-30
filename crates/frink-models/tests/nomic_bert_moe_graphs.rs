//! `nomic-bert-moe`, and `bert` and `jina-bert-v3` over the same
//! XLM-RoBERTa vocabulary,
//! against llama.cpp's own embedding (`src/models/nomic-bert-moe.cpp` and
//! `bert.cpp` at `447c7e64`; `crate::models::nomic_bert_moe` for the facts),
//! through [`EmbeddingModel`], the type `/v1/embeddings` and `/v1/rerank`
//! serve.
//!
//! The `GOLDEN` arrays are what `tools/llama_logits.c --embed` prints. CI
//! regenerates them (`tools/oracle/goldens.tsv`).
//! `scripts/make_nomic_bert_moe_fixture.py` says how the files differ.

mod common;
use common::{graph_fixture_path, worst_vs, GELU_STEP_TOL};
use frink_models::pooling::PoolingType;
use frink_models::EmbeddingModel;

const TEXT: &str = "ab c d ab  e";
/// 84 tokens: ggml's flash attention runs tiled from 64 rows.
const LONG: &str = "q a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m";

const MEAN_GOLDEN: [f32; 32] = [
    -0.54492605,
    1.139995,
    -0.31600747,
    0.2166234,
    0.057972327,
    1.078362,
    -0.24911444,
    -1.6328992,
    -0.5940238,
    0.07660439,
    1.8153677,
    -1.0744706,
    1.2565795,
    -1.1861774,
    -0.1213603,
    0.07654788,
    0.19869034,
    -0.42595196,
    0.6083361,
    0.77667,
    -0.58309793,
    -1.1819117,
    -0.70929044,
    0.57533485,
    -0.226575,
    0.91448456,
    0.2302936,
    -1.4201007,
    0.68381196,
    0.13922961,
    1.0820109,
    -0.80412173,
];

const LONG_GOLDEN: [f32; 32] = [
    -0.50182825,
    0.881755,
    -0.3103997,
    0.36024252,
    0.35016364,
    1.0959255,
    -0.25046897,
    -1.794843,
    -0.45270252,
    -0.12870471,
    1.8520099,
    -1.1081645,
    1.2460382,
    -1.0858829,
    0.03339965,
    -0.02409059,
    -0.38910758,
    -0.6249692,
    0.5253355,
    0.78806114,
    -1.1001108,
    -1.0141098,
    -1.1926376,
    0.67744756,
    0.13643558,
    1.261087,
    0.56277514,
    -0.92926466,
    0.1415915,
    0.34565884,
    0.9681456,
    -0.5027933,
];

const CLS_GOLDEN: [f32; 32] = [
    -0.47709596,
    1.1123071,
    -0.3220573,
    0.22215456,
    -0.013891816,
    1.1298664,
    -0.22034274,
    -1.597193,
    -0.71446776,
    -0.0048763156,
    1.7980015,
    -1.1631159,
    1.2935593,
    -1.2047923,
    -0.0666708,
    0.112573236,
    0.14847194,
    -0.44599557,
    0.5927889,
    0.7773915,
    -0.55766374,
    -1.1795288,
    -0.7167133,
    0.5744928,
    -0.15948737,
    0.9156191,
    0.35096186,
    -1.3887349,
    0.67608255,
    0.12077988,
    1.0516249,
    -0.7836634,
];

const LAST_GOLDEN: [f32; 32] = [
    -0.47692317,
    1.0750215,
    -0.3215479,
    0.14164412,
    0.04580468,
    1.1694977,
    -0.25190502,
    -1.6774939,
    -0.6448473,
    0.020546645,
    1.9123648,
    -1.1425177,
    1.2653931,
    -1.2045671,
    -0.07807968,
    -0.012991607,
    0.1860589,
    -0.3721583,
    0.6690691,
    0.75163,
    -0.5950121,
    -1.1510626,
    -0.6745182,
    0.61227334,
    -0.12904909,
    0.9359009,
    0.27191773,
    -1.4020346,
    0.64596397,
    0.14690956,
    1.0536036,
    -0.8378794,
];

const XLMR_GOLDEN: [f32; 32] = [
    0.40695548,
    1.3801287,
    1.9023346,
    -0.30643132,
    0.17677924,
    0.4459448,
    -0.3299364,
    -0.43530002,
    -1.2773303,
    0.46672806,
    0.18503867,
    -0.5209997,
    0.10836146,
    1.2273602,
    -1.1219877,
    -0.2790745,
    -1.3640144,
    0.15591316,
    -0.010662856,
    -0.12221388,
    0.22846511,
    0.8401881,
    -0.1882892,
    -0.68884563,
    1.205531,
    1.3151933,
    -0.9764003,
    -1.746668,
    0.9450932,
    0.4876058,
    -0.031004062,
    -2.6087582,
];

const XLMR_LONG_GOLDEN: [f32; 32] = [
    0.20982939,
    0.7756517,
    1.7705841,
    -0.36108753,
    0.49862647,
    0.31693992,
    -0.4218108,
    -0.2588439,
    -1.5015638,
    0.46373162,
    0.17438422,
    -0.7841933,
    0.45155638,
    1.6875385,
    -1.2328366,
    -0.24272741,
    -1.4980061,
    0.1796535,
    0.049068592,
    -0.2563538,
    0.16718048,
    0.7746671,
    -0.17770025,
    -0.5164276,
    1.1783264,
    1.6874919,
    -0.49379683,
    -1.3698814,
    1.3071946,
    0.44457957,
    -0.63927484,
    -2.2417035,
];

const JINA_V3_GOLDEN: [f32; 32] = [
    -0.4633003,
    1.8319144,
    1.4218985,
    0.81534594,
    0.19755486,
    1.6860539,
    1.0314435,
    -0.56547487,
    -0.21447773,
    2.4669216,
    0.047766965,
    -0.31552216,
    0.3344812,
    -1.3794228,
    0.35084516,
    -1.2166114,
    -1.5239972,
    0.3496423,
    -0.94984525,
    -0.019917186,
    -0.7703406,
    0.25328562,
    -0.25721675,
    -1.1728973,
    1.2406167,
    -0.22326455,
    -2.6800168,
    0.40796027,
    0.027417384,
    -0.5430657,
    0.4674988,
    -3.0074313,
];

const JINA_V3_LONG_GOLDEN: [f32; 32] = [
    -0.23255457,
    1.6926306,
    1.5815635,
    0.6371945,
    0.55453277,
    2.1275563,
    0.42967057,
    -0.29955584,
    -0.23519121,
    1.5191112,
    -0.20080815,
    -0.60389477,
    0.84718585,
    -1.4715569,
    0.4047295,
    -0.9763167,
    -1.4003924,
    0.73335123,
    -1.1250474,
    -0.20370045,
    -0.79872495,
    0.21899861,
    -0.17072776,
    -1.6206338,
    1.0175971,
    -0.1697503,
    -2.4180574,
    0.60223436,
    0.056497894,
    -0.6079804,
    -0.100736685,
    -3.0238144,
];

const XLMR_RANK_GOLDEN: [f32; 1] = [-0.09387231];

fn load(name: &str) -> EmbeddingModel {
    EmbeddingModel::from_gguf_path(graph_fixture_path(name))
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// At `GELU_STEP_TOL`: ggml rounds the GELU's input, and K and V before its
/// flash attention, to f16, and a value next to the middle of two f16 ones
/// becomes the other when its last bit differs. So a difference of 1e-4
/// here says nothing about the graph. No seed was picked.
fn assert_near(what: &str, ours: &[f32], golden: &[f32]) {
    assert_eq!(ours.len(), golden.len(), "{what}");
    let worst = worst_vs(ours, golden);
    println!("{what}: max |delta| {worst:.3e}");
    assert!(worst < GELU_STEP_TOL, "{what}: {worst}");
}

#[test]
fn the_pooled_vector_is_llama_cpps() {
    for (name, text, golden) in [
        ("nomic_bert_moe_mean", TEXT, &MEAN_GOLDEN),
        ("nomic_bert_moe_mean", LONG, &LONG_GOLDEN),
        ("nomic_bert_moe_cls", TEXT, &CLS_GOLDEN),
        ("nomic_bert_moe_last", TEXT, &LAST_GOLDEN),
        ("bert_xlmr_mean", TEXT, &XLMR_GOLDEN),
        ("bert_xlmr_mean", LONG, &XLMR_LONG_GOLDEN),
        ("jina_bert_v3_xlmr", TEXT, &JINA_V3_GOLDEN),
        ("jina_bert_v3_xlmr", LONG, &JINA_V3_LONG_GOLDEN),
    ] {
        let ours = load(name).embed(text, false).expect("embeds");
        assert_near(name, &ours, golden);
    }
}

/// The weights of the four files are the same, so the rows of the one
/// without a pooling type answer for the others'.
#[test]
fn the_rows_of_a_file_without_pooling_are_llama_cpps() {
    let m = load("nomic_bert_moe_none");
    assert_eq!(m.pooling_type(), PoolingType::None);
    let rows = m.hidden_states(TEXT).unwrap();
    assert_near("first row", &rows[..32], &CLS_GOLDEN);
    assert_near("last row", &rows[rows.len() - 32..], &LAST_GOLDEN);
}

/// `<s> a </s></s> b </s>`, all of it segment 0: the vocabulary has one.
#[test]
fn an_xlm_roberta_reranker_is_llama_cpps() {
    let m = load("bert_xlmr_rank");
    let pair = m.rerank_input("ab c", "d e ab").unwrap();
    assert_eq!(pair.tokens.len(), 9);
    assert_eq!((pair.tokens[3], pair.tokens[4]), (2, 2));
    assert!(pair.segments.iter().all(|&s| s == 0));
    let score = m.rerank_score(&pair).unwrap();
    assert_near("bert_xlmr_rank", &[score], &XLMR_RANK_GOLDEN);
}

/// libllama's ids (`--embed` prints them): "<mask>" takes the space before
/// it, and a letter outside the vocabulary is `<unk>`.
#[test]
fn the_tokens_are_llama_cpps() {
    let mask = "ab <mask> c\n\nd e   <mask>f";
    let bytes = " a\n b  \u{e9} g";
    for (name, text, ids) in [
        (
            "nomic_bert_moe_mean",
            mask,
            &[0, 49, 51, 10, 3, 11, 14, 51, 16, 2][..],
        ),
        ("nomic_bert_moe_mean", bytes, &[0, 6, 3, 8, 4, 3, 18, 2][..]),
        (
            "jina_bert_v3_xlmr",
            mask,
            &[0, 49, 51, 10, 3, 11, 14, 51, 16, 2][..],
        ),
        ("jina_bert_v3_xlmr", bytes, &[0, 6, 3, 8, 4, 3, 18, 2][..]),
    ] {
        assert_eq!(load(name).token_ids(text), ids, "{name}: {text:?}");
    }
}

/// llama-server renders such a file's own template for the pair, and frink
/// does not, so its scores would be others.
#[test]
fn a_reranker_with_its_own_template_is_refused_by_name() {
    let path = graph_fixture_path("bert_xlmr_rank_template");
    let Err(err) = EmbeddingModel::from_gguf_path(path) else {
        panic!("loaded")
    };
    assert!(err.to_string().contains("chat_template.rerank"), "{err}");
}
