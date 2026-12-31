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
use common::{graph_fixture_path, pin_backend, worst_vs, Backend, GELU_STEP_TOL};
use frink_models::pooling::PoolingType;
use frink_models::EmbeddingModel;

const TEXT: &str = "ab c d ab  e";
/// 84 tokens: ggml's flash attention runs tiled from 64 rows.
const LONG: &str = "q a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m a b c ab  i k s k m";

const MEAN_GOLDEN: [f32; 32] = [
    -0.54487514,
    1.1398273,
    -0.31603187,
    0.21673054,
    0.057849158,
    1.0782075,
    -0.2490077,
    -1.6327814,
    -0.5938982,
    0.076678276,
    1.8151978,
    -1.0745603,
    1.2567043,
    -1.1862074,
    -0.12135812,
    0.07665379,
    0.19851117,
    -0.42597324,
    0.60803366,
    0.77673554,
    -0.5831023,
    -1.1819063,
    -0.7094381,
    0.57525843,
    -0.22692414,
    0.9145678,
    0.23051235,
    -1.4199699,
    0.6838124,
    0.13922387,
    1.082017,
    -0.80388284,
];

const LONG_GOLDEN: [f32; 32] = [
    -0.5018307,
    0.8817483,
    -0.310409,
    0.36023164,
    0.3501592,
    1.095933,
    -0.2504699,
    -1.7948337,
    -0.4526863,
    -0.1287148,
    1.8520124,
    -1.108173,
    1.2460517,
    -1.0858853,
    0.033402603,
    -0.024113193,
    -0.3891124,
    -0.62496746,
    0.5253389,
    0.78806114,
    -1.1000891,
    -1.0140972,
    -1.1926473,
    0.67746484,
    0.13642381,
    1.2610822,
    0.5627778,
    -0.9292449,
    0.14158908,
    0.34566844,
    0.9681365,
    -0.50278914,
];

const CLS_GOLDEN: [f32; 32] = [
    -0.4769254,
    1.1124578,
    -0.32237825,
    0.22207907,
    -0.013844639,
    1.1299758,
    -0.2201726,
    -1.5972409,
    -0.71433324,
    -0.0050165653,
    1.7979935,
    -1.1633976,
    1.2938054,
    -1.2047766,
    -0.066479325,
    0.11258322,
    0.1482968,
    -0.44601953,
    0.59266245,
    0.7773948,
    -0.55731237,
    -1.1794982,
    -0.7170057,
    0.57438695,
    -0.15971342,
    0.9157104,
    0.35122654,
    -1.38842,
    0.67591536,
    0.120461054,
    1.0515698,
    -0.783654,
];

const LAST_GOLDEN: [f32; 32] = [
    -0.47675523,
    1.0748246,
    -0.3214459,
    0.1417466,
    0.045510173,
    1.1692421,
    -0.25171387,
    -1.6771773,
    -0.6449706,
    0.020841062,
    1.9120797,
    -1.1426998,
    1.265504,
    -1.2046281,
    -0.07801911,
    -0.01273334,
    0.1858691,
    -0.37226894,
    0.6686801,
    0.7516884,
    -0.59481263,
    -1.1513375,
    -0.67472196,
    0.6120584,
    -0.12939057,
    0.9362059,
    0.27217594,
    -1.4018545,
    0.6460371,
    0.14676002,
    1.0536363,
    -0.8377873,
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
    0.20985194,
    0.7756266,
    1.770613,
    -0.3610934,
    0.49863064,
    0.31690657,
    -0.42180032,
    -0.2588483,
    -1.5015621,
    0.46373928,
    0.17435165,
    -0.78418374,
    0.45154846,
    1.6875681,
    -1.2328298,
    -0.24272484,
    -1.4979945,
    0.1796566,
    0.049080174,
    -0.25635442,
    0.1671763,
    0.77466077,
    -0.17770234,
    -0.5164144,
    1.1783137,
    1.6874757,
    -0.49381143,
    -1.3698843,
    1.307181,
    0.4445899,
    -0.6392869,
    -2.2417119,
];

const JINA_V3_GOLDEN: [f32; 32] = [
    -0.46342352,
    1.8316859,
    1.422016,
    0.81572837,
    0.19728966,
    1.6863688,
    1.0306134,
    -0.5657742,
    -0.2142995,
    2.4673789,
    0.0480788,
    -0.31563246,
    0.33464295,
    -1.3793123,
    0.35077548,
    -1.2163136,
    -1.5245035,
    0.34979782,
    -0.9493338,
    -0.020407159,
    -0.77057385,
    0.2531799,
    -0.25707954,
    -1.1730139,
    1.2404296,
    -0.22333819,
    -2.6803918,
    0.4085735,
    0.027415724,
    -0.5430342,
    0.46789932,
    -3.0070372,
];

const JINA_V3_LONG_GOLDEN: [f32; 32] = [
    -0.23255083,
    1.6926286,
    1.581567,
    0.63718486,
    0.5545317,
    2.1275504,
    0.4296649,
    -0.29953665,
    -0.23518875,
    1.5191202,
    -0.20081683,
    -0.6039399,
    0.8472045,
    -1.4715552,
    0.40472436,
    -0.97630596,
    -1.4003716,
    0.7333454,
    -1.1250193,
    -0.20371322,
    -0.79873735,
    0.21900068,
    -0.1707223,
    -1.6206324,
    1.0175908,
    -0.16975029,
    -2.418066,
    0.60224986,
    0.056495097,
    -0.60798454,
    -0.10075074,
    -3.0238087,
];

const XLMR_RANK_GOLDEN: [f32; 1] = [-0.093393266];

fn load(name: &str) -> EmbeddingModel {
    pin_backend(Backend::Cpu);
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
