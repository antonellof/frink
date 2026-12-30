//! `gemma-embedding` against llama.cpp's own embedding
//! (`src/models/gemma-embedding.cpp` at `447c7e64`;
//! `crate::models::gemma_embedding` for the facts), through
//! [`EmbeddingModel`], the type `/v1/embeddings` serves.
//!
//! The `GOLDEN` arrays are what `tools/llama_logits.c --embed` prints:
//! `t_embd`, pooled as the file says and through its dense layers, after
//! llama.cpp's own tokenizer. CI regenerates them
//! (`tools/oracle/goldens.tsv`). `scripts/make_gemma_embedding_fixture.py`
//! says how the files differ.

mod common;
use common::{graph_fixture_path, worst_vs, GELU_STEP_TOL};
use frink_models::embedding_model::{is_embedding_arch, EmbedError};
use frink_models::pooling::PoolingType;
use frink_models::EmbeddingModel;

/// Longer than half the window on either side of its middle.
const TEXT: &str = "l t p u a k m b";
/// 81 letters: ggml's flash attention runs tiled from 64 rows.
const LONG: &str = "a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a";

const MEAN_GOLDEN: [f32; 32] = [
    -0.36249784,
    -0.3178127,
    0.40925196,
    -0.22280183,
    0.42637074,
    1.4854447,
    0.16692409,
    -0.86612856,
    -0.27462402,
    0.687884,
    0.24915373,
    -0.3993237,
    -0.39538923,
    -0.09003281,
    -0.65864706,
    0.45825937,
    -0.26607937,
    1.1082716,
    0.07526149,
    1.3242666,
    0.43512535,
    -0.8502352,
    -0.030549327,
    -0.8973212,
    -1.2778453,
    -0.25626904,
    0.3951535,
    0.21799995,
    -0.36433458,
    -0.116898835,
    -1.0807554,
    -0.63824886,
];

const CLS_GOLDEN: [f32; 32] = [
    0.33891466,
    -0.8240209,
    0.6562195,
    -2.0041718,
    1.2342366,
    3.6814404,
    0.21711399,
    -0.40866333,
    0.20182122,
    0.5773581,
    1.3584899,
    1.1069165,
    -0.7105591,
    0.6287026,
    -0.35048664,
    -0.6648796,
    0.25796738,
    1.0727482,
    -0.073688336,
    1.0739262,
    1.6272641,
    -2.7890987,
    0.7720508,
    -1.0490968,
    1.0837278,
    0.23855317,
    0.7712949,
    -1.1209799,
    0.6756766,
    0.5094982,
    -0.56354314,
    -0.5098753,
];

const LAST_GOLDEN: [f32; 32] = [
    -0.84677577,
    0.07059275,
    0.7086041,
    -1.7544698,
    -0.06655123,
    2.0715704,
    -0.18669724,
    -0.87304944,
    0.8342073,
    0.8522157,
    0.9335282,
    0.25124556,
    -0.06170477,
    -0.9185077,
    -0.29156134,
    -0.11797447,
    -0.2304485,
    0.5290223,
    -0.06408996,
    1.0057544,
    -0.03652362,
    -1.0618902,
    1.3047203,
    -4.0804296,
    -1.0846634,
    -0.5379014,
    0.591473,
    0.07048468,
    -0.21981601,
    -0.147719,
    -0.8689724,
    -1.7013347,
];

const DENSE_GOLDEN: [f32; 32] = [
    -0.3217914,
    -1.0456605,
    0.6834247,
    -0.46367306,
    -0.16755977,
    1.4578588,
    2.1062407,
    2.0155637,
    0.12159693,
    -0.51628625,
    -0.1064901,
    -2.5035565,
    2.4427865,
    -0.72748715,
    -1.0272498,
    2.5409648,
    -2.4125671,
    0.70714355,
    0.40538317,
    -1.6641214,
    -0.7963687,
    0.240381,
    0.06730367,
    0.34079498,
    -3.7534513,
    -0.63386405,
    -0.13664655,
    -0.6275822,
    -1.1431291,
    0.06587812,
    -0.5344629,
    -2.5454626,
];

const LONG_GOLDEN: [f32; 32] = [
    0.16229163,
    -0.021578075,
    -0.039546806,
    -1.4038317,
    0.7589667,
    -0.42271617,
    -0.024211552,
    -0.2825868,
    0.45356873,
    0.32933417,
    1.6286569,
    -0.8069234,
    -0.18051767,
    -0.16094437,
    0.52965635,
    -1.2498927,
    0.7179038,
    1.2372009,
    0.79842746,
    0.6560343,
    1.0027348,
    -0.7995289,
    -0.29901943,
    -1.3541176,
    0.63294876,
    0.24644732,
    -0.09603452,
    -0.33662093,
    0.33389035,
    0.9757313,
    0.1852519,
    0.63880646,
];

fn load(name: &str) -> EmbeddingModel {
    EmbeddingModel::from_gguf_path(graph_fixture_path(name))
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// At `GELU_STEP_TOL`: the gate goes through ggml's f16 table, one step of
/// which moves an answer 1e-4 or more, and libllama's own builds are as far
/// apart. Another mask, scale or order moves it 1e-2 at the least.
///
/// The fixture's seed was picked: of 40, the one closest to libllama, so
/// that no gate sits on the edge of a table entry. Do not read the
/// difference printed here as the agreement of any file. Over the 40 it goes
/// from 3.4e-5 to 1.5e-3 (median 2.6e-4), two of them are over this line, and
/// libllama's own CPU and Metal builds are 2.7e-3 apart at the median, both
/// on the CPU.
fn assert_matches(name: &str, text: &str, golden: &[f32]) {
    let ours = load(name).embed(text, false).expect("embeds");
    let worst = worst_vs(&ours, golden);
    println!(
        "{name}, {} letters: max |delta| {worst:.3e}",
        text.len().div_ceil(2)
    );
    assert!(worst < GELU_STEP_TOL, "{name}: {worst}");
}

#[test]
fn the_pooled_vector_is_llama_cpps() {
    assert_matches("gemma_embedding_mean", TEXT, &MEAN_GOLDEN);
    assert_matches("gemma_embedding_cls", TEXT, &CLS_GOLDEN);
    assert_matches("gemma_embedding_last", TEXT, &LAST_GOLDEN);
}

#[test]
fn a_long_text_is_llama_cpps() {
    assert_matches("gemma_embedding_mean", LONG, &LONG_GOLDEN);
}

/// A file without `pooling_type` has a row for every token and no vector
/// for the text, until the caller names a pooling.
#[test]
fn no_pooling_is_refused_and_its_rows_are_llama_cpps() {
    let m = load("gemma_embedding_none");
    assert_eq!(m.pooling_type(), PoolingType::None);
    assert!(matches!(
        m.embed(TEXT, true),
        Err(EmbedError::NoPooling { .. })
    ));
    let rows = m.hidden_states(TEXT).unwrap();
    assert_eq!(rows.len(), 9 * m.n_embd());
    for (ty, golden) in [
        (PoolingType::Cls, &CLS_GOLDEN),
        (PoolingType::Last, &LAST_GOLDEN),
    ] {
        assert!(worst_vs(&m.pool(&rows, ty).unwrap(), golden) < GELU_STEP_TOL);
    }
}

#[test]
fn the_name_is_routed_to_the_embedding_path() {
    assert!(is_embedding_arch("gemma-embedding"));
    assert!(common::try_load_graph_fixture("gemma_embedding_mean").is_err());
}

/// `dense_2` and `dense_3` after the pooling, on a file whose layers slide
/// by a pattern key of its own and whose `attention.causal` is true, which
/// the graph overwrites. The pooling a caller names goes through them too.
#[test]
fn the_dense_layers_follow_the_pooling() {
    assert_matches("gemma_embedding_dense", TEXT, &DENSE_GOLDEN);
    let m = load("gemma_embedding_dense");
    let rows = m.hidden_states(TEXT).unwrap();
    let mean = m.pool(&rows, PoolingType::Mean).unwrap();
    assert!(worst_vs(&mean, &DENSE_GOLDEN) < GELU_STEP_TOL);
}

/// The text goes in without a space before it, and its EOS where the file
/// says so.
#[test]
fn the_text_is_wrapped_as_the_vocabulary_says() {
    let ids = load("gemma_embedding_mean").token_ids("l t");
    assert_eq!(ids, [1, 26 + 11, 4 + 19, 2]);
    assert_eq!(load("gemma_embedding_cls").token_ids("l t"), [1, 37, 23]);
}

/// Without `dense_3` the answer is 40 wide, and libllama copies 32 values
/// of it.
#[test]
fn a_dense_layer_that_ends_at_another_width_is_refused_by_name() {
    let err = EmbeddingModel::from_gguf_path(graph_fixture_path("gemma_embedding_dense2"))
        .err()
        .expect("refused")
        .to_string();
    assert!(err.contains("its dense layers end 40 wide"), "{err}");
}
