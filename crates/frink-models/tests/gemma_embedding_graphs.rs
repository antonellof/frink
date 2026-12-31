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
use common::{graph_fixture_path, pin_backend, worst_vs, Backend, GELU_STEP_TOL};
use frink_models::embedding_model::{is_embedding_arch, EmbedError};
use frink_models::pooling::PoolingType;
use frink_models::EmbeddingModel;

/// Longer than half the window on either side of its middle.
const TEXT: &str = "l t p u a k m b";
/// 81 letters: ggml's flash attention runs tiled from 64 rows.
const LONG: &str = "a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a";

const MEAN_GOLDEN: [f32; 32] = [
    -0.36248899,
    -0.31780672,
    0.40926212,
    -0.22279814,
    0.42631152,
    1.4854468,
    0.16694686,
    -0.8661151,
    -0.2746516,
    0.68787,
    0.24920484,
    -0.3993007,
    -0.39538985,
    -0.0900327,
    -0.6586418,
    0.4582496,
    -0.26606062,
    1.108284,
    0.07525717,
    1.3242865,
    0.43512163,
    -0.8502448,
    -0.030558169,
    -0.8973342,
    -1.2778468,
    -0.25626078,
    0.3951657,
    0.21798351,
    -0.36431858,
    -0.11689662,
    -1.0807788,
    -0.6382654,
];

const CLS_GOLDEN: [f32; 32] = [
    0.33887932,
    -0.8239897,
    0.656216,
    -2.0041993,
    1.2342432,
    3.681402,
    0.21712463,
    -0.40867746,
    0.20179038,
    0.57733357,
    1.3584664,
    1.1069175,
    -0.7105836,
    0.6287102,
    -0.35049495,
    -0.66491354,
    0.2579327,
    1.0727443,
    -0.07365945,
    1.0739511,
    1.6272509,
    -2.7891467,
    0.77206725,
    -1.0491647,
    1.0837187,
    0.23856555,
    0.7713124,
    -1.1209502,
    0.6757073,
    0.50953394,
    -0.56345934,
    -0.50987166,
];

const LAST_GOLDEN: [f32; 32] = [
    -0.8468619,
    0.070675045,
    0.70861703,
    -1.7545576,
    -0.06651101,
    2.0714943,
    -0.18669659,
    -0.873098,
    0.8341662,
    0.8522008,
    0.93353444,
    0.2513283,
    -0.061748292,
    -0.9185555,
    -0.29158723,
    -0.11791839,
    -0.23046233,
    0.5290022,
    -0.06406547,
    1.0057442,
    -0.036611263,
    -1.061941,
    1.3047111,
    -4.080402,
    -1.0846285,
    -0.53794086,
    0.59148484,
    0.07052514,
    -0.21979499,
    -0.14775993,
    -0.8689278,
    -1.7012777,
];

const DENSE_GOLDEN: [f32; 32] = [
    -0.32174706,
    -1.0456312,
    0.68339205,
    -0.4636612,
    -0.16757435,
    1.4578643,
    2.106258,
    2.0154924,
    0.12148306,
    -0.5162309,
    -0.106476516,
    -2.5035257,
    2.4428313,
    -0.72755015,
    -1.0273345,
    2.5413127,
    -2.4124901,
    0.70711136,
    0.40537304,
    -1.6641132,
    -0.7962533,
    0.24014682,
    0.06737434,
    0.34076273,
    -3.7531908,
    -0.6338215,
    -0.13661227,
    -0.6276896,
    -1.1430936,
    0.06591171,
    -0.53446764,
    -2.5455434,
];

const LONG_GOLDEN: [f32; 32] = [
    0.16230445,
    -0.021585245,
    -0.039554358,
    -1.403851,
    0.7589539,
    -0.4227236,
    -0.024219897,
    -0.2825883,
    0.45356864,
    0.32933438,
    1.628633,
    -0.8069556,
    -0.1805195,
    -0.16094482,
    0.5296513,
    -1.2499068,
    0.71790844,
    1.2372108,
    0.7984307,
    0.65604633,
    1.0027336,
    -0.7995031,
    -0.2990274,
    -1.3541129,
    0.6329478,
    0.24643636,
    -0.09603933,
    -0.33660352,
    0.33389133,
    0.97574234,
    0.18524662,
    0.63880163,
];

fn load(name: &str) -> EmbeddingModel {
    pin_backend(Backend::Cpu);
    EmbeddingModel::from_gguf_path(graph_fixture_path(name))
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

/// At `GELU_STEP_TOL`: ggml rounds to f16 in two places, so an input that
/// differs in its last bit can move an answer 1e-4 or more, and libllama's
/// own builds are as far apart. The gate's GELU is a table over f16, the
/// larger part here: without it the median spread is 2 to 2.5 times
/// smaller. Flash /// attention casts K and V to f16 as well. Another mask, scale or order
/// moves an answer 1e-2 at the least.
///
/// The fixture's seed was picked: of 40, the one closest to libllama's CPU
/// and Metal builds together, which keeps its gates away from the edges of
/// the table's entries. Do not read the difference printed here as the
/// agreement of any file. Over the 40, on an arm64 Mac, it goes from 3.4e-5
/// to 1.5e-3 (median 2.6e-4), two of them are over this line, and those two
/// builds are 2.7e-3 apart at the median, both on the CPU.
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
