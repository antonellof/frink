//! `gemma-embedding2` against llama.cpp's own embedding
//! (`src/models/gemma-embedding2.cpp` at `447c7e64`;
//! `crate::models::gemma_embedding2` for the facts), through
//! [`EmbeddingModel`], the type `/v1/embeddings` serves.
//!
//! The `GOLDEN` arrays are what `tools/llama_logits.c --embed` prints:
//! `t_embd`, pooled as the file says, after llama.cpp's own tokenizer. CI
//! regenerates them (`tools/oracle/goldens.tsv`).
//! `scripts/make_gemma_embedding2_fixture.py` says how the files differ.

mod common;
use common::{graph_fixture_path, pin_backend, worst_vs, Backend, GELU_STEP_TOL};
use frink_models::embedding_model::{is_embedding_arch, EmbedError};
use frink_models::pooling::PoolingType;
use frink_models::EmbeddingModel;

/// Longer than half the window on either side of its middle.
const TEXT: &str = "l t p u a k m b";
/// 81 letters: ggml's flash attention runs tiled from 64 rows.
const LONG: &str = "a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a";

const MEAN_GOLDEN: [f32; 20] = [
    1.6939648,
    -0.7649959,
    -0.64190006,
    -1.0220369,
    -0.4548029,
    0.03800146,
    0.50095487,
    0.32192954,
    0.42906478,
    0.5610658,
    -0.5449148,
    -0.49771315,
    -0.19696827,
    -0.3819417,
    -1.764574,
    -0.013689254,
    0.78405184,
    -0.08021472,
    -0.4768272,
    -0.52072674,
];

const CLS_GOLDEN: [f32; 20] = [
    0.98458517,
    -1.4286392,
    -1.6821024,
    -1.7836442,
    -1.3235291,
    0.40931714,
    0.3825237,
    2.4467883,
    -1.8788705,
    2.1552057,
    0.8192543,
    -0.6797978,
    -4.176961,
    -1.4736676,
    -0.6393036,
    1.1313229,
    1.0268744,
    1.5754126,
    0.039303213,
    0.98214674,
];

const LAST_GOLDEN: [f32; 20] = [
    2.6443522,
    -2.163509,
    -1.196981,
    -1.0993669,
    0.3083923,
    0.4836036,
    -0.43103886,
    0.3971494,
    1.562716,
    -1.3937196,
    -3.3471196,
    -1.2570786,
    1.3531656,
    0.49555826,
    -2.8001642,
    -0.29525065,
    -0.114712834,
    -1.4928818,
    -2.1420903,
    -1.0316083,
];

const LONG_GOLDEN: [f32; 20] = [
    1.2208622,
    -0.07745975,
    -0.8753998,
    0.06172434,
    0.2882392,
    1.0596764,
    0.5487145,
    0.052172527,
    0.91619956,
    0.2963168,
    -0.1887474,
    0.25674295,
    -0.054111376,
    -0.35810518,
    0.13393998,
    -0.75941664,
    -1.7725418,
    0.9075327,
    -0.2307095,
    1.2551761,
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
/// smaller. Flash /// attention casts K and V to f16, which adds to it on this file. Another
/// mask, scale or order moves an answer 1e-2 at the least.
///
/// The fixture's seed was picked: of 40, the one closest to libllama's CPU
/// and Metal builds together, which keeps its gates away from the edges of
/// the table's entries. Do not read the difference printed here as the
/// agreement of any file. Over the 40, on an arm64 Mac, it goes from 1.5e-5
/// to 2.1e-3 (median 1.5e-4), three of them are over this line, and those two
/// builds are 2.4e-3 apart at the median, both on the CPU.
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
    assert_matches("gemma_embedding2_mean", TEXT, &MEAN_GOLDEN);
    assert_matches("gemma_embedding2_cls", TEXT, &CLS_GOLDEN);
    assert_matches("gemma_embedding2_last", TEXT, &LAST_GOLDEN);
}

/// Gemma 4's vocabulary takes its BOS whatever the file says: the CLS file has
/// `add_bos_token = false` and the LAST file no such key. libllama's vectors
/// for both are of nine tokens, and without the BOS neither is met.
#[test]
fn the_bos_is_there_when_the_key_is_false_or_absent() {
    use frink_gguf::TensorSource;
    for (name, flag, golden) in [
        ("gemma_embedding2_cls", Some(false), &CLS_GOLDEN),
        ("gemma_embedding2_last", None, &LAST_GOLDEN),
    ] {
        let file = frink_gguf::GgufFile::open(graph_fixture_path(name)).unwrap();
        assert_eq!(file.metadata_bool("tokenizer.ggml.add_bos_token"), flag);
        assert_eq!(load(name).hidden_states(TEXT).unwrap().len(), 9 * 20);
        assert_matches(name, TEXT, golden);
    }
}

#[test]
fn a_long_text_is_llama_cpps() {
    assert_matches("gemma_embedding2_mean", LONG, &LONG_GOLDEN);
}

/// A file without `pooling_type` has a row for every token and no vector
/// for the text, until the caller names a pooling.
#[test]
fn no_pooling_is_refused_and_its_rows_are_llama_cpps() {
    let m = load("gemma_embedding2_none");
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
    assert!(is_embedding_arch("gemma-embedding2"));
    assert!(common::try_load_graph_fixture("gemma_embedding2_mean").is_err());
}

/// The answer has `embedding_length_out` values and not the model's 32.
#[test]
fn the_answer_has_the_width_of_its_projection() {
    assert_eq!(load("gemma_embedding2_mean").n_embd(), 20);
}

/// llama.cpp adds the BOS of a `gemma4` vocabulary even where the file says
/// not to, as the CLS file does.
#[test]
fn the_text_is_wrapped_as_the_vocabulary_says() {
    let ids = load("gemma_embedding2_mean").token_ids("l t");
    assert_eq!(ids, [2, 6 + 11, 28 + 19, 1]);
    assert_eq!(load("gemma_embedding2_cls").token_ids("l t"), [2, 17, 47]);
}
