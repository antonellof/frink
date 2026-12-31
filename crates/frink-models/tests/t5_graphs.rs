//! `t5` and `t5encoder` (`src/models/t5.cpp` and `t5encoder.cpp` at
//! `447c7e64`; `frink_models::models::t5` for the facts), against llama.cpp
//! itself.
//!
//! `fixtures/decode_steps/t5*.txt` are libllama's: the prompt through
//! `llama_encode`, then 32 greedy tokens from the decoder's start token
//! (`scripts/gptoss_reference_logits.cpp`, F32 KV, flash attention off). The
//! `GOLDEN` arrays are what `tools/llama_logits.c --embed` prints, with flash
//! attention's f16 mask. CI regenerates both (`tools/oracle/goldens.tsv`) and
//! runs `frink parity` on the files with an f16 cache and flash attention.
//! `scripts/make_t5_fixture.py` says how the files differ.

mod common;
use common::engine_golden::{assert_engine_matches_golden, long_prompt};
use common::t5::try_load;
use common::{graph_fixture_path, pin_backend, worst_vs, Backend, GELU_STEP_TOL, GRAPH_PROMPT};
use frink_models::decoder::StepFailed;
use frink_models::encoder::EncodeError;
use frink_models::pooling::PoolingType;
use frink_models::{EmbeddingModel, Engine};

/// f32 accumulation order only. The gated files have ggml's GELU table,
/// whose steps need more: [`GELU_STEP_TOL`] for the encoder's vector, and
/// for a decode [`GATED_TOL`].
const TOL: f32 = 2e-4;

const TEXT: &str = "ab c d ab  e";
/// Past 128 tokens, where the distances stop having buckets of their own.
const LONG: &str = "q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m";

const MEAN_GOLDEN: [f32; 32] = [
    0.5986031,
    0.001647177,
    -0.7885178,
    0.30236006,
    0.7434107,
    0.9039588,
    0.50455284,
    -0.76693374,
    -0.3553432,
    0.2589295,
    -0.22768529,
    -0.94622046,
    0.87557197,
    0.3314702,
    0.19598986,
    -0.35729766,
    0.01797201,
    -0.9786137,
    -0.8551571,
    -0.85034335,
    -0.30894953,
    -0.653666,
    -0.7733806,
    -0.34631,
    1.391972,
    0.912853,
    -0.41462296,
    1.6491556,
    -0.49002692,
    -0.26320046,
    -0.03454956,
    0.8977104,
];

const LONG_GOLDEN: [f32; 32] = [
    -0.17274074,
    0.27459893,
    -0.8559083,
    0.6684968,
    0.38856414,
    1.6172258,
    0.12222967,
    0.060935225,
    -0.56784755,
    0.8343076,
    0.047612887,
    -0.52547526,
    1.4529928,
    -1.1565096,
    0.21435398,
    -0.3747491,
    -0.1267056,
    0.37679544,
    0.23627996,
    0.2568127,
    -0.93610835,
    -0.33167276,
    -1.6358248,
    0.6430188,
    -0.028789755,
    0.10273978,
    0.09333432,
    0.5857307,
    0.1295865,
    0.02901818,
    0.16680233,
    -0.2697008,
];

const BOTH_WAYS_MEAN_GOLDEN: [f32; 32] = [
    0.34396306,
    -0.50885504,
    -1.2626917,
    0.42278793,
    0.99422663,
    0.60554564,
    0.16563562,
    -0.6617413,
    -0.40952516,
    -0.37819543,
    -0.22684968,
    0.5802648,
    1.2229927,
    0.3031226,
    0.09499462,
    -0.23660193,
    -0.82891715,
    -0.9757739,
    -0.31410468,
    0.122528434,
    -0.12939359,
    -1.239571,
    0.71714395,
    -0.4612464,
    1.2480028,
    0.11924628,
    0.16644342,
    -0.3625919,
    -0.6636043,
    -0.5396322,
    0.00536229,
    -0.23879826,
];

const BOTH_WAYS_LONG_GOLDEN: [f32; 32] = [
    0.01826233,
    0.54539126,
    -1.2202822,
    1.2647738,
    0.55361515,
    1.4343871,
    0.09946458,
    -0.12096388,
    -1.1705228,
    0.85805905,
    0.8055499,
    -0.7989619,
    1.4691658,
    -0.98040706,
    0.09187159,
    0.002276757,
    0.004849325,
    0.45932963,
    0.98692775,
    0.29641882,
    -0.72136146,
    -0.44347882,
    -2.098766,
    -0.32391766,
    0.15010373,
    -0.29848984,
    -0.13784052,
    1.0043775,
    -0.11234712,
    0.2511668,
    0.007881958,
    -0.822025,
];

const CLS_GOLDEN: [f32; 32] = [
    0.820498,
    -0.56486255,
    -0.16033676,
    0.19851081,
    2.545247,
    0.69846225,
    0.23952423,
    -0.85617006,
    0.58216256,
    -0.09914257,
    -0.3635031,
    -1.8444287,
    0.8120756,
    1.885891,
    0.05884996,
    0.13751721,
    0.3849488,
    -0.8769702,
    0.17902741,
    -0.13313906,
    -0.7342892,
    -0.7423138,
    -0.6752655,
    0.16213845,
    1.4443941,
    1.1613711,
    -0.57011044,
    1.8982958,
    -0.341192,
    -0.88525945,
    -0.11694838,
    0.3545061,
];

const LAST_GOLDEN: [f32; 32] = [
    0.5996448,
    0.5395698,
    -2.0171652,
    0.37731212,
    0.894704,
    1.1794292,
    0.9040663,
    -0.64311975,
    -0.44647375,
    0.400231,
    -1.7388,
    -0.14013654,
    2.9836986,
    -0.22105189,
    -0.0069484077,
    -0.5261855,
    -0.6885274,
    -1.1028683,
    -0.8413632,
    -1.0583658,
    -0.2797013,
    -1.1085188,
    -0.32434133,
    -0.14201802,
    1.8382772,
    -0.6040856,
    -0.47795564,
    0.12803452,
    -0.551707,
    0.58779794,
    -0.92704475,
    0.7955674,
];

const GATED_GOLDEN: [f32; 32] = [
    0.3195206,
    -0.30136263,
    0.11573904,
    -0.87835634,
    -1.2992263,
    -0.1055726,
    0.10087521,
    -0.3445459,
    0.075561695,
    0.27004558,
    -0.16668132,
    0.52930295,
    -0.018833188,
    -0.41632968,
    0.5762445,
    0.460937,
    -0.8732996,
    -0.49616548,
    -0.661643,
    0.66936076,
    1.0848789,
    0.15245543,
    0.76302207,
    0.0551214,
    -0.84759927,
    -0.02489255,
    0.5425746,
    -0.04828677,
    -0.028319214,
    0.08317988,
    0.3918424,
    -0.47732112,
];

/// The golden is x86's. libllama's own answer on an arm64 Mac is 2.14e-3 from
/// it, and moves by up to 4.5e-3 when the last bits of the file's f32 tensors
/// flip (sixteen draws, the tokens stay: the best two logits are never less
/// than 0.020 apart).
const GATED_TOL: f32 = 5e-3;
/// libllama's own answer to the long prompt moves by up to 2e-2 on the gated
/// file when the last bits of the embeddings flip (eight draws, the tokens
/// stay), and by 5e-5 on the other one (three draws).
const GATED_LONG_TOL: f32 = 2e-2;

#[test]
fn both_forms_match_llama_cpp_from_the_prompt_through_a_greedy_decode() {
    for (name, tol, long_tol) in [("t5", TOL, TOL), ("t5_gated", GATED_TOL, GATED_LONG_TOL)] {
        let engine = try_load(name).expect("loads");
        assert_engine_matches_golden(&engine, name, &GRAPH_PROMPT, &[], tol);
        let long = format!("{name}_long");
        assert_engine_matches_golden(&engine, &long, &long_prompt(), &[], long_tol);
    }
}

/// A state takes another prompt from the start.
#[test]
fn a_second_prompt_forgets_the_first() {
    let engine = try_load("t5").expect("loads");
    let mut state = engine.new_state();
    let answer = |prompt: &[usize], state: &mut _| {
        let start = engine.encode_prompt(prompt, state).expect("encodes");
        let start = start.expect("an encoder");
        let first = engine.forward_token(start, 0, state);
        (first, engine.forward_token(7, 1, state))
    };
    let want = answer(&GRAPH_PROMPT, &mut state);
    assert_ne!(answer(&[9, 8], &mut state), want);
    assert_eq!(answer(&GRAPH_PROMPT, &mut state), want);
}

/// An error and not a panic, whoever drives the engine.
#[test]
fn a_decoder_without_a_prompt_is_a_named_error() {
    let engine = try_load("t5").expect("loads");
    let mut state = engine.new_state();
    let named = |r: Result<Vec<f32>, StepFailed>, why: &str| {
        let err = r.expect_err(why).to_string();
        assert!(err.contains(why), "{err}");
    };
    let unread = "the encoder has read no prompt";
    named(engine.try_forward_token(0, 0, &mut state), unread);
    named(engine.try_prefill(&[3, 7], 0, &mut state), unread);

    let empty = engine.encode_prompt(&[], &mut state);
    assert!(
        matches!(empty, Err(EncodeError::EmptySequence)),
        "{empty:?}"
    );
    let unknown = engine.encode_prompt(&[3, 52], &mut state);
    assert!(
        matches!(unknown, Err(EncodeError::TokenOutOfRange { id: 52, .. })),
        "{unknown:?}"
    );
    named(engine.try_forward_token(0, 0, &mut state), unread);

    // A prompt makes the state good again, and a position left out does not.
    let start = engine.encode_prompt(&[3, 7], &mut state).unwrap().unwrap();
    engine
        .try_forward_token(start, 0, &mut state)
        .expect("a row");
    named(
        engine.try_forward_token(3, 2, &mut state),
        "not the next one",
    );
}

fn embedder(name: &str) -> EmbeddingModel {
    pin_backend(Backend::Cpu);
    EmbeddingModel::from_gguf_path(graph_fixture_path(name))
        .unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn assert_near(what: &str, ours: &[f32], golden: &[f32], tol: f32) {
    assert_eq!(ours.len(), golden.len(), "{what}");
    let worst = worst_vs(ours, golden);
    println!("{what}: max |delta| {worst:.3e}");
    assert!(worst < tol, "{what}: {worst}");
}

#[test]
fn the_encoders_pooled_vector_is_llama_cpps() {
    for (name, text, golden) in [
        ("t5encoder_mean", TEXT, &MEAN_GOLDEN),
        ("t5encoder_mean", LONG, &LONG_GOLDEN),
        ("t5encoder_both_ways", TEXT, &BOTH_WAYS_MEAN_GOLDEN),
        ("t5encoder_both_ways", LONG, &BOTH_WAYS_LONG_GOLDEN),
        ("t5encoder_cls", TEXT, &CLS_GOLDEN),
        ("t5encoder_last", TEXT, &LAST_GOLDEN),
        ("t5encoder_gated", LONG, &GATED_GOLDEN),
    ] {
        let ours = embedder(name).embed(text, false).expect("embeds");
        let gated = name == "t5encoder_gated";
        assert_near(name, &ours, golden, if gated { GELU_STEP_TOL } else { TOL });
    }
}

/// The converter writes no pooling type. The weights are the other files',
/// so their goldens hold the rows.
#[test]
fn the_encoders_rows_without_pooling_are_llama_cpps() {
    let m = embedder("t5encoder_none");
    assert_eq!(m.pooling_type(), PoolingType::None);
    assert!(m.embed(TEXT, false).is_err());
    let rows = m.hidden_states(TEXT).unwrap();
    assert_near("first row", &rows[..32], &CLS_GOLDEN, TOL);
    assert_near("last row", &rows[rows.len() - 32..], &LAST_GOLDEN, TOL);
}

/// libllama's ids (`--embed` prints them): an EOS after the text, no BOS.
#[test]
fn the_encoders_tokens_are_llama_cpps() {
    assert_eq!(
        embedder("t5encoder_mean").token_ids(TEXT),
        [49, 10, 12, 49, 14, 2]
    );
}

#[test]
fn what_llama_cpp_cannot_start_is_refused_by_name() {
    for (name, why) in [
        ("t5_no_start", "no token to start the decoder from"),
        ("t5_deep_decoder", "2 decoder layers over 1 encoder layers"),
    ] {
        let Err(err) = try_load(name) else {
            panic!("{name} loaded")
        };
        assert!(err.to_string().contains(why), "{name}: {err}");
    }
}
