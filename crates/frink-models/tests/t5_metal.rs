//! `t5` and `t5encoder` on Metal against libllama's own Metal build at the
//! pin, `-ngl 99`: the matrix products go to the device one at a time, and
//! the attentions, the norms and the activations between them stay on the
//! CPU. Only a quantized matrix is sent, so the fixtures are the Q8_0 ones,
//! and libllama's CPU answers those otherwise, since it rounds the
//! activations to Q8_0 too.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;
use common::engine_golden::{assert_engine_matches_golden, STEPS};
use common::t5::try_load;
use common::{graph_fixture_path, pin_backend, worst_vs, Backend, GRAPH_PROMPT};
use frink_models::EmbeddingModel;

const LONG: &str = "q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m q a b c ab  i k s k m a b c ab  i k s k m";

const ENCODER_GOLDEN: [f32; 64] = [
    -0.9239929,
    0.1918753,
    -0.90722895,
    0.5051829,
    -0.18483761,
    0.08251168,
    0.09206915,
    -0.47545248,
    -0.076335765,
    -0.091100946,
    -0.0060996464,
    -0.82208073,
    0.5152966,
    -0.03644769,
    0.64051855,
    0.05323952,
    -0.7961465,
    1.2370944,
    1.0984787,
    -0.19764207,
    -0.40997082,
    -1.5455277,
    -0.018770384,
    0.38298935,
    -0.49308985,
    -0.43291998,
    -0.34586626,
    0.44758388,
    0.08846824,
    0.05230572,
    -0.043775756,
    -0.7367694,
    -0.23772614,
    -0.44969773,
    0.460508,
    -0.41843894,
    -0.16333285,
    -0.84505624,
    0.25898775,
    0.07473168,
    0.4977069,
    0.22579779,
    -0.018012967,
    0.25786847,
    0.3402897,
    -0.6391921,
    0.51345897,
    -0.9580933,
    0.14872183,
    -0.60291135,
    -0.6088451,
    -0.0027767122,
    -1.4330951,
    -0.023569385,
    1.964322,
    -0.994878,
    0.28563982,
    -0.38636148,
    -0.2992078,
    0.9672855,
    -0.20288254,
    -0.35897452,
    0.305302,
    0.08086759,
];

const TOL: f32 = 1e-3;

/// How many batches the device ran for `f`.
fn sent(f: impl FnOnce()) -> u64 {
    let before = frink_metal::metal_encode_stats().dispatches;
    f();
    frink_metal::metal_encode_stats().dispatches - before
}

#[test]
#[ignore = "needs Apple Metal GPU"]
fn t5_products_on_metal_match_llama_cpps_metal() {
    pin_backend(Backend::Metal);
    let engine = try_load("t5_q8").expect("loads");
    let n = sent(|| {
        assert_engine_matches_golden(&engine, "t5_q8_metal", &GRAPH_PROMPT, &[], TOL);
    });
    // Ten products in each of the two decoder layers, and the head.
    assert!(n >= STEPS as u64 * 21, "{n} dispatches");

    let path = graph_fixture_path("t5encoder_q8");
    let encoder = EmbeddingModel::from_gguf_path(path).expect("loads");
    let n = sent(|| {
        let worst = worst_vs(&encoder.embed(LONG, false).unwrap(), &ENCODER_GOLDEN);
        println!("t5encoder_q8 on Metal: max |delta| {worst:.3e}");
        assert!(worst < TOL, "{worst}");
    });
    assert!(n >= 3 * 6, "{n} dispatches");
}
