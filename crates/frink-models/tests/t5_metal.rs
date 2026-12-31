//! `t5` and `t5encoder` on Metal against libllama's own Metal build at the
//! pin, `-ngl 99`: the matrix products go to the device one at a time, and
//! the attentions, the norms and the activations between them stay on the
//! CPU. The Q8_0 files are here (an F32 one is in `encoder_plain_metal.rs`),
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

/// Without the M5's tensor units (`GGML_METAL_TENSOR_DISABLE=1`).
const ENCODER_SIMD_GOLDEN: [f32; 64] = [
    -0.92403054,
    0.19192322,
    -0.90674084,
    0.50561064,
    -0.18446258,
    0.081879005,
    0.092060015,
    -0.47635633,
    -0.0761969,
    -0.09175623,
    -0.005724333,
    -0.821631,
    0.51497406,
    -0.03607817,
    0.64114094,
    0.054570176,
    -0.79683346,
    1.2375554,
    1.0986952,
    -0.19758724,
    -0.40998337,
    -1.5452794,
    -0.020154102,
    0.38352758,
    -0.49207118,
    -0.43394157,
    -0.3458721,
    0.44750303,
    0.09033218,
    0.053479224,
    -0.043079004,
    -0.7355939,
    -0.23752086,
    -0.44862747,
    0.46004465,
    -0.4183519,
    -0.16292018,
    -0.84583956,
    0.2591383,
    0.07432531,
    0.49746948,
    0.2258638,
    -0.017753635,
    0.25775486,
    0.34126574,
    -0.6405736,
    0.5137778,
    -0.95857096,
    0.14853889,
    -0.6039634,
    -0.60878134,
    -0.0021573163,
    -1.4329692,
    -0.02347286,
    1.9629108,
    -0.9943934,
    0.28648302,
    -0.3873013,
    -0.29881525,
    0.96684647,
    -0.2032857,
    -0.35856068,
    0.3056102,
    0.0813487,
];

const TOL: f32 = 1e-3;
/// Past eight rows both sides multiply in f16 (`kernel_mul_mm<half, half>`
/// upstream): exact products are 3.0e-3 from this golden, frink's 1.4e-3.
const BATCH_TOL: f32 = 3e-3;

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
    // Six in each of the encoder's three layers, K and V of the memory in the
    // decoder's two, then per token eight in each of those and the head.
    assert_eq!(n, 3 * 6 + 2 * 2 + STEPS as u64 * (2 * 8 + 1));

    let path = graph_fixture_path("t5encoder_q8");
    let encoder = EmbeddingModel::from_gguf_path(path).expect("loads");
    let n = sent(|| {
        let golden = if frink_metal::gemm_on_tensor_units() {
            &ENCODER_GOLDEN
        } else {
            &ENCODER_SIMD_GOLDEN
        };
        let worst = worst_vs(&encoder.embed(LONG, false).unwrap(), golden);
        println!("t5encoder_q8 on Metal: max |delta| {worst:.3e}");
        assert!(worst < BATCH_TOL, "{worst}");
    });
    assert_eq!(n, 3 * 6);
}
