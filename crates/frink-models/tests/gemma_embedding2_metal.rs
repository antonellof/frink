//! `gemma-embedding2` on Metal against libllama's own Metal build at the pin with
//! every layer on the GPU (`tools/llama_logits.c --embed`,
//! `LLAMA_LOGITS_NGL=99`). Only a quantized matrix is sent to the device,
//! so the fixture is the Q8_0 one.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;
use common::{graph_fixture_path, pin_backend, worst_vs, Backend};
use frink_models::EmbeddingModel;

const TOL: f32 = 3e-3;
const TEXT: &str = "l t p u a k m b";
/// 81 letters: ggml's flash attention runs tiled from 64 rows.
const LONG: &str = "a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a";

const GOLDEN: [f32; 32] = [
    0.40379956,
    -1.7296622,
    1.5239903,
    0.8795201,
    -1.0238008,
    0.6308125,
    -0.4085776,
    0.14604543,
    0.8202976,
    -0.45607358,
    0.9208172,
    -0.4933688,
    0.99398315,
    -0.119338326,
    -0.6171034,
    0.1699314,
    -0.043294415,
    -0.9773523,
    0.21183239,
    -0.96870625,
    -0.494407,
    0.58777297,
    -0.32880473,
    -0.96837217,
    2.1020658,
    -0.086732216,
    -1.2804073,
    -0.6537136,
    -0.531831,
    -0.15243313,
    0.82114106,
    -0.21881823,
];

const LONG_GOLDEN: [f32; 32] = [
    0.1558454,
    -1.10934,
    -1.1055946,
    -0.07688082,
    -0.64940894,
    1.8430198,
    -1.7882924,
    -0.33185965,
    2.5644252,
    -1.2168018,
    -1.582092,
    0.109502435,
    -0.31505537,
    -2.046112,
    -0.8639328,
    0.66188705,
    -0.3628325,
    -0.7925324,
    -2.1146586,
    -0.45364863,
    1.813096,
    -0.24476913,
    1.0485789,
    -0.043838456,
    1.3726104,
    0.14869194,
    -0.2530989,
    -1.5708951,
    -1.2830509,
    0.02982954,
    0.5165907,
    1.4395707,
];

#[test]
#[ignore = "needs Apple Metal GPU"]
fn the_pooled_vector_on_metal_is_llama_cpps_metal() {
    pin_backend(Backend::Metal);
    let model = EmbeddingModel::from_gguf_path(graph_fixture_path("gemma_embedding2_q8")).unwrap();
    for (text, golden) in [(TEXT, &GOLDEN), (LONG, &LONG_GOLDEN)] {
        let before = frink_metal::metal_encode_stats().dispatches;
        let ours = model.embed(text, false).expect("embeds");
        let sent = frink_metal::metal_encode_stats().dispatches - before;
        let worst = worst_vs(&ours, golden);
        println!(
            "{} bytes: {sent} dispatches, max |delta| {worst:.3e}",
            text.len()
        );
        assert!(sent >= 4 * 9 + 2, "{sent} dispatches");
        assert!(worst < TOL, "{worst}");
    }
}
