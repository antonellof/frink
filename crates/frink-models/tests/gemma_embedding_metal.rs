//! `gemma-embedding` on Metal against libllama's own Metal build at the pin with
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

const GOLDEN: [f32; 64] = [
    -0.9640615,
    0.5438481,
    0.5469062,
    -0.15376247,
    -0.10391225,
    -0.38503206,
    -1.0662247,
    -0.14358759,
    0.23953624,
    0.24487193,
    -0.13884643,
    0.81106025,
    0.6677313,
    -0.08882813,
    -0.07407483,
    -0.5972547,
    1.0332518,
    0.4546249,
    -0.15585832,
    -0.21807005,
    0.35646003,
    0.077781945,
    -0.2811445,
    0.23081367,
    0.16591509,
    0.6045363,
    0.6926681,
    0.44050026,
    -0.5761865,
    0.45666656,
    0.44670883,
    0.053498685,
    -0.14780705,
    0.28188592,
    -0.119554564,
    -0.16810814,
    0.090855956,
    -0.0753737,
    -0.5188332,
    0.6037725,
    0.3312483,
    0.26509443,
    0.7132369,
    -0.60330373,
    -0.30915338,
    1.0571359,
    -0.30213147,
    1.1662891,
    -0.65283775,
    -0.12513426,
    1.1168147,
    -0.22492854,
    0.07486308,
    -0.4422085,
    0.109267294,
    -0.024737775,
    -0.1303952,
    0.05193219,
    0.37302023,
    0.24706535,
    -0.77580374,
    -0.23171793,
    -0.029663239,
    0.4123873,
];

const LONG_GOLDEN: [f32; 64] = [
    -0.13327888,
    0.08878349,
    -0.9048815,
    0.24835396,
    -0.19049281,
    0.14313963,
    -0.26271272,
    0.53987867,
    -0.061519343,
    -0.41942018,
    -0.37920684,
    0.86200124,
    0.37515053,
    0.46465752,
    -0.83287364,
    0.0029305462,
    -0.014124853,
    -0.09552048,
    -0.0921451,
    -0.15207045,
    -0.07269705,
    0.3236816,
    0.9190873,
    -0.12565286,
    -0.47612235,
    -1.2925723,
    0.5588077,
    0.81785196,
    0.33095288,
    -0.59176296,
    -0.30043894,
    0.07602068,
    0.7634213,
    -0.08846206,
    -0.4343794,
    -0.5005589,
    -0.8037391,
    0.1973309,
    -0.24049735,
    -0.08983714,
    -0.43035343,
    1.4349709,
    0.27046397,
    -0.014190383,
    -0.55292314,
    -0.122414805,
    0.9733596,
    -0.20210369,
    0.3657337,
    0.8326936,
    0.63811046,
    0.4247178,
    -0.65166914,
    -0.22146481,
    -0.054170948,
    -0.37117946,
    -0.19291168,
    -0.035194498,
    1.0806282,
    -0.24498563,
    0.9902401,
    0.6095564,
    0.86679995,
    -0.09657707,
];

#[test]
#[ignore = "needs Apple Metal GPU"]
fn the_pooled_vector_on_metal_is_llama_cpps_metal() {
    pin_backend(Backend::Metal);
    let model = EmbeddingModel::from_gguf_path(graph_fixture_path("gemma_embedding_q8")).unwrap();
    for (text, golden) in [(TEXT, &GOLDEN), (LONG, &LONG_GOLDEN)] {
        let before = frink_metal::metal_encode_stats().dispatches;
        let ours = model.embed(text, false).expect("embeds");
        let sent = frink_metal::metal_encode_stats().dispatches - before;
        let worst = worst_vs(&ours, golden);
        println!(
            "{} bytes: {sent} dispatches, max |delta| {worst:.3e}",
            text.len()
        );
        assert!(sent >= 6 * 8, "{sent} dispatches");
        assert!(worst < TOL, "{worst}");
    }
}
