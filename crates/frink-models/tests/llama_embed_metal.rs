//! `llama-embed` on Metal, both ways through the text, against libllama's
//! own Metal build at the pin with every layer on the GPU
//! (`tools/llama_logits.c --embed`, `LLAMA_LOGITS_NGL=99`). Only a
//! quantized matrix is sent to the device, so the fixture is the Q8_0
//! one, whose products round no activation there as the CPU's do.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;
use common::{graph_fixture_path, pin_backend, worst_vs, Backend};
use frink_models::EmbeddingModel;

/// 9.0e-4 on an M5 Max. libllama's Metal flash attention reads Q in f16,
/// and its answer is 9.2e-4 from its own CPU's for the same weights in
/// F32, frink's 1.3e-4. The CPU's for the Q8_0 file is 0.09 away.
const TOL: f32 = 3e-3;
const TEXT: &str = "l t p u";
const LONG: &str = "a i s i a q m k k m q a i s i a q m k k m q a i s i a q m k k m q a i s i a q m k k m q a i s i a q m k k m q a i s i a q m k k m q a i s i";

const GOLDEN: [f32; 64] = [
    0.6097533,
    0.019196145,
    0.2770649,
    0.8285463,
    -0.5539377,
    0.42744353,
    0.40899867,
    0.21467112,
    -0.77997464,
    -0.32451195,
    -0.36586964,
    -1.1343921,
    0.28841025,
    0.415607,
    -0.17113046,
    -1.052632,
    -0.42601588,
    0.2982085,
    0.9993795,
    -0.9112402,
    -0.1855531,
    -0.5740943,
    -0.7715606,
    0.1627968,
    0.023849918,
    -0.14562765,
    -0.119494386,
    -0.58099765,
    -1.0042514,
    -1.3456839,
    0.36899102,
    -0.1460801,
    -0.40588823,
    -0.03394538,
    -0.3989294,
    -0.4709939,
    -0.79103684,
    0.039446205,
    0.06959229,
    0.4658555,
    1.0002452,
    0.1399958,
    -0.2874229,
    -0.39269498,
    0.119159624,
    0.11878047,
    -0.102347866,
    0.36181378,
    0.78240407,
    -0.012606216,
    -0.5196373,
    -0.42877343,
    0.4075906,
    0.08623544,
    0.15522471,
    -0.23543495,
    0.300579,
    -1.1623204,
    -0.14664312,
    1.0905643,
    -0.18299875,
    0.017348245,
    -0.28448755,
    0.30879605,
];

const LONG_GOLDEN: [f32; 64] = [
    0.18020874,
    -0.565013,
    -0.31584725,
    0.6498573,
    0.1996304,
    0.9679834,
    0.28240585,
    0.3135502,
    -0.043612104,
    0.5091075,
    -0.20137237,
    -1.3005008,
    -0.12174749,
    0.53255,
    0.68341047,
    0.011282172,
    0.12934238,
    0.15806545,
    -0.5697359,
    0.12552762,
    -0.45431343,
    -0.057500593,
    0.3582955,
    -0.0048046075,
    -0.09314636,
    -0.96036434,
    -0.013786443,
    -0.09603869,
    -0.6851678,
    0.11082272,
    0.36181667,
    0.2930873,
    -0.43725184,
    0.30842295,
    0.005929984,
    -0.45178127,
    -0.030966558,
    -0.09649717,
    -0.070751615,
    -0.61032337,
    0.580724,
    0.6114811,
    0.10475753,
    -0.017405495,
    0.3926957,
    0.016778452,
    0.14282088,
    0.56896645,
    -0.08604893,
    -1.0420977,
    -0.26445383,
    0.019530155,
    -0.5200316,
    -0.4190315,
    0.3428194,
    -0.25956482,
    0.77245635,
    -0.27390108,
    -0.42842203,
    1.0075915,
    -0.42527092,
    -0.6323892,
    -0.14687228,
    -0.63275045,
];

#[test]
#[ignore = "needs Apple Metal GPU"]
fn the_pooled_vector_on_metal_is_llama_cpps_metal() {
    // The graph keeps no cache, so the cache's type is not its business.
    std::env::set_var("FRINK_CTK", "q8_0");
    pin_backend(Backend::Metal);
    let model = EmbeddingModel::from_gguf_path(graph_fixture_path("llama_embed_q8")).unwrap();
    for (text, golden) in [(TEXT, &GOLDEN), (LONG, &LONG_GOLDEN)] {
        let before = frink_metal::metal_encode_stats().dispatches;
        let ours = model.embed(text, false).expect("embeds");
        let sent = frink_metal::metal_encode_stats().dispatches - before;
        let worst = worst_vs(&ours, golden);
        println!(
            "{} bytes: {sent} dispatches, max |delta| {worst:.3e}",
            text.len()
        );
        // Three layers of Q, K, V, the attention, the output and the FFN's
        // three matrices.
        assert!(sent >= 3 * 8, "{sent} dispatches");
        assert!(worst < TOL, "{worst}");
    }
}
