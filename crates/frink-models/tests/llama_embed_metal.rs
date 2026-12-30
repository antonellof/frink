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
const LONG: &str = "a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a m i k s k i m a q q a";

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
    0.037021708,
    -0.6264431,
    -0.09951175,
    0.7070571,
    0.024960246,
    0.8143719,
    0.17566629,
    0.6218714,
    -0.10775372,
    0.7613414,
    -0.31163597,
    -1.0700788,
    -0.39041308,
    0.77551454,
    0.6227911,
    -0.3202873,
    -0.0062961057,
    0.08155449,
    -0.4579213,
    0.093329795,
    -0.39915317,
    0.3840279,
    0.33595926,
    0.13182569,
    -0.1169094,
    -0.3770005,
    -0.10313239,
    0.096498236,
    -0.326423,
    -0.045458287,
    0.15300077,
    0.5288621,
    -0.3453596,
    0.23515159,
    -0.065232344,
    -0.5902507,
    0.059967138,
    -0.03749864,
    0.009594694,
    -0.3325054,
    0.49895495,
    0.614518,
    0.09383829,
    -0.23813826,
    0.59095067,
    -0.107671306,
    -0.0709442,
    0.36010087,
    0.24274917,
    -1.184902,
    -0.11403534,
    -0.015991122,
    -0.6743649,
    -0.30145594,
    0.42094707,
    -0.2326944,
    1.0722798,
    -0.38654375,
    -0.34522724,
    0.8272321,
    -0.16777837,
    -0.8039123,
    -0.3489163,
    -1.0190582,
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
