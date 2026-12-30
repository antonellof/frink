//! MiniCPM3 on Metal: the MLA engine's matrix products go to the device
//! one at a time and everything between them (the latent attention, the
//! norms, the rotation, the cache) stays on the CPU. Only a quantized
//! matrix is sent, so the fixture is the Q8_0 one, and the golden is
//! libllama's own Metal build at the pin, `-ngl 99`: the CPU's Q8_0
//! product rounds the activations to Q8_0 and Metal's does not, so the
//! CPU's answer to that file is another one.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;
use common::engine_golden::{greedy, read_golden, STEPS};
use common::{argmax, mla, pin_backend, worst_vs, Backend};

/// 2.5e-5 on an M5 Max. libllama's CPU answer to the same file is 0.07
/// away.
const TOL: f32 = 1e-3;

#[test]
#[ignore = "needs Apple Metal GPU"]
fn minicpm3_products_on_metal_match_llama_cpps_metal() {
    pin_backend(Backend::Metal);
    let engine = mla::load("minicpm3_q8").expect("loads");
    let want = read_golden("minicpm3_q8_metal");
    let before = frink_metal::metal_encode_stats().dispatches;
    let rows = greedy(&engine, &want.prompt, &[want.prompt.len()], STEPS);
    let sent = frink_metal::metal_encode_stats().dispatches - before;
    // Per position and layer: Q down and up, KV down and up, the output
    // and the three FFN matrices; then the head.
    let positions = (want.prompt.len() + STEPS - 1) as u64;
    assert!(sent >= positions * (3 * 8), "{sent} dispatches");
    let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
    assert_eq!(tokens, want.tokens);
    let worst = rows
        .iter()
        .zip(&want.logits)
        .map(|(a, b)| worst_vs(a, b))
        .fold(0.0, f32::max);
    println!("minicpm3_q8 on Metal: max |delta| over {STEPS} steps {worst:.3e}");
    assert!(worst < TOL, "{worst}");
}
