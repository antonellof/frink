//! Qwen3-VL's routed text tower on Metal, in Q8_0 so the packed expert
//! planes take it, against libllama's own Metal build at the pin, `-ngl
//! 99`: the CPU's Q8_0 product rounds the activations to Q8_0 and Metal's
//! does not. `tests/decode_step_graphs.rs` runs the F32 files on Metal,
//! and `tests/mtmd_decode_graphs.rs` and `tests/metal_image_stack.rs` the
//! image rows.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;
use common::engine_golden::{greedy, read_golden, STEPS};
use common::{argmax, load_graph_fixture, pin_backend, worst_vs, Backend};

const TOL: f32 = 1e-3;

#[test]
#[ignore = "needs Apple Metal GPU"]
fn qwen3vlmoe_on_metal_matches_llama_cpps_metal() {
    pin_backend(Backend::Metal);
    let d = load_graph_fixture("qwen3vlmoe_q8");
    assert_eq!(d.placement_notice(), None);
    let want = read_golden("qwen3vlmoe_q8_metal");
    let rows = greedy(&d, &want.prompt, &[want.prompt.len()], STEPS);
    let chosen: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
    assert_eq!(chosen, want.tokens);
    let worst = rows
        .iter()
        .zip(&want.logits)
        .map(|(a, b)| worst_vs(a, b))
        .fold(0.0, f32::max);
    println!("qwen3vlmoe_q8 on Metal: max |delta| over {STEPS} steps {worst:.3e}");
    assert!(worst < TOL, "{worst}");
}
