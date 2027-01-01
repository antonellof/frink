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
use common::engine_golden::{greedy, metal_limit, read_golden, STEPS};
use common::metal_cases::{hold_to_libllamas_metal, whole, MetalCase};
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

/// Past 8 rows ggml-metal multiplies a prompt in its GEMM, and from 32 the
/// experts too, which the six tokens above do not reach (#1201). The seed is
/// 5, the first by the rule in `tests/grovemoe_metal.rs`, here at all three
/// lengths together.
///
/// Two batches of 20 are another answer than one of 40 in libllama, by 4.4e-3,
/// so the prompt is only fed whole.
///
/// Sabotage: feed the prompt a token at a time; red at 40 tokens. At 12 and 20
/// that is within libllama's own spread, so those two do not tell.
const LONGER: [MetalCase; 3] = [
    MetalCase {
        file: "qwen3vlmoe_q8",
        tokens: 12,
        prompt_row: [6.0e-4, 6.0e-4],
        worst_row: [1.2e-3, 1.2e-3],
        median_row: [4.5e-4, 4.5e-4],
    },
    MetalCase {
        file: "qwen3vlmoe_q8",
        tokens: 20,
        prompt_row: [5.3e-3, 5.3e-3],
        worst_row: [7.8e-3, 5.7e-3],
        median_row: [5.1e-3, 4.4e-3],
    },
    MetalCase {
        file: "qwen3vlmoe_q8",
        tokens: 40,
        prompt_row: [6.6e-3, 8.5e-3],
        worst_row: [6.7e-3, 8.5e-3],
        median_row: [4.3e-3, 5.6e-3],
    },
];

/// llama.cpp's tokens, and its logits within its own spread.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn a_longer_prompt_is_llama_cpps_own_metal() {
    pin_backend(Backend::Metal);
    hold_to_libllamas_metal(&LONGER, load_graph_fixture, metal_limit, whole);
}
