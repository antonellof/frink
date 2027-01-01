//! GroveMoE on Metal: both expert banks run there, the second by the same
//! launches as the first (`crate::chunk_experts`): the packed planes for
//! a prompt, the top-k launch for a token. The CPU routes and adds the
//! two sums. The launches that route on the device have one bank, so none
//! of them takes the model.
//!
//! The packed planes need a quantized bank, so the fixture is the Q8_0
//! one, and the golden is libllama's own Metal build at the pin, `-ngl 99`:
//! the CPU's Q8_0 product rounds the activations to Q8_0 and Metal's does
//! not. Flash attention is on auto there, which turns it off for heads this
//! narrow: libllama computes the attention on the GPU as plain products and a
//! softmax, where Frink runs the flash form (#1217). `tests/decode_step_graphs.rs` runs the F32 file on Metal.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;
use common::engine_golden::{greedy, metal_limit, read_golden, STEPS};
use common::metal_cases::{hold_to_libllamas_metal, whole, MetalCase};
use common::{argmax, load_graph_fixture, pin_backend, worst_vs, Backend};
use frink_models::Decoder;

/// 8.3e-5 on an M5 Max. Twice libllama's own spread is 3.0e-3, which is the
/// limit if another GPU needs more (`docs/plans/mla-dsa.md`, "Limits on
/// auto"). libllama with an F32 cache, which neither keeps by
/// default, is 9e-3 away.
const TOL: f32 = 1e-3;
/// Dispatches a layer and token at least. Without the top-k launch the
/// second bank's products go out one by one, and it is 36.
const PER_LAYER: u64 = 39;

#[test]
#[ignore = "needs Apple Metal GPU"]
fn both_banks_on_metal_match_llama_cpps_metal() {
    let _alone = common::alone();
    pin_backend(Backend::Metal);
    let d = load_graph_fixture("grovemoe_q8");
    let want = read_golden("grovemoe_q8_metal");
    // The rows, and the dispatches of the 31 tokens after the prompt.
    let run = |d: &Decoder| {
        let sent = || frink_metal::metal_encode_stats().dispatches;
        let start = sent();
        greedy(d, &want.prompt, &[want.prompt.len()], 1);
        let prompt = sent() - start;
        let rows = greedy(d, &want.prompt, &[want.prompt.len()], STEPS);
        (rows, sent() - start - 2 * prompt)
    };
    let (rows, tokens) = run(&d);
    let chosen: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
    assert_eq!(chosen, want.tokens);
    let worst = rows
        .iter()
        .zip(&want.logits)
        .map(|(a, b)| worst_vs(a, b))
        .fold(0.0, f32::max);
    println!("grovemoe_q8 on Metal: max |delta| over {STEPS} steps {worst:.3e}");
    assert!(worst < TOL, "{worst}");

    let steps = ((STEPS - 1) * d.layers.len()) as u64;
    println!(
        "{tokens} dispatches, {:.1} a layer and token",
        tokens as f32 / steps as f32
    );
    assert!(tokens >= steps * PER_LAYER, "{tokens} dispatches");
}

/// Past 8 rows ggml-metal multiplies a prompt in its GEMM, which the six tokens
/// above do not reach (#1201). It stops at 31: from 32 rows libllama aborts on
/// this file, since ggml-metal has no batched routed product for 3 experts a token.
///
/// libllama alone chose each prompt: the first seed of `aperiodic_prompt` on
/// which the 64 copies of the file's F32 twin keep every token and which
/// passes `tools/oracle/choice_margin.py`: every expert taken leads by at least
/// twice what its scores move between tensor units on and off. No seed up to
/// 64 held at all three lengths, so each has its own: 2, 4 and 7. Without the
/// second condition a prompt can be a near tie in the router, which the copies
/// do not show: that is what the 20 tokens of #1201 were.
///
/// Sabotage: feed the prompt a token at a time; red at all three lengths.
const LONGER: [MetalCase; 3] = [
    MetalCase {
        file: "grovemoe_q8",
        tokens: 12,
        prompt_row: [7.7e-3, 1.2e-2],
        worst_row: [3.1e-2, 2.8e-2],
        median_row: [3.4e-3, 3.1e-3],
    },
    MetalCase {
        file: "grovemoe_q8",
        tokens: 20,
        prompt_row: [2.3e-2, 1.3e-2],
        worst_row: [2.3e-2, 1.3e-2],
        median_row: [2.9e-3, 3.7e-3],
    },
    MetalCase {
        file: "grovemoe_q8",
        tokens: 31,
        prompt_row: [1.5e-2, 1.3e-2],
        worst_row: [1.7e-2, 1.3e-2],
        median_row: [3.0e-3, 2.4e-3],
    },
];

/// llama.cpp's tokens, and its logits within its own spread.
#[test]
#[ignore = "needs Apple Metal GPU"]
fn a_longer_prompt_is_llama_cpps_own_metal() {
    let _alone = common::alone();
    pin_backend(Backend::Metal);
    hold_to_libllamas_metal(&LONGER, load_graph_fixture, metal_limit, whole);
}
