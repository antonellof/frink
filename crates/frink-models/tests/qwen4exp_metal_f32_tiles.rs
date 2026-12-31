//! One wide batch of Qwen4 on Metal, held to libllama's goldens as closely
//! as the narrow batches of `qwen4exp_metal.rs`.
//!
//! What sets a wide batch apart there is the GEMM's rounding: tiles staged
//! as half, and on the M5's tensor units `matmul2d`'s relaxed precision,
//! both llama.cpp's. It moves two blocks' scores past each other, and the
//! layer attends to another block. `frink_metal::tiles_as_f32` takes both
//! out and changes nothing else: the blocks chosen, the pooled keys, the
//! convolution over its own batch, the id-GEMM's slots and the crop to the
//! last row are the ones a prompt runs.
//!
//! A binary of its own: the switch is the process's.
#![cfg(feature = "metal")]

mod common;
use common::argmax;
use common::engine_golden::{greedy, read_golden, worst_rows, STEPS};

/// llama.cpp's tokens and its logits, for 230 tokens in one batch and in
/// two that part inside a block.
#[test]
#[ignore = "needs Metal"]
fn a_wide_batch_is_as_close_as_a_narrow_one() {
    frink_metal::tiles_as_f32();
    for (name, golden) in [
        ("qwen4exp", "qwen4exp_metal_long"),
        ("qwen4exp_merged", "qwen4exp_merged_metal_long"),
        ("qwen4exp_dense", "qwen4exp_dense_metal_long"),
        ("qwen4exp_q8", "qwen4exp_q8_metal_long"),
    ] {
        let engine = common::qwen4exp::load_on_metal(name);
        let g = read_golden(golden);
        for batches in [&[230][..], &[227, 3]] {
            let rows = greedy(&engine, &g.prompt, batches, STEPS);
            let worst = worst_rows(&rows, &g.logits);
            eprintln!("{golden} in {batches:?}: worst |delta logit| {worst:e}");
            let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
            assert_eq!(tokens, g.tokens, "{golden} in {batches:?}");
            assert!(worst < 1e-2, "{golden} in {batches:?}: {worst:e}");
        }
    }
}

/// Whole images, in the batches a prompt runs.
#[test]
#[ignore = "needs Metal"]
fn a_whole_image_is_as_close_as_a_cut_one() {
    frink_metal::tiles_as_f32();
    common::mtmd_qwen4exp::hold(usize::MAX, 2e-2, common::qwen4exp::load_on_metal);
}
