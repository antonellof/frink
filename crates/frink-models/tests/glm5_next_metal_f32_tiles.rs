//! One wide batch of GLM-5.3-Flash on Metal, held to libllama's goldens as
//! closely as the narrow batches of `glm5_next_metal.rs`, with the GEMM's
//! half-precision tiles taken out (`frink_metal::tiles_as_f32`) and nothing
//! else changed. `qwen4exp_metal_f32_tiles.rs` says what that proves.
//!
//! A binary of its own: the switch is the process's.
#![cfg(feature = "metal")]

mod common;
use common::engine_golden::{greedy, read_golden, worst_rows, STEPS};
use common::{argmax, pin_backend, Backend};
use frink_core::kv_store::KvDtype;
use frink_models::Engine;

/// llama.cpp's tokens and its logits, for 230 tokens in one batch and in
/// two that part inside a block.
#[test]
#[ignore = "needs Metal"]
fn a_wide_batch_is_as_close_as_a_narrow_one() {
    pin_backend(Backend::Metal);
    std::env::set_var("FRINK_CPU_INT_DOT", "0");
    frink_metal::tiles_as_f32();
    for (name, golden, tol) in [
        ("glm5_next", "glm5_next_long", 1e-2),
        ("glm5_next_open", "glm5_next_open_long", 1e-2),
        ("glm5_next_dense", "glm5_next_dense_long", 1e-2),
        // Its golden is cut in sevens, and libllama's own Metal answers that
        // prompt cut in ones 1.1e-2 away: the narrow batches' line.
        ("glm5_next_q8", "glm5_next_q8_metal_long", 2e-2),
    ] {
        let mut engine = common::glm5_next::load(name, None);
        engine.kv_dtype = KvDtype::F16;
        engine.flash_attn = Default::default();
        assert!(engine.new_state().on_device(), "{name}");
        let g = read_golden(golden);
        for batches in [&[230][..], &[227, 3]] {
            let rows = greedy(&engine, &g.prompt, batches, STEPS);
            let worst = worst_rows(&rows, &g.logits);
            eprintln!("{golden} in {batches:?}: worst |delta logit| {worst:e}");
            let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
            assert_eq!(tokens, g.tokens, "{golden} in {batches:?}");
            assert!(worst < tol, "{golden} in {batches:?}: {worst:e}");
        }
    }
}
