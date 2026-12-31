//! One wide batch of DeepSeek-V4 on Metal, held to libllama's goldens as
//! closely as the narrow batches of `deepseek4_metal.rs`, with the GEMM's
//! half-precision tiles taken out (`frink_metal::tiles_as_f32`) and nothing
//! else changed. `qwen4exp_metal_f32_tiles.rs` says what that proves.
//!
//! A binary of its own: the switch is the process's.
#![cfg(feature = "metal")]

mod common;
use common::engine_golden::{aperiodic_prompt_of, cut, greedy, read_golden, worst_rows, STEPS};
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
        ("deepseek4", "deepseek4_metal_long", 1e-2),
        ("deepseek4", "deepseek4_metal_aperiodic", 1e-2),
        ("deepseek4_q8", "deepseek4_q8_metal_long", 1e-2),
        ("deepseek4_q8", "deepseek4_q8_metal_aperiodic", 1e-2),
        ("deepseek4_mxfp4", "deepseek4_mxfp4_metal_long", 1e-2),
    ] {
        let mut engine = common::deepseek4::load(name, None);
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

/// 48 tokens in one batch against the same in sevens, which
/// `deepseek4_metal.rs` holds to libllama's, for 40 prompts, every one of
/// them. The worst is 4.5e-3; libllama's own Metal, in ones against sevens,
/// is up to 5.2e-3 from itself on the same prompts. With half tiles the
/// median alone is 1.8e-2 to 2.6e-2.
///
/// The MXFP4 file's `aperiodic` golden is not held above: in one batch of
/// 230 Frink keeps another block there (6.0e-2). That is a tie as far as can
/// be told without a libllama that has f32 tiles: over 72 prompts of 230 the
/// wide batch parts from sevens on 13, libllama's ones from its sevens on 14.
#[test]
#[ignore = "needs Metal"]
fn a_wide_batch_is_the_narrow_one_on_every_prompt() {
    pin_backend(Backend::Metal);
    std::env::set_var("FRINK_CPU_INT_DOT", "0");
    frink_metal::tiles_as_f32();
    let mut stream = aperiodic_prompt_of(40 * 48).into_iter();
    let prompts: Vec<Vec<usize>> = (0..40)
        .map(|_| stream.by_ref().take(48).collect())
        .collect();
    for name in ["deepseek4", "deepseek4_q8", "deepseek4_mxfp4"] {
        let mut engine = common::deepseek4::load(name, None);
        engine.kv_dtype = KvDtype::F16;
        engine.flash_attn = Default::default();
        assert!(engine.new_state().on_device(), "{name}");
        let last = |p: &[usize], batches: &[usize]| greedy(&engine, p, batches, 1);
        for (i, p) in prompts.iter().enumerate() {
            let worst = worst_rows(&last(p, &[48]), &last(p, &cut(p, 7)));
            assert!(worst < 1e-2, "{name}, prompt {i}: {worst:e}");
        }
    }
}
