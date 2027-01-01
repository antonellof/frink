//! One wide batch of Xing 4.0 on Metal, held as closely as the narrow
//! batches of `xing4_0_metal.rs`, with the GEMM's half-precision tiles
//! taken out (`frink_metal::tiles_as_f32`) and nothing else changed.
//! `qwen4exp_metal_f32_tiles.rs` says what that proves.
//!
//! A binary of its own: the switch is the process's.
#![cfg(feature = "metal")]

mod common;
use common::engine_golden::{greedy, read_golden, wide_against_sevens, worst_rows, STEPS};
use common::{argmax, pin_backend, Backend};
use frink_models::{Engine, MlaDsaEngine};

fn load(name: &str) -> MlaDsaEngine {
    pin_backend(Backend::Metal);
    frink_metal::tiles_as_f32();
    let engine = common::mla_dsa::load(name).expect("loads");
    assert!(engine.new_state().on_device(), "{name}");
    engine
}

/// libllama's tokens and logits, which it made in sevens. The limits are
/// `xing4_0_metal.rs`'s for the same goldens.
#[test]
#[ignore = "needs Metal"]
fn a_wide_batch_is_as_close_as_a_narrow_one() {
    for (name, tol) in [("xing4_0", 2.2e-2), ("xing4_0_tied", 3.8e-2)] {
        let engine = load(name);
        let g = read_golden(&format!("{name}_metal_long"));
        for batches in [&[230][..], &[227, 3]] {
            let rows = greedy(&engine, &g.prompt, batches, STEPS);
            let worst = worst_rows(&rows, &g.logits);
            eprintln!("{name} in {batches:?}: worst |delta logit| {worst:e}");
            let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
            assert_eq!(tokens, g.tokens, "{name} in {batches:?}");
            assert!(worst < tol, "{name} in {batches:?}: {worst:e}");
        }
    }
}

/// 48 tokens in one batch against the same in sevens, for 40 prompts: every
/// one within the limit that libllama's own spread gives it, and the middle
/// one. In the middle libllama itself moves, in sevens, by 2.3e-3, 4.3e-3 and
/// 4.5e-3 when the last bit of every F32 weight does (64 copies).
#[test]
#[ignore = "needs Metal"]
fn a_wide_batch_is_the_narrow_one_on_every_prompt() {
    let mut missed = Vec::new();
    for name in ["xing4_0", "xing4_0_tied", "xing4_0_q8"] {
        let (mut off, over) = wide_against_sevens(&load(name), name);
        missed.extend(over);
        off.sort_by(f32::total_cmp);
        if off[20].is_nan() || off[20] >= 5e-3 {
            missed.push(format!("{name}, median: {:e}", off[20]));
        }
    }
    assert!(missed.is_empty(), "{missed:#?}");
}
