//! One wide batch of Xing 4.0 on Metal, held as closely as the narrow
//! batches of `xing4_0_metal.rs`, with the GEMM's half-precision tiles
//! taken out (`frink_metal::tiles_as_f32`) and nothing else changed.
//! `qwen4exp_metal_f32_tiles.rs` says what that proves.
//!
//! A binary of its own: the switch is the process's.
#![cfg(feature = "metal")]

mod common;
use common::engine_golden::{aperiodic_prompt_of, cut, greedy, read_golden, worst_rows, STEPS};
use common::{argmax, pin_backend, Backend};
use frink_models::{Engine, MlaDsaEngine};

/// Under twice what the last bit of every F32 weight moves libllama by
/// (1.1e-2 and 1.9e-2, as in `xing4_0_metal.rs`).
const TOL: f32 = 2e-2;

fn load(name: &str) -> MlaDsaEngine {
    pin_backend(Backend::Metal);
    frink_metal::tiles_as_f32();
    let engine = common::mla_dsa::load(name).expect("loads");
    assert!(engine.new_state().on_device(), "{name}");
    engine
}

/// libllama's tokens and logits, which it made in sevens.
#[test]
#[ignore = "needs Metal"]
fn a_wide_batch_is_as_close_as_a_narrow_one() {
    for name in ["xing4_0", "xing4_0_tied"] {
        let engine = load(name);
        let g = read_golden(&format!("{name}_metal_long"));
        for batches in [&[230][..], &[227, 3]] {
            let rows = greedy(&engine, &g.prompt, batches, STEPS);
            let worst = worst_rows(&rows, &g.logits);
            eprintln!("{name} in {batches:?}: worst |delta logit| {worst:e}");
            let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
            assert_eq!(tokens, g.tokens, "{name} in {batches:?}");
            assert!(worst < TOL, "{name} in {batches:?}: {worst:e}");
        }
    }
}

/// 48 tokens in one batch against the same in sevens, for 40 prompts: the
/// farthest of them and the middle one. On these prompts in sevens libllama
/// itself moves by up to 1.7e-2 and 2.6e-2, and in the middle by 2.3e-3 and
/// 4.3e-3, when the last bit of every F32 weight does (64 copies). The Q8_0
/// file has 4.5e-3 in the middle and at most 2.4e-2 for 35 of its 64; the
/// others move one prompt by 1.5, which the limit does not follow.
#[test]
#[ignore = "needs Metal"]
fn a_wide_batch_is_the_narrow_one_on_every_prompt() {
    let mut stream = aperiodic_prompt_of(40 * 48).into_iter();
    let prompts: Vec<Vec<usize>> = (0..40)
        .map(|_| stream.by_ref().take(48).collect())
        .collect();
    for (name, tol) in [
        ("xing4_0", TOL),
        ("xing4_0_tied", TOL),
        ("xing4_0_q8", 2e-2),
    ] {
        let engine = load(name);
        let last = |p: &[usize], batches: &[usize]| greedy(&engine, p, batches, 1);
        let mut off: Vec<f32> = prompts
            .iter()
            .map(|p| worst_rows(&last(p, &[48]), &last(p, &cut(p, 7))))
            .collect();
        off.sort_by(f32::total_cmp);
        eprintln!("{name}: median {:e}, worst {:e}", off[20], off[39]);
        assert!(off[39] < tol && off[20] < 5e-3, "{name}: {off:?}");
    }
}
