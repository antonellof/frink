//! One wide batch of MiniMax-M3 on Metal, held as closely as narrow ones, with
//! the GEMM's half-precision tiles taken out (`frink_metal::tiles_as_f32`)
//! and nothing else changed. `qwen4exp_metal_f32_tiles.rs` says what that
//! proves.
//!
//! A binary of its own: the switch is the process's.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::{greedy_of, median_row, read_golden, worst_rows, STEPS};
use common::{argmax, pin_backend, Backend};
use frink_models::Engine;

/// libllama's tokens and logits, which it made in sevens. The limits are for
/// the worst row and the median one, and twice what its 64 copies with the
/// last bit of every F32 weight moved are off in sevens, fixed before Frink
/// ran on these goldens.
#[test]
#[ignore = "needs Metal"]
fn a_wide_batch_is_as_close_as_a_narrow_one() {
    pin_backend(Backend::Metal);
    frink_metal::tiles_as_f32();
    let mut wrong = Vec::new();
    for (name, worst_limit, median_limit) in [
        ("minimax_m3_wide", 7.3e-3, 3.3e-3),
        ("minimax_m3_wide_q8", 5.2e-3, 2.2e-3),
    ] {
        let engine = common::mla_dsa::load(name).expect("loads");
        assert!(engine.new_state().on_device(), "{name}");
        let g = read_golden(&format!("{name}_metal_long"));
        for batches in [&[230][..], &[227, 3]] {
            let what = format!("{name} in {batches:?}");
            let rows = greedy_of(&what, &engine, &g.prompt, batches, STEPS);
            let median = median_row(&rows, &g.logits, &what);
            let worst = worst_rows(&rows, &g.logits);
            let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
            if tokens != g.tokens || !(worst < worst_limit && median < median_limit) {
                wrong.push(format!("{what}: worst {worst:e}, median {median:e}"));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
