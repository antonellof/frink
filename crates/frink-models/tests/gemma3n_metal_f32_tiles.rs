//! One wide batch of Gemma 3n on Metal, held as closely as narrow ones, with
//! the GEMM's half-precision tiles taken out (`frink_metal::tiles_as_f32`)
//! and nothing else changed. `qwen4exp_metal_f32_tiles.rs` says what that
//! proves.
//!
//! A binary of its own: the switch is the process's.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::{greedy_of, median_row, read_golden, worst_rows, STEPS};
use common::{argmax, graph_fixture_path, pin_backend, Backend};
use frink_gguf::GgufFile;
use frink_models::gemma4_gguf_loader::load_gemma4_engine;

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
        ("gemma3n_wide", 2.4e-4, 4.7e-5),
        ("gemma3n_wide_q8", 2.0e-3, 8.8e-4),
    ] {
        let file = GgufFile::open(graph_fixture_path(name)).expect("fixture opens");
        let engine = load_gemma4_engine(&file).expect("fixture loads");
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
