//! Hy4 Flash with Engram on Metal: what its table holds is added in the
//! batch's own command buffer, so a batch is still one submission.
//!
//! A binary of its own, holding one test: it counts the command buffers of
//! the process. The count of one thread is not enough here. The table's rows
//! are read in parallel, and a thread that waits for them may take up
//! another test's step, with that step's wait.
#![cfg(feature = "metal")]

mod common;

use common::{pin_backend, Backend};
use frink_metal::metal_waits;
use frink_models::Engine;

#[test]
#[ignore = "needs Metal"]
fn a_batch_with_engram_is_one_submission() {
    pin_backend(Backend::Metal);
    for name in ["hy_v4_flash_engram", "hy_v4_flash_engram_q8"] {
        let engine = common::mla_dsa::load(name).expect("loads");
        let mut state = engine.new_state();
        assert!(state.on_device(), "{name}");
        let prompt: Vec<usize> = (0..600).map(|i| 3 + (i * 7919 + 13) % 45).collect();
        let waits = |f: &mut dyn FnMut()| {
            let before = metal_waits();
            f();
            metal_waits() - before
        };
        let short = waits(&mut || drop(engine.prefill(&prompt[..40], 0, &mut state)));
        let token = waits(&mut || drop(engine.forward_token(3, 40, &mut state)));
        // Past one ubatch, so two.
        let past = waits(&mut || drop(engine.prefill(&prompt, 41, &mut state)));
        assert_eq!([short, token, past], [1, 1, 2], "{name}");
    }
}
