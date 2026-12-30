//! Qwen4's MTP block on Metal beside its target: `qwen4exp_mtp.rs` with
//! both on the device.
//!
//! The kernels are the ones that ship. A batch of the block's is a few
//! rows, but its input projection has a row per stream too and takes the
//! GEMM that rounds to half from nine on, as ggml-metal does, so a drafted
//! token's logit is further from the CPU golden than the target's own.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;
#[path = "common/draft_rounds.rs"]
mod draft_rounds;

use std::sync::Arc;

use common::{graph_fixture_path, pin_backend, Backend, GRAPH_PROMPT};
use draft_rounds::{assert_rounds_are_libllamas, plain_and_drafted, prompts, N_MAX};
use frink_core::kv_store::KvDtype;
use frink_metal::metal_waits_on_this_thread;
use frink_models::speculative::target::VerifySequence;
use frink_models::stream_head::StreamHead;
use frink_models::{Engine, Qwen4expDrafter, Qwen4expEngine, Qwen4expHead, Qwen4expSequence};

/// Held by every test: one counts its thread's waits, and a worker that
/// waits may take up another test's step.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn alone() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

const LAYOUTS: [&str; 2] = ["qwen4exp_mtp", "qwen4exp_merged_mtp"];

fn load(name: &str) -> Qwen4expEngine {
    pin_backend(Backend::Metal);
    let mut engine = common::qwen4exp::load(name, None);
    engine.kv_dtype = KvDtype::F16;
    engine.flash_attn = Default::default();
    assert!(engine.new_state().on_device(), "{name}");
    engine
}

fn drafter(name: &str, target: &Qwen4expEngine) -> Qwen4expDrafter {
    let head = Arc::new(Qwen4expHead::load(graph_fixture_path(name), target).expect(name));
    assert!(head.new_kv().on_device(), "{name}");
    Qwen4expDrafter::new(head, N_MAX, 0.0)
}

#[test]
#[ignore = "needs Metal"]
fn metal_drafts_libllamas_rounds() {
    let _alone = alone();
    for name in LAYOUTS {
        let target = load(name);
        for shown in [false, true] {
            let golden = format!("mtp/{name}");
            assert_rounds_are_libllamas(&golden, &target, drafter(name, &target), 2e-2, shown);
        }
    }
}

#[test]
#[ignore = "needs Metal"]
fn drafting_on_metal_is_greedy_decoding() {
    let _alone = alone();
    for name in LAYOUTS {
        let target = load(name);
        let mut accepted = 0;
        for prompt in prompts() {
            let (plain, drafted, kept) =
                plain_and_drafted(&target, drafter(name, &target), &prompt, 34);
            assert_eq!(drafted, plain, "{name} {prompt:?}");
            accepted += kept;
        }
        assert!(accepted > 0, "{name}: no draft was ever right");
    }
}

/// The device's two recurrences and the convolution's history are put back,
/// and the K/V, the index keys and the hash's tokens cut: the bits of a
/// sequence that never saw the block. One wait for the block, one for the
/// tokens that stay.
#[test]
#[ignore = "needs Metal"]
fn a_block_taken_back_on_metal_leaves_no_trace() {
    let _alone = alone();
    for name in LAYOUTS {
        let target = load(name);
        let block = [9, 8, 7, 6, 5, 4];
        for kept in 0..block.len() {
            let mut undone = Qwen4expSequence::new(&target);
            let mut plain = Qwen4expSequence::new(&target);
            for s in [&mut undone, &mut plain] {
                s.verify(&GRAPH_PROMPT, &[]).unwrap();
            }
            let undone_on_this_worker = || {
                let before = metal_waits_on_this_thread();
                undone.mark();
                undone.verify(&block, &[]).unwrap();
                undone.undo(GRAPH_PROMPT.len() + kept).unwrap();
                metal_waits_on_this_thread() - before
            };
            let waits = frink_core::par::decode_step(None, undone_on_this_worker);
            assert_eq!(waits, 1 + u64::from(kept > 0), "{name} {kept}");
            if kept > 0 {
                plain.verify(&block[..kept], &[]).unwrap();
            }
            for token in [2, 19, 3, 30, 41, 12, 1, 7] {
                let [a, b] = [&mut undone, &mut plain].map(|s| s.verify(&[token], &[]).unwrap());
                assert_eq!(a.logits, b.logits, "{name}, {kept} kept");
            }
        }
    }
}

/// A batch the device fails ends the sequence with that error, wherever in
/// a round it was: verified, or run again.
#[test]
#[ignore = "needs Metal"]
fn a_failed_round_ends_the_sequence() {
    let _alone = alone();
    use std::sync::atomic::Ordering::Relaxed;
    let target = load("qwen4exp_mtp");
    for (failing, at) in [(2, "the block"), (3, "the replay")] {
        let mut s = Qwen4expSequence::new(&target);
        target.fail_batch.store(failing, Relaxed);
        s.verify(&GRAPH_PROMPT, &[]).unwrap();
        s.mark();
        let block = s.verify(&[9, 8, 7], &[]);
        assert_eq!(block.is_err(), failing == 2, "{at}");
        assert!(s.undo(GRAPH_PROMPT.len() + 1).is_err(), "{at}");
        assert!(s.verify(&[1], &[]).is_err(), "{at}");
    }
}
