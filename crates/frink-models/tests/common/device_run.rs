//! What holds for every engine that runs whole on the device, one command
//! buffer a batch and a state of its own a sequence.

use std::sync::atomic::AtomicUsize;
use std::sync::atomic::Ordering::Relaxed;

use frink_metal::metal_waits_on_this_thread;
use frink_models::Engine;

use super::engine_golden::aperiodic_prompt_of;

/// One command buffer and one wait a batch, whatever its width, and a
/// prompt past one ubatch is cut by [`Engine::prefill`] itself.
pub fn a_batch_is_one_submission<E: Engine>(name: &str, engine: &E)
where
    E::State: Send,
{
    let prompt = aperiodic_prompt_of(600);
    // The engine's steps run on a worker, and stay on it when they are
    // called from one.
    let waits = |f: &mut (dyn FnMut() + Send)| {
        frink_core::par::decode_step(None, || {
            let before = metal_waits_on_this_thread();
            f();
            metal_waits_on_this_thread() - before
        })
    };
    for (rows, want) in [(1, 1), (2, 1), (12, 1), (40, 1), (512, 1), (600, 2)] {
        let mut state = engine.new_state();
        let n = waits(&mut || drop(engine.prefill(&prompt[..rows], 0, &mut state)));
        assert_eq!(n, want, "{name}: {rows} rows");
        let n = waits(&mut || drop(engine.forward_token(3, rows, &mut state)));
        assert_eq!(n, 1, "{name}: a token after {rows}");
    }
}

/// Sequences share the engine and nothing else: two fed in turns answer to
/// the bit as each does alone, and so does one started after another was
/// dropped half way.
pub fn sequences_do_not_meet<E: Engine>(name: &str, engine: &E) {
    let tokens = aperiodic_prompt_of(80);
    let feeds = [(&tokens[..50], 20), (&tokens[30..], 12)];
    let step = |(tokens, cut): (&[usize], usize), i: usize, state: &mut _| match i {
        0 => engine.prefill(&tokens[..cut], 0, state),
        i => engine.forward_token(tokens[cut + i - 1], cut + i - 1, state),
    };
    let alone: [Vec<Vec<f32>>; 2] = feeds.map(|feed| {
        let mut state = engine.new_state();
        (0..30).map(|i| step(feed, i, &mut state)).collect()
    });
    let mut states = [engine.new_state(), engine.new_state()];
    let mut turns: [Vec<Vec<f32>>; 2] = Default::default();
    for i in 0..30 {
        for ((feed, state), rows) in feeds.into_iter().zip(&mut states).zip(&mut turns) {
            rows.push(step(feed, i, state));
        }
    }
    assert!(turns == alone, "{name}: in turns");
    let mut dropped = engine.new_state();
    engine.prefill(&tokens, 0, &mut dropped);
    drop(dropped);
    let mut state = engine.new_state();
    let after: Vec<_> = (0..30).map(|i| step(feeds[0], i, &mut state)).collect();
    assert!(after == alone[0], "{name}: after another");
}

/// A batch the device did not finish ends its own sequence, by name, and
/// no other. `fail_batch` is the engine's own.
pub fn a_failed_batch_ends_its_own_sequence<E: Engine>(engine: &E, fail_batch: &AtomicUsize) {
    let prompt = aperiodic_prompt_of(20);
    let (mut failed, mut other) = (engine.new_state(), engine.new_state());
    engine.prefill(&prompt, 0, &mut failed);
    engine.prefill(&prompt, 0, &mut other);
    fail_batch.store(1, Relaxed);
    assert!(engine.forward_token(3, 20, &mut failed).is_empty());
    let why = engine.failure(&failed).expect("named").to_string();
    assert!(why.contains("a test said so"), "{why}");
    assert!(engine.prefill(&[4, 5], 21, &mut failed).is_empty());
    assert!(engine.failure(&other).is_none());
    let row = engine.forward_token(3, 20, &mut other);
    let mut fresh = engine.new_state();
    engine.prefill(&prompt, 0, &mut fresh);
    assert!(!row.is_empty() && row == engine.forward_token(3, 20, &mut fresh));
}
