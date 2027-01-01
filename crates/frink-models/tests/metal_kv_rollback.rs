//! A sequence whose rows are on the Metal device is cut back on both
//! sides, or refuses by name (#1163, ADR 0002).
//!
//! A fused prefill leaves the host's rows zeros and a fused decode step
//! does not count its row there. `KvCache::truncate` cuts the host alone;
//! the next forward then uploaded the zeros and answered from them, off by
//! up to 2.2 in a logit with no error. So did a clone's, and a batch's
//! after decode steps with no rollback at all.
//!
//! Every answer is held to the same rows brought to the host first and
//! uploaded again, bit for bit: the same kernels over the same f16 rows.
//!
//! `cargo test -p frink-models --features metal --test metal_kv_rollback -- --ignored`

#![cfg(feature = "metal")]

mod common;

use frink_core::cache::KvCache;
use frink_models::config::test_dense_fixture;
use frink_models::speculative::Drafter;
use frink_models::{Decoder, DraftModelSpeculator};

const PROMPT: usize = 16;

/// A decoder the fused Metal stacks serve, as `metal_arena_sequences`'s.
fn decoder() -> Decoder {
    common::pin_backend(common::Backend::Metal);
    let mut cfg = test_dense_fixture();
    cfg.hidden_dim = 256;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.moe.hidden_dim = 256;
    cfg.moe.expert_ffn_dim = 512;
    Decoder::new_random_small(cfg, 2, 256)
}

fn prompt() -> Vec<usize> {
    (0..PROMPT).map(|i| (3 * i + 1) % 256).collect()
}

/// The prompt, then `steps` decode steps, all of it on the device.
fn on_device(d: &Decoder, steps: usize) -> Vec<KvCache> {
    let mut kv = d.config.new_kv_caches();
    d.forward_batch_last(&prompt(), 0, &mut kv);
    for s in 0..steps {
        d.forward_token(40 + s, PROMPT + s, &mut kv);
    }
    assert!(
        Decoder::metal_attn_kv_allocated(&kv),
        "nothing ran on the device, so this proves nothing"
    );
    assert_eq!(kv[0].positions(), PROMPT, "the host counted a decode step");
    kv
}

fn cut(kv: &mut [KvCache], len: usize) {
    kv.iter_mut().for_each(|c| c.truncate(len));
}

/// The same sequence with its rows on the host, cut to `len` there.
fn synced(d: &Decoder, steps: usize, len: usize) -> Vec<KvCache> {
    let mut kv = on_device(d, steps);
    d.sync_metal_attn_kv_to_host(&mut kv);
    assert!(kv[0].k_rows().to_f32_vec().iter().any(|x| *x != 0.0));
    cut(&mut kv, len);
    kv
}

/// What `f` panics with; an answer is the failure this file is about.
fn refusal<T>(f: impl FnOnce() -> T) -> String {
    match std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)) {
        Ok(_) => panic!("it answered, from rows that are zeros"),
        Err(e) => *e.downcast::<String>().expect("a formatted panic"),
    }
}

/// `Decoder::truncate_kv` cuts the prompt, and among decode steps the
/// host never counted.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn truncate_kv_cuts_both_sides() {
    let d = decoder();
    for (steps, len) in [(0, 12), (3, 12), (3, PROMPT), (3, 18)] {
        let mut kv = on_device(&d, steps);
        d.truncate_kv(&mut kv, len);
        assert_eq!(
            d.forward_token(9, len, &mut kv),
            d.forward_token(9, len, &mut synced(&d, steps, len)),
            "{steps} steps, cut to {len}"
        );
    }
}

/// `KvCache::truncate` alone names the call to use.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn truncating_the_host_alone_refuses_by_name() {
    let d = decoder();
    for (steps, len) in [(0, 12), (3, 12), (3, PROMPT), (3, 18)] {
        let mut kv = on_device(&d, steps);
        assert!(!kv[0].can_truncate_to(len));
        let why = refusal(|| cut(&mut kv, len));
        assert!(why.contains("Decoder::truncate_kv"), "{why}");
    }
    // To nothing is a new sequence, whatever the device held.
    let mut kv = on_device(&d, 3);
    cut(&mut kv, 0);
    let fresh = d.forward_batch_last(&prompt(), 0, &mut d.config.new_kv_caches());
    assert_eq!(d.forward_batch_last(&prompt(), 0, &mut kv), fresh);
}

/// A clone has no device rows, and reading placeholders refuses.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_clone_and_a_reader_of_placeholders_refuse_by_name() {
    let d = decoder();
    let kv = on_device(&d, 0);
    let why = refusal(|| d.forward_token(9, PROMPT, &mut kv.clone()));
    assert!(why.contains("Decoder::fork_kv"), "{why}");
    let why = refusal(|| d.forward_batch_last(&prompt(), PROMPT, &mut kv.clone()));
    assert!(why.contains("Decoder::fork_kv"), "{why}");
    let why = refusal(|| kv[1].k_rows().len());
    assert!(why.contains("sync_metal_attn_kv_to_host"), "{why}");
    // The way that is named works.
    let mut kv = kv;
    let mut fork = d.fork_kv(&mut kv, 1).remove(0);
    let want = d.forward_token(9, PROMPT, &mut synced(&d, 0, PROMPT));
    assert_eq!(d.forward_token(9, PROMPT, &mut fork), want);
}

/// A second turn: a batch after decode steps, no rollback.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_batch_goes_on_from_decode_steps() {
    let d = decoder();
    let at = PROMPT + 3;
    // The short batch takes the few-row kernels, the long one outgrows
    // the arena's 512 rows and rebuilds it.
    for n in [2, 16, 505] {
        let next: Vec<usize> = (0..n).map(|i| (7 * i + 2) % 256).collect();
        assert_eq!(
            d.forward_batch_last(&next, at, &mut on_device(&d, 3)),
            d.forward_batch_last(&next, at, &mut synced(&d, 3, at)),
            "{n} rows after 3 steps"
        );
    }
}

/// Host rows that are real: cutting them alone is allowed, and the
/// device's longer copy does not come back when a batch outgrows it.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_cut_of_real_host_rows_lets_the_device_copy_go() {
    let d = decoder();
    let long: Vec<usize> = (0..505).map(|i| (7 * i + 2) % 256).collect();
    let prefilled = |steps: usize| {
        let mut kv = d.config.new_kv_caches();
        d.forward_batch_last_host_kv(&prompt(), 0, &mut kv);
        for s in 0..steps {
            d.forward_token(40 + s, PROMPT + s, &mut kv);
        }
        kv
    };
    let mut kv = prefilled(3);
    cut(&mut kv, PROMPT);
    assert_eq!(
        d.forward_batch_last(&long, PROMPT, &mut kv),
        d.forward_batch_last(&long, PROMPT, &mut prefilled(0))
    );
}

/// An autoregressive drafter whose rows are on the device drafts after a
/// rejected block what a fresh one drafts from the same history (#1203).
///
/// The CLI and the server refuse such a drafter (`keeps_host_kv`). The host
/// counts none of its rows, so it cuts to 0 and feeds the whole history
/// again, which is slow. This holds that it is not also wrong.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_drafter_on_the_device_drafts_after_a_rejection_as_a_fresh_one() {
    let target = decoder().config;
    let drafter = || DraftModelSpeculator::new(decoder(), &target, 4, 0.0).unwrap();
    let mut history = prompt();
    let mut used = drafter();
    for round in 0..4 {
        let block = used.propose(&history, &[], 4).unwrap();
        assert_eq!(block.len(), 4);
        assert!(!used.keeps_host_kv(), "its rows are on the host");
        assert_eq!(used.synced_len(), history.len() + 4);
        let fresh = drafter().propose(&history, &[], 4).unwrap();
        assert_eq!(block, fresh, "round {round}");
        // The target takes the first and then writes something else.
        history.push(block[0]);
        history.push((block[1] + 1) % 256);
    }
    // A history shorter than what the cache holds.
    let short = &prompt()[..5];
    assert_eq!(
        used.propose(short, &[], 4).unwrap(),
        drafter().propose(short, &[], 4).unwrap()
    );
}
