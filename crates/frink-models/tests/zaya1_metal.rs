//! ZAYA1 on Metal, held to libllama's own Metal build at the pin over the same
//! files: `-ngl 99` with its f16 cache and flash attention on auto
//! (`fixtures/decode_steps/zaya1_gpu*_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! `zaya1_gpu` is in F16, `zaya1_gpu_q8` in Q8_0
//! (`scripts/make_zaya1_fixture.py`, which says how libllama alone chose
//! both): three layers of 4 heads 64 wide, half of each turned, and 4 experts.
//! Some tokens skip their expert, and every choice has a margin.
//!
//! Such an answer is the host's too, or a prompt's fed token by token, so
//! the waits are counted.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use std::sync::atomic::Ordering::Relaxed;

use common::engine_golden::{aperiodic_prompt_of, metal_limit, worst_rows};
use common::metal_cases::{hold_to_libllamas_metal, MetalCase};
use common::{pin_backend, Backend};
use frink_core::kv_store::KvDtype;
use frink_metal::{metal_encode_stats, metal_waits_on_this_thread};
use frink_models::routing_watch::Watching;
use frink_models::{Engine, Zaya1Engine};

const FILES: [&str; 2] = ["zaya1_gpu", "zaya1_gpu_q8"];

/// Held by every test: one counts the process's dispatches.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn alone() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

fn load_with(name: &str, expert_cache_bytes: Option<u64>) -> Zaya1Engine {
    pin_backend(Backend::Metal);
    common::zaya1::streamed(name, expert_cache_bytes)
}

/// The file as a run loads it, whose f16 cache libllama's answers were taken
/// with, and whose sequences are on the device.
fn load(name: &str) -> Zaya1Engine {
    let engine = load_with(name, None);
    assert_eq!(engine.device_refusal(), None, "{name}");
    assert!(engine.new_state().on_device(), "{name}");
    engine
}

/// How far libllama's 64 copies with the last bit of every F32 weight moved
/// are from its answer, with tensor units and without: the prompt's row, the
/// worst of the 32 rows and the median one, over the batches of [`batches`].
/// These are the limits themselves, not twice them, and were fixed before the
/// device had a kernel for the model. On GitHub's virtual Mac they are doubled
/// ([`metal_limit`]).
const CASES: [MetalCase; 8] = [
    MetalCase {
        file: "zaya1_gpu",
        tokens: 12,
        prompt_row: [2.9e-3, 2.9e-3],
        worst_row: [1.1e-2, 1.1e-2],
        median_row: [1.0e-3, 1.0e-3],
    },
    MetalCase {
        file: "zaya1_gpu",
        tokens: 20,
        prompt_row: [9.3e-2, 4.8e-2],
        worst_row: [9.3e-2, 4.8e-2],
        median_row: [3.9e-3, 4.0e-3],
    },
    MetalCase {
        file: "zaya1_gpu",
        tokens: 40,
        prompt_row: [2.9e-2, 2.9e-2],
        worst_row: [3.6e-2, 6.3e-2],
        median_row: [3.5e-3, 4.6e-3],
    },
    MetalCase {
        file: "zaya1_gpu",
        tokens: 600,
        prompt_row: [4.6e-2, 4.0e-2],
        worst_row: [4.6e-2, 4.0e-2],
        median_row: [2.1e-3, 3.1e-3],
    },
    MetalCase {
        file: "zaya1_gpu_q8",
        tokens: 12,
        prompt_row: [3.1e-3, 3.1e-3],
        worst_row: [6.4e-3, 6.4e-3],
        median_row: [2.3e-3, 2.3e-3],
    },
    MetalCase {
        file: "zaya1_gpu_q8",
        tokens: 20,
        prompt_row: [1.8e-2, 3.5e-2],
        worst_row: [1.8e-2, 3.5e-2],
        median_row: [2.8e-3, 4.3e-3],
    },
    MetalCase {
        file: "zaya1_gpu_q8",
        tokens: 40,
        prompt_row: [7.0e-2, 8.1e-2],
        worst_row: [7.0e-2, 8.1e-2],
        median_row: [3.4e-3, 4.3e-3],
    },
    MetalCase {
        file: "zaya1_gpu_q8",
        tokens: 600,
        prompt_row: [3.8e-2, 3.5e-2],
        worst_row: [3.8e-2, 3.5e-2],
        median_row: [6.2e-3, 5.6e-3],
    },
];

/// The prompt whole. 12 tokens also in batches of 5, 5 and 2, which are too
/// few for the GEMM and where the convolutions read rows of two batches, and 40
/// also in two of 20. Each is the same answer in libllama. It takes 600 as 512
/// and 88, its `n_ubatch`.
fn batches(case: &MetalCase) -> Vec<usize> {
    match case.tokens {
        12 => vec![12, 5],
        40 => vec![40, 20],
        600 => vec![512],
        n => vec![n],
    }
}

/// llama.cpp's tokens, and its logits within its own spread.
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    let _alone = alone();
    hold_to_libllamas_metal(&CASES, load, metal_limit, batches);
}

/// One command buffer and one wait a batch, whatever its width, and a
/// prompt past one ubatch is cut by [`Engine::prefill`] itself.
#[test]
#[ignore = "needs Metal"]
fn a_batch_is_one_submission() {
    let _alone = alone();
    let prompt = aperiodic_prompt_of(600);
    for name in FILES {
        let engine = load(name);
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
}

/// Sequences share the engine and nothing else: two fed in turns answer to
/// the bit as each does alone, and so does one started after another was
/// dropped half way.
#[test]
#[ignore = "needs Metal"]
fn sequences_do_not_meet() {
    let _alone = alone();
    let tokens = aperiodic_prompt_of(80);
    for name in FILES {
        let engine = load(name);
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
}

/// A batch the device did not finish ends its own sequence, by name, and
/// no other.
#[test]
#[ignore = "needs Metal"]
fn a_failed_batch_ends_its_own_sequence() {
    let _alone = alone();
    let engine = load("zaya1_gpu");
    let prompt = aperiodic_prompt_of(20);
    let (mut failed, mut other) = (engine.new_state(), engine.new_state());
    engine.prefill(&prompt, 0, &mut failed);
    engine.prefill(&prompt, 0, &mut other);
    engine.fail_batch.store(1, Relaxed);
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

/// What the device does not serve is named, and such a sequence runs on the
/// host without a dispatch.
#[test]
#[ignore = "needs Metal"]
fn what_the_device_cannot_run_is_refused_by_name() {
    let _alone = alone();
    let mut f32_cache = load_with("zaya1_gpu", None);
    f32_cache.kv_dtype = KvDtype::F32;
    let streamed = load_with("zaya1_gpu_q8", Some(16 * 1024));
    let prompt = aperiodic_prompt_of(20);
    for (engine, why) in [(&f32_cache, "not f16"), (&streamed, "streamed")] {
        let refusal = engine.device_refusal().expect("refused");
        assert!(refusal.contains(why), "{refusal}");
        let before = metal_encode_stats().dispatches;
        let mut state = engine.new_state();
        assert!(!state.on_device());
        assert!(!engine.prefill(&prompt, 0, &mut state).is_empty());
        assert!(!engine.forward_token(3, 20, &mut state).is_empty());
        assert_eq!(metal_encode_stats().dispatches, before, "{why}");
    }
}

/// Whoever watches the routers sees the device's choices: those the host
/// makes on the same tokens, a token that skips its expert counted for none.
/// Watching changes no logit, and an engine nobody watched says that its
/// counts lack some.
#[test]
#[ignore = "needs Metal"]
fn the_devices_choices_reach_an_onlooker() {
    let _alone = alone();
    let tokens = aperiodic_prompt_of(50);
    // The layers' counts, whether any is partial, and the last row.
    let run = |engine: &Zaya1Engine, watched: bool| {
        let layers = engine.expert_map().layers;
        let counts: Vec<_> = layers.into_iter().map(|l| l.counts).collect();
        let _watching = watched.then(|| Watching::start(counts.clone()));
        let mut state = engine.new_state();
        engine.prefill(&tokens[..40], 0, &mut state);
        let mut row = Vec::new();
        for (i, t) in tokens[40..].iter().enumerate() {
            row = engine.forward_token(*t, 40 + i, &mut state);
        }
        let mut known = vec![Vec::new(); counts.len()];
        for (c, out) in counts.iter().zip(&mut known) {
            c.known_into(out);
        }
        (known, counts.iter().any(|c| c.is_partial()), row)
    };
    let mut host = load_with("zaya1_gpu", None);
    host.kv_dtype = KvDtype::F32;
    let (want, _, host_row) = run(&host, true);
    let (got, partial, row) = run(&load("zaya1_gpu"), true);
    assert_eq!(got, want);
    assert!(!partial, "every batch was watched");
    let chosen: u64 = got.iter().flatten().sum();
    assert!(chosen > 0 && chosen < 3 * 50, "{chosen}: some tokens skip");
    eprintln!(
        "from the host: {:e}",
        worst_rows(std::slice::from_ref(&row), &[host_row])
    );
    let (_, partial, unwatched) = run(&load("zaya1_gpu"), false);
    assert!(partial, "nobody watched");
    assert!(row == unwatched, "watching changed the answer");
}
