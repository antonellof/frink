//! One wide batch of Hy4 on Metal, held as closely as the narrow
//! batches of `hy_v4_metal.rs`, with the GEMM's half-precision tiles
//! taken out (`frink_metal::tiles_as_f32`) and nothing else changed.
//! `qwen4exp_metal_f32_tiles.rs` says what that proves.
//!
//! A binary of its own: the switch is the process's.
#![cfg(feature = "metal")]

use std::sync::{Mutex, MutexGuard, PoisonError};

mod common;
use common::engine_golden::{aperiodic_prompt_of, cut, greedy, read_golden, worst_rows, STEPS};
use common::{argmax, pin_backend, Backend};
use frink_metal::Choice;
use frink_models::{Engine, MlaDsaEngine};

type Choices = Vec<Vec<Choice>>;

/// One test at a time: a trace holds every batch of the process.
static TURN: Mutex<()> = Mutex::new(());

fn turn() -> MutexGuard<'static, ()> {
    TURN.lock().unwrap_or_else(PoisonError::into_inner)
}

fn load(name: &str) -> MlaDsaEngine {
    pin_backend(Backend::Metal);
    frink_metal::tiles_as_f32();
    let engine = common::mla_dsa::load(name).expect("loads");
    assert!(engine.new_state().on_device(), "{name}");
    engine
}

/// libllama's tokens and logits, which it made in sevens. The limits are
/// `hy_v4_metal.rs`'s for the same goldens.
#[test]
#[ignore = "needs Metal"]
fn a_wide_batch_is_as_close_as_a_narrow_one() {
    let _turn = turn();
    for (name, tol) in [("hy_v4", 2.2e-2), ("hy_v4_full", 1.4e-2)] {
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

/// Whether a token kept the best of its scores, of equals the first.
fn kept_the_best(c: &Choice) -> bool {
    let mut best: Vec<u32> = (0..c.scores.len() as u32).collect();
    best.sort_by(|&a, &b| c.scores[b as usize].total_cmp(&c.scores[a as usize]));
    best.truncate(c.kept.len());
    best.sort();
    best == c.kept
}

/// The largest logits of the two runs, and for each layer with an indexer
/// how far its scores are apart and every token that kept other positions:
/// those positions, with their scores in the two runs.
fn explain(wide: (Vec<Vec<f32>>, Choices), narrow: (Vec<Vec<f32>>, Choices)) {
    for (run, rows) in [("wide", &wide.0), ("narrow", &narrow.0)] {
        let mut best: Vec<(usize, f32)> = rows[0].iter().copied().enumerate().collect();
        best.sort_by(|a, b| b.1.total_cmp(&a.1));
        eprintln!("{run}: best {:?}\n{run}: {:?}", &best[..6], rows[0]);
    }
    let layers = wide.1.len();
    // The first narrow batches keep everything and are not in the trace, all
    // layers alike, so the rest repeat in the order of the layers.
    for (il, chosen) in wide.1.iter().enumerate() {
        let again: Vec<&Choice> = narrow.1.iter().skip(il).step_by(layers).flatten().collect();
        let (mut apart, mut largest, mut other) = (0f32, 0f32, 0);
        for w in chosen {
            let Some(n) = again.iter().find(|n| n.position == w.position) else {
                continue;
            };
            for (a, b) in w.scores.iter().zip(&n.scores) {
                apart = apart.max((a - b).abs());
                largest = largest.max(a.abs());
            }
            assert!(kept_the_best(w) && kept_the_best(n), "{w:?}\n{n:?}");
            if w.kept == n.kept {
                continue;
            }
            other += 1;
            let only = |a: &Choice, b: &Choice| -> Vec<(u32, f32, f32)> {
                let ids = a.kept.iter().filter(|i| !b.kept.contains(i));
                ids.map(|&i| (i, w.scores[i as usize], n.scores[i as usize]))
                    .collect()
            };
            eprintln!(
                "indexer {il}, position {}: (position, wide score, narrow score) kept only wide {:?}, only narrow {:?}",
                w.position, only(w, n), only(n, w)
            );
        }
        eprintln!("indexer {il}: {other} tokens kept others, scores up to {apart:e} apart, the largest {largest:e}");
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
    let _turn = turn();
    let mut stream = aperiodic_prompt_of(40 * 48).into_iter();
    let prompts: Vec<Vec<usize>> = (0..40)
        .map(|_| stream.by_ref().take(48).collect())
        .collect();
    for (name, tol) in [("hy_v4", 2e-2), ("hy_v4_full", 2e-2), ("hy_v4_q8", 2e-2)] {
        let engine = load(name);
        let last = |p: &[usize], batches: &[usize]| greedy(&engine, p, batches, 1);
        let mut off = Vec::with_capacity(prompts.len());
        for (i, p) in prompts.iter().enumerate() {
            let (wide, narrow) = (last(p, &[48]), last(p, &cut(p, 7)));
            off.push(worst_rows(&wide, &narrow));
            if off[i] >= tol {
                eprintln!("{name}, prompt {i}: {:e}", off[i]);
                let [wide, narrow] =
                    [vec![48], cut(p, 7)].map(|batches| frink_metal::traced(|| last(p, &batches)));
                explain(wide, narrow);
            }
        }
        off.sort_by(f32::total_cmp);
        eprintln!("{name}: median {:e}, worst {:e}", off[20], off[39]);
        assert!(off[39] < tol && off[20] < 5e-3, "{name}: {off:?}");
    }
}
