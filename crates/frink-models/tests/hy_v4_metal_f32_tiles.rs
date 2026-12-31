//! One wide batch of Hy4 on Metal, held as closely as the narrow
//! batches of `hy_v4_metal.rs`, with the GEMM's half-precision tiles
//! taken out (`frink_metal::tiles_as_f32`) and nothing else changed.
//! `qwen4exp_metal_f32_tiles.rs` says what that proves.
//!
//! A binary of its own: the switch is the process's.
#![cfg(feature = "metal")]

use std::io::Write;
use std::sync::{Mutex, MutexGuard, PoisonError};

mod common;
use common::engine_golden::{aperiodic_prompt_of, cut, greedy, read_golden, worst_rows, STEPS};
use common::index_choice::{near_tie, Choices};
use common::{argmax, pin_backend, Backend};
use frink_models::{Engine, MlaDsaEngine};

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

/// 48 tokens in one batch against the same in sevens, for 40 prompts: the
/// farthest of them and the middle one. On these prompts in sevens libllama
/// itself moves by up to 1.7e-2 and 2.6e-2, and in the middle by 2.3e-3 and
/// 4.3e-3, when the last bit of every F32 weight does (64 copies). The Q8_0
/// file has 4.5e-3 in the middle and at most 2.4e-2 for 35 of its 64; the
/// others move one prompt by 1.5, which the limit does not follow.
///
/// One prompt a file may be farther, where [`near_tie`] shows that the two
/// runs scored alike and the order of two positions is below a rounding:
/// what comes after another choice is another answer, and is not compared.
/// Prompt 6 is one, at the last token's second indexer: which of positions
/// 9 and 14 it keeps depends on the GPU. libllama's own Metal is 5.34 from
/// itself there, one batch against sevens.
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
        let mut ties = 0;
        for (i, p) in prompts.iter().enumerate() {
            let (wide, narrow) = (last(p, &[48]), last(p, &cut(p, 7)));
            off.push(worst_rows(&wide, &narrow));
            if off[i] >= tol {
                let [wide, narrow] =
                    [vec![48], cut(p, 7)].map(|batches| frink_metal::traced(|| last(p, &batches)));
                eprintln!("{name}, prompt {i}: {:e}", off[i]);
                match near_tie(&wide.1, &narrow.1) {
                    // Not `eprintln`, which a test that passes keeps to itself.
                    Ok(tie) => writeln!(std::io::stderr(), "{name}, prompt {i}, a tie: {tie}")
                        .expect("stderr"),
                    Err(why) => panic!("{name}, prompt {i}: {:e}: {why}", off[i]),
                }
                ties += 1;
            }
        }
        off.sort_by(f32::total_cmp);
        eprintln!("{name}: median {:e}, worst {:e}", off[20], off[39]);
        assert!(ties <= 1 && off[20] < 5e-3, "{name}: {ties} ties, {off:?}");
    }
}

/// [`near_tie`] on choices written by hand: the tie CI's GPU decided the
/// other way, and what must not pass for one.
#[test]
fn a_tie_is_not_a_wrong_score_nor_a_wrong_choice() {
    let run = |scores: [f32; 5], kept: [u32; 2]| -> Choices {
        vec![vec![frink_metal::Choice {
            position: 4,
            scores: scores.to_vec(),
            kept: kept.to_vec(),
        }]]
    };
    let wide = run([4.28, 0.01, 3.107754, 3.1075306, 1.0], [0, 2]);
    let narrow = [4.28, 0.0101, 3.1074717, 3.1075296, 1.0];
    near_tie(&wide, &run(narrow, [0, 3])).expect("a tie");

    let fault = |narrow, says: &str| {
        let why = near_tie(&wide, &narrow).expect_err(says);
        assert!(why.contains(says), "{says}: {why}");
    };
    let with = |at: usize, score: f32| {
        let mut s = narrow;
        s[at] = score;
        s
    };
    // A choice that its scores do not make.
    fault(run(narrow, [0, 4]), "not the best");
    // Scores that are not the same, of the swapped pair and of another.
    fault(run(with(3, 3.2), [0, 3]), "3 scores");
    fault(run(with(4, 1.01), [0, 3]), "4 scores");
    fault(run(with(4, f32::NAN), [0, 3]), "not the best");
    // An answer that is far off with nothing chosen otherwise.
    fault(wide.clone(), "the same choices everywhere");
}
