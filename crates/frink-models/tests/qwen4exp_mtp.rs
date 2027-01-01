//! Qwen4's MTP block as a drafter, against libllama (ADR 0011): the rounds
//! of `mtp_graphs.rs`, which this file's engine is not a `Decoder` for, and
//! the speculative loop held to plain greedy decoding, whose rejected
//! blocks take a delta net's state back.
//!
//! The indexer keeps two blocks of four, so from the 13th token on the
//! target and the block both choose what they read; the rounds reach the
//! 21st, and the answers here the 40th.

mod common;
#[path = "common/draft_rounds.rs"]
mod draft_rounds;

use std::sync::Arc;

use common::qwen4exp::load;
use common::{argmax, graph_fixture_path, GRAPH_PROMPT};
use draft_rounds::{assert_rounds_are_libllamas, plain_and_drafted, prompts, Target, N_MAX};
use frink_models::speculative::target::VerifySequence;
use frink_models::speculative::Drafter;
use frink_models::{Qwen4expDrafter, Qwen4expEngine, Qwen4expHead, Qwen4expSequence};

/// Separate tensors with an output of their own and three streams; merged
/// ones with the token table as output and four.
const LAYOUTS: [&str; 2] = ["qwen4exp_mtp", "qwen4exp_merged_mtp"];

fn drafter(name: &str, target: &Qwen4expEngine) -> Qwen4expDrafter {
    let head = Qwen4expHead::load(graph_fixture_path(name), target).expect(name);
    Qwen4expDrafter::new(Arc::new(head), N_MAX, 0.0)
}

/// A block shown before it is verified, as the server's loop does, and one
/// shown only once it is committed.
#[test]
fn the_rounds_are_libllamas() {
    for name in LAYOUTS {
        let target = load(name, None);
        for shown in [false, true] {
            let drafter = drafter(name, &target);
            let golden = format!("mtp/{name}");
            assert_rounds_are_libllamas(&golden, &target, drafter, 5e-4, shown);
        }
    }
}

#[test]
fn drafting_with_the_block_is_greedy_decoding() {
    for name in LAYOUTS {
        let target = load(name, None);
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

/// After a rejection at every length the sequence answers as one that never
/// saw the rejected tokens, to the bit: the state that is put back is the
/// one that was there, and the tokens that stay are run again.
#[test]
fn a_block_taken_back_leaves_no_trace() {
    for name in LAYOUTS {
        let target = load(name, None);
        let block = [9, 8, 7, 6, 5, 4];
        for kept in 0..block.len() {
            let mut undone = Qwen4expSequence::new(&target);
            let mut plain = Qwen4expSequence::new(&target);
            for s in [&mut undone, &mut plain] {
                s.verify(&GRAPH_PROMPT, &[]).unwrap();
            }
            undone.mark();
            undone.verify(&block, &[]).unwrap();
            let len = GRAPH_PROMPT.len() + kept;
            assert_eq!(undone.undo(len).unwrap(), kept > 0, "{name} {kept}");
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

/// Zero kept drafts and a stop inside the answer both go through the same
/// mark: undone twice, the second time further.
#[test]
fn a_block_is_taken_back_again() {
    let target = load("qwen4exp_mtp", None);
    let mut s = Qwen4expSequence::new(&target);
    s.verify(&GRAPH_PROMPT, &[]).unwrap();
    s.mark();
    s.verify(&[9, 8, 7, 6], &[]).unwrap();
    s.undo(9).unwrap();
    s.undo(7).unwrap();
    let got = s.verify(&[2], &[]).unwrap().logits.remove(0);
    let want = target.rows(&[&GRAPH_PROMPT[..], &[9, 2]].concat(), &[]);
    let worst = common::worst_vs(&got, want.logits.last().unwrap());
    assert!(worst < common::tolerance(5e-4), "{worst:e}");
}

/// The converter writes the block in a file of its own too.
#[test]
fn a_block_in_a_file_of_its_own_drafts_the_same() {
    let target = load("qwen4exp_mtp", None);
    let drafts = ["qwen4exp_mtp", "qwen4exp_mtp_alone"].map(|name| {
        let mut drafter = drafter(name, &target);
        let seen = target.rows(&GRAPH_PROMPT, drafter.target_layers());
        drafter.observe_target(0, &GRAPH_PROMPT, &seen.features);
        let anchor = argmax(seen.logits.last().unwrap());
        drafter
            .draft_after(anchor, GRAPH_PROMPT.len(), N_MAX)
            .unwrap()
    });
    assert_eq!(drafts[0].len(), N_MAX);
    assert_eq!(drafts[0], drafts[1]);
}

/// A model that is no head, a head that is no model, and one of another
/// width.
#[test]
fn what_cannot_draft_is_refused_by_name() {
    let target = load("qwen4exp_mtp", None);
    for (name, why) in [
        ("qwen4exp", "no MTP block"),
        ("qwen35_mtp", "frink runs those of qwen4exp"),
        ("qwen4exp_merged_mtp", "wide"),
    ] {
        let err = Qwen4expHead::load(graph_fixture_path(name), &target);
        let err = err.err().expect(name).to_string();
        assert!(err.contains(why), "{name}: {err}");
    }
    let path = graph_fixture_path("qwen4exp_mtp_alone");
    let err = frink_models::load_qwen4exp_engine_from_path(path.as_ref(), None);
    let err = err.err().expect("a head is no model").to_string();
    assert!(err.contains("-md"), "{err}");
}
