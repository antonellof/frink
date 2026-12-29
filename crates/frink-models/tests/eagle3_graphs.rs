//! EAGLE-3 drafting against libllama (ADR 0011): the rounds
//! `tools/oracle/eagle3_reference.cpp` runs over each draft
//! (`scripts/make_eagle3_fixture.py`), replayed through frink's layer taps
//! and `Eagle3Drafter`, and the speculative loop held to plain greedy
//! decoding.

mod common;
#[path = "common/draft_rounds.rs"]
mod draft_rounds;

use std::sync::Arc;

use common::{graph_fixture_path, load_graph_fixture};
use draft_rounds::{assert_rounds_are_libllamas, plain_and_drafted, prompts, N_MAX};
use frink_models::eagle3::{Eagle3Draft, Eagle3Drafter, Eagle3Head};
use frink_models::Decoder;

const TARGET: &str = "dflash_target";
const DRAFTS: &[&str] = &["eagle3_draft", "eagle3_own_draft", "eagle3_residual_draft"];
/// A drafted token's logit.
const SCORE_TOL: f32 = 1e-4;

fn drafter<'t>(name: &str, target: &'t Decoder) -> Eagle3Drafter<&'t Decoder> {
    let draft = Eagle3Draft::load(graph_fixture_path(name)).expect(name);
    let draft = draft.with_flash_attn(target.config.flash_attn);
    let head = Eagle3Head::new(Arc::new(draft), target).expect(name);
    Eagle3Drafter::new(head, N_MAX, 0.0)
}

fn assert_all_match() {
    let target = load_graph_fixture(TARGET);
    for name in DRAFTS {
        for shown in [false, true] {
            let golden = format!("eagle3/{name}");
            let drafter = drafter(name, &target);
            assert_rounds_are_libllamas(&golden, &target, drafter, SCORE_TOL, shown);
        }
    }
}

fn assert_drafting_is_greedy_decoding() {
    let target = load_graph_fixture(TARGET);
    let mut accepted = 0;
    for name in DRAFTS {
        for prompt in prompts() {
            let (plain, drafted, kept) =
                plain_and_drafted(&target, drafter(name, &target), &prompt, 24);
            assert_eq!(drafted, plain, "{name} {prompt:?}");
            accepted += kept;
        }
    }
    assert!(accepted > 0, "no draft was ever right");
}

#[test]
fn the_rounds_are_libllamas() {
    assert_all_match();
}

#[test]
fn drafting_with_eagle3_is_greedy_decoding() {
    assert_drafting_is_greedy_decoding();
}

/// `cargo test -p frink-models --features metal --test eagle3_graphs -- --ignored`
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_drafts_as_the_cpu_does() {
    #[cfg(not(feature = "metal"))]
    eprintln!("skip: built without --features metal");
    #[cfg(feature = "metal")]
    {
        common::pin_backend(common::Backend::Metal);
        assert_all_match();
        assert_drafting_is_greedy_decoding();
    }
}

#[test]
fn a_draft_that_does_not_fit_is_refused_by_name() {
    let refused = |name: &str| Eagle3Draft::load(graph_fixture_path(name)).err().unwrap();
    let not_one = refused("dflash1_draft").to_string();
    assert!(not_one.contains("dflash"), "{not_one}");

    let other = load_graph_fixture("maincoder");
    for name in DRAFTS {
        let draft = Eagle3Draft::load(graph_fixture_path(name)).unwrap();
        let why = draft.check_target(&other).unwrap_err().to_string();
        assert!(why.contains("does not fit its target"), "{name}: {why}");
    }
}

/// Every token the draft can name has to be one of the target's.
#[test]
fn a_draft_of_another_vocabulary_is_refused() {
    let mut target = load_graph_fixture(TARGET);
    let cols = target.output_head.cols();
    let zeros = frink_core::tensor::Tensor::zeros(vec![10, cols]);
    target.output_head = frink_core::weight_matrix::WeightMatrix::F32(zeros);
    for name in ["eagle3_own_draft", "eagle3_residual_draft"] {
        let draft = Eagle3Draft::load(graph_fixture_path(name)).unwrap();
        let why = draft.check_target(&target).unwrap_err().to_string();
        assert!(why.contains("the target has 10"), "{name}: {why}");
    }
}

/// llama.cpp reads the stream after the last layer from `t_h_nextn`, whose
/// place around the final norm is the graph's own.
#[test]
fn a_target_that_ends_at_a_layer_the_draft_reads_is_refused() {
    let mut target = load_graph_fixture(TARGET);
    target.layers.truncate(3);
    target.config.n_layers = 3;
    let draft = Eagle3Draft::load(graph_fixture_path("eagle3_draft")).unwrap();
    let why = draft.check_target(&target).unwrap_err().to_string();
    assert!(why.contains("after the target's last layer (3)"), "{why}");
}
