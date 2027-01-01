//! MTP drafting against libllama (ADR 0011): the rounds
//! `tools/oracle/mtp_reference.cpp` runs over each family's file, replayed
//! through frink's final-norm tap and `MtpDrafter`, and the speculative
//! loop with an MTP head held to plain greedy decoding.
//!
//! The goldens are `tests/fixtures/mtp/*.txt`, written by libllama
//! (`tools/oracle/goldens.tsv`, kind `mtp`). Round `r` commits the first
//! `r % 4` drafts whatever the target thinks of them, so every length a
//! round can keep is seen.

mod common;
#[path = "common/draft_rounds.rs"]
mod draft_rounds;

use std::sync::Arc;

use draft_rounds::{assert_rounds_are_libllamas, plain_and_drafted, prompts, N_MAX};

use common::{argmax, graph_caches, graph_fixture_path, load_graph_fixture, GRAPH_PROMPT};
use frink_models::mtp::{MtpDrafter, MtpError, MtpHead};
use frink_models::rope_overrides::RopeOverrides;
use frink_models::speculative::Drafter;
use frink_models::Decoder;

const FAMILIES: &[&str] = &[
    "cohere2moe_mtp",
    "glm4moe_mtp",
    "mellum_mtp",
    "qwen35_mtp",
    "qwen35_mtp_head",
    "qwen35moe_mtp",
    "qwen3next_mtp",
];

/// A drafted token's logit. The MoE rows add their experts in another
/// order than `ggml_mul_mat_id`, and three drafts feed on each other.
const SCORE_TOL: f32 = 2e-4;

fn head(name: &str, target: &Decoder) -> Result<MtpHead, MtpError> {
    let path = graph_fixture_path(name);
    MtpHead::load(path, &target.config, &RopeOverrides::NONE)
}

fn drafter(name: &str, target: &Decoder) -> MtpDrafter {
    MtpDrafter::new(Arc::new(head(name, target).expect(name)), N_MAX, 0.0)
}

fn assert_matches_libllama(name: &str, shown: bool) {
    let target = load_graph_fixture(name);
    let golden = format!("mtp/{name}");
    assert_rounds_are_libllamas(&golden, &target, drafter(name, &target), SCORE_TOL, shown);
}

#[test]
fn the_rounds_are_libllamas() {
    for name in FAMILIES {
        assert_matches_libllama(name, false);
    }
}

#[test]
fn a_block_shown_before_it_is_verified_drafts_the_same() {
    for name in FAMILIES {
        assert_matches_libllama(name, true);
    }
}

fn assert_drafting_is_greedy_decoding() {
    for name in FAMILIES {
        let mut accepted = 0;
        for prompt in prompts() {
            let target = load_graph_fixture(name);
            let (plain, drafted, kept) =
                plain_and_drafted(&target, drafter(name, &target), &prompt, 24);
            assert_eq!(drafted, plain, "{name} {prompt:?}");
            accepted += kept;
        }
        assert!(accepted > 0, "{name}: no draft was ever right");
    }
}

#[test]
fn drafting_with_the_head_is_greedy_decoding() {
    assert_drafting_is_greedy_decoding();
}

/// `cargo test -p frink-models --features metal --test mtp_graphs -- --ignored --exact metal_drafts_as_the_cpu_does`
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_drafts_as_the_cpu_does() {
    #[cfg(not(feature = "metal"))]
    eprintln!("skip: built without --features metal");
    #[cfg(feature = "metal")]
    {
        common::pin_backend(common::Backend::Metal);
        for name in FAMILIES {
            assert_matches_libllama(name, false);
            assert_matches_libllama(name, true);
        }
        assert_drafting_is_greedy_decoding();
    }
}

/// A drafter for another completion has the prompt's K and V, which a
/// Metal prefill leaves on the device: a plain copy of the caches drafted
/// after zeros (#1163).
fn assert_a_fork_drafts_the_same() {
    for name in FAMILIES {
        let target = load_graph_fixture(name);
        let prompt = prompts().next().expect("a prompt");
        let shown = || {
            let mut d = drafter(name, &target);
            let taps = d.target_layers().to_vec();
            let mut kv = graph_caches(&target);
            let seen = target.forward_batch_with_taps(&prompt, 0, &mut kv, &taps);
            d.observe_target(0, &prompt, &seen.unwrap().features);
            d
        };
        let draft = |d: &mut MtpDrafter| d.draft_after(prompt[0], prompt.len(), N_MAX).unwrap();
        let want = draft(&mut shown());
        assert_eq!(want.len(), N_MAX, "{name}");
        let mut first = shown();
        let mut second = first.fork();
        assert_eq!(draft(&mut second), want, "{name}: the fork");
        assert_eq!(draft(&mut first), want, "{name}: the one it was taken from");
    }
}

#[test]
fn a_fork_drafts_the_same() {
    assert_a_fork_drafts_the_same();
}

/// `cargo test -p frink-models --features metal --test mtp_graphs -- --ignored --exact a_fork_drafts_the_same_on_metal`
#[test]
#[ignore = "needs Apple Metal GPU"]
fn a_fork_drafts_the_same_on_metal() {
    #[cfg(not(feature = "metal"))]
    eprintln!("skip: built without --features metal");
    #[cfg(feature = "metal")]
    {
        common::pin_backend(common::Backend::Metal);
        assert_a_fork_drafts_the_same();
    }
}

#[test]
fn a_head_that_cannot_draft_is_refused_by_name() {
    for (name, why) in [
        ("qwen35", "no MTP block"),
        ("exaone_moe_mtp", "not implemented"),
        ("step35_mtp", "not implemented"),
    ] {
        let target = load_graph_fixture(name);
        let err = head(name, &target).err().expect(name).to_string();
        assert!(err.contains(why), "{name}: {err}");
    }
    let other = load_graph_fixture("maincoder");
    let err = head("qwen35_mtp", &other)
        .err()
        .expect("refused")
        .to_string();
    assert!(err.contains("wide"), "{err}");
}

/// A position shown again replaces what was held from it on
/// (`Drafter::observe_target`).
#[test]
fn a_position_shown_again_replaces_the_one_before() {
    for name in FAMILIES {
        let target = load_graph_fixture(name);
        let shown = |tokens: &[usize]| {
            let mut kv = graph_caches(&target);
            let taps = drafter(name, &target).target_layers().to_vec();
            let seen = target.forward_batch_with_taps(tokens, 0, &mut kv, &taps);
            seen.unwrap().features
        };
        let wrong = [&GRAPH_PROMPT[..3], &[9, 8, 7, 6]].concat();
        let mut again = drafter(name, &target);
        again.observe_target(0, &wrong, &shown(&wrong));
        let features = shown(&GRAPH_PROMPT);
        again.observe_target(3, &GRAPH_PROMPT[3..], &features[3..]);
        let mut once = drafter(name, &target);
        once.observe_target(0, &GRAPH_PROMPT, &features);
        let pos = GRAPH_PROMPT.len();
        let (again, once) = (
            again.draft_after(5, pos, 3).unwrap(),
            once.draft_after(5, pos, 3).unwrap(),
        );
        assert_eq!(once.len(), 3, "{name}");
        // Seven rows in one batch and three in another: a CPU's kernels
        // round by the batch's shape, so the scores may part by an ulp.
        for (a, b) in again.iter().zip(&once) {
            let near = (a.1 - b.1).abs() <= common::tolerance(SCORE_TOL);
            assert!(a.0 == b.0 && near, "{name}: {again:?}, once {once:?}");
        }
        assert_eq!(again.len(), once.len(), "{name}");
    }
}

/// A `-md` file that holds the head alone is the head of the whole file:
/// the converter writes one for a separate download.
#[test]
fn a_head_in_a_file_of_its_own_drafts_the_same() {
    let target = load_graph_fixture("qwen35_mtp");
    let mut kv = graph_caches(&target);
    let [mut own, mut alone] =
        ["qwen35_mtp", "qwen35_mtp_alone"].map(|name| drafter(name, &target));
    let taps = own.target_layers().to_vec();
    let seen = target
        .forward_batch_with_taps(&GRAPH_PROMPT, 0, &mut kv, &taps)
        .unwrap();
    for drafter in [&mut own, &mut alone] {
        drafter.observe_target(0, &GRAPH_PROMPT, &seen.features);
    }
    let anchor = argmax(seen.logits.last().unwrap());
    let want = own.draft_after(anchor, GRAPH_PROMPT.len(), N_MAX).unwrap();
    assert_eq!(want.len(), N_MAX);
    assert_eq!(
        alone
            .draft_after(anchor, GRAPH_PROMPT.len(), N_MAX)
            .unwrap(),
        want
    );
}
