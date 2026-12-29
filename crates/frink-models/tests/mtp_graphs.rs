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

use std::sync::Arc;

use common::{argmax, graph_caches, graph_fixture_path, load_graph_fixture, GRAPH_PROMPT};
use frink_models::mtp::{MtpDrafter, MtpError, MtpHead};
use frink_models::rope_overrides::RopeOverrides;
use frink_models::sampling::SamplingParams;
use frink_models::speculative::{speculative_decode_with, Drafter, SpeculativeOptions};
use frink_models::Decoder;

const N_MAX: usize = 3;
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

struct Round {
    anchor: usize,
    draft: Vec<usize>,
    scores: Vec<f32>,
}

fn golden(name: &str) -> Vec<Round> {
    let dir = env!("CARGO_MANIFEST_DIR");
    let text = std::fs::read_to_string(format!("{dir}/tests/fixtures/mtp/{name}.txt")).unwrap();
    fn list<T: std::str::FromStr>(text: &str) -> Vec<T> {
        let read = |v: &str| v.parse().ok().expect("a number");
        text.split_whitespace().map(read).collect()
    }
    let rounds = text.lines().filter(|line| line.starts_with("round"));
    rounds
        .map(|line| {
            let (line, scores) = line.split_once(" scores").unwrap();
            let (line, draft) = line.split_once(" draft").unwrap();
            Round {
                anchor: line.rsplit(' ').next().unwrap().parse().unwrap(),
                draft: list(draft),
                scores: list(scores),
            }
        })
        .collect()
}

/// `mtp_reference.cpp`'s loop. With `shown` the drafter sees the anchor and
/// the whole block before the rejected end is taken back, as the server's
/// loop does; without, only what is committed, as `frink run`'s does.
fn assert_matches_libllama(name: &str, shown: bool) {
    let target = load_graph_fixture(name);
    let mut drafter = drafter(name, &target);
    let taps = drafter.target_layers().to_vec();
    let mut committed = GRAPH_PROMPT.to_vec();
    let decode = |tokens: &[usize]| {
        let mut kv = graph_caches(&target);
        target
            .forward_batch_with_taps(tokens, 0, &mut kv, &taps)
            .unwrap()
    };
    let seen = decode(&committed);
    drafter.observe_target(0, &committed, &seen.features);
    let mut anchor = argmax(seen.logits.last().unwrap());

    let want = golden(name);
    assert_eq!(want.len(), 6, "{name}");
    for (r, want) in want.iter().enumerate() {
        assert_eq!(anchor, want.anchor, "{name} round {r}: anchor");
        let pos = committed.len();
        if shown {
            let seen = decode(&[&committed[..], &[anchor]].concat());
            drafter.observe_target(pos, &[anchor], &seen.features[pos..]);
        }
        let got = drafter.draft_after(anchor, pos, usize::MAX);
        let tokens: Vec<usize> = got.iter().map(|&(t, _)| t).collect();
        assert_eq!(tokens, want.draft, "{name} round {r}: drafted tokens");
        for (i, (&(_, a), b)) in got.iter().zip(&want.scores).enumerate() {
            assert!(
                (a - b).abs() <= common::tolerance(SCORE_TOL),
                "{name} round {r} draft {i}: logit {a}, libllama's {b}"
            );
        }

        committed.push(anchor);
        committed.extend(&want.draft);
        let kept = pos + 1 + r % (N_MAX + 1);
        if shown {
            let seen = decode(&committed);
            drafter.observe_target(pos + 1, &committed[pos + 1..], &seen.features[pos + 1..]);
            drafter.rollback(kept);
        }
        committed.truncate(kept);
        let seen = decode(&committed);
        if !shown {
            drafter.observe_target(pos, &committed[pos..], &seen.features[pos..]);
        }
        anchor = argmax(seen.logits.last().unwrap());
    }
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

/// Plain greedy decoding of `n` tokens and the loop of `frink run` with the
/// file's own head: both answers, and how many drafts the target kept.
fn plain_and_drafted(name: &str, prompt: &[usize], n: usize) -> (Vec<usize>, Vec<usize>, usize) {
    let target = load_graph_fixture(name);
    let mut plain = Vec::new();
    let mut kv = graph_caches(&target);
    let mut logits = target.forward_batch(prompt, 0, &mut kv).pop().unwrap();
    for pos in (prompt.len()..).take(n) {
        let token = argmax(&logits);
        plain.push(token);
        logits = target.forward_token(token, pos, &mut kv);
    }
    let options = SpeculativeOptions {
        max_new_tokens: n,
        start_pos: 0,
        sampling: SamplingParams::default(),
        seed: 0,
    };
    let mut kv = graph_caches(&target);
    let mut drafter = drafter(name, &target);
    let result = speculative_decode_with(&target, prompt, &mut kv, &mut drafter, &options);
    (plain, result.generated_tokens, result.accepted_tokens)
}

/// Prompts tried until the random head is right about one, so that an
/// accepted block and a rejected one are both rolled past.
fn prompts() -> impl Iterator<Item = Vec<usize>> {
    (0..24).map(|i| (0..6).map(|j| 1 + (i * 7 + j * 11) % 40).collect())
}

fn assert_drafting_is_greedy_decoding() {
    for name in FAMILIES {
        let mut accepted = 0;
        for prompt in prompts() {
            let (plain, drafted, kept) = plain_and_drafted(name, &prompt, 24);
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
        let (again, once) = (again.draft_after(5, pos, 3), once.draft_after(5, pos, 3));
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
    let want = own.draft_after(anchor, GRAPH_PROMPT.len(), N_MAX);
    assert_eq!(want.len(), N_MAX);
    assert_eq!(alone.draft_after(anchor, GRAPH_PROMPT.len(), N_MAX), want);
}
