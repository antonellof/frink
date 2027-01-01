//! DFlash drafts against libllama (ADR 0011): the same greedy rounds
//! `scripts/dflash_reference.cpp` runs, replayed through frink's
//! target taps and `DFlashDrafter`, and the speculative loop with a
//! DFlash draft held to plain greedy decoding.
//!
//! The goldens are `tests/fixtures/dflash/*.txt`, written by libllama
//! (`tools/oracle/goldens.tsv`, kind `dflash`). Each round pins the
//! anchor, the drafted tokens and the score each was chosen on, so the
//! injection, the convolution, the block attention and the selector
//! are all inside what is compared.

mod common;

use common::{argmax, graph_caches, graph_fixture_path, load_graph_fixture, GRAPH_PROMPT};
use frink_models::decoder::KvWindowPolicy;
use frink_models::dflash::{DFlashDraft, DFlashDrafter, DFlashError};
use frink_models::sampling::SamplingParams;
use frink_models::speculative::{speculative_decode_with, Drafter, SpeculativeOptions};
use frink_models::Decoder;

/// The lattice scores are sums of a dozen f32 products over a few
/// layers; libllama's and frink's reductions differ in order.
const SCORE_TOL: f32 = 2e-3;

struct Round {
    anchor: usize,
    draft: Vec<usize>,
    scores: Vec<f32>,
}

fn golden(name: &str) -> Vec<Round> {
    let path = format!(
        "{}/tests/fixtures/dflash/{name}.txt",
        env!("CARGO_MANIFEST_DIR")
    );
    let text = std::fs::read_to_string(&path).expect("golden exists");
    text.lines()
        .filter(|l| l.starts_with("round"))
        .map(|l| {
            let (head, scores) = l.split_once(" scores").expect("scores");
            let (head, draft) = head.split_once(" draft").expect("draft");
            let anchor = head.rsplit(' ').next().unwrap().parse().unwrap();
            Round {
                anchor,
                draft: draft
                    .split_whitespace()
                    .map(|v| v.parse().unwrap())
                    .collect(),
                scores: scores
                    .split_whitespace()
                    .map(|v| v.parse().unwrap())
                    .collect(),
            }
        })
        .collect()
}

fn draft(name: &str) -> Result<DFlashDraft, DFlashError> {
    let file = frink_gguf::GgufFile::open(graph_fixture_path(name)).expect("fixture opens");
    DFlashDraft::load(&file).map(|d| d.with_flash_attn(common::golden_flash_attn()))
}

/// `dflash_reference.cpp`'s loop, step for step.
fn replay(target: &Decoder, drafter: &mut DFlashDrafter<&Decoder>, rounds: usize) -> Vec<Round> {
    let layers = drafter.target_layers().to_vec();
    let mut caches = graph_caches(target);
    let prompt = GRAPH_PROMPT.to_vec();
    let t = target
        .forward_batch_with_taps(&prompt, 0, &mut caches, &layers)
        .unwrap();
    drafter.observe_target(0, &prompt, &t.features);
    let mut anchor = argmax(t.logits.last().unwrap());
    let mut committed = prompt.len();
    let mut out = Vec::new();
    for _ in 0..rounds {
        let block = drafter.draft_block(anchor, usize::MAX).unwrap();
        let draft: Vec<usize> = block.iter().map(|&(t, _)| t).collect();
        out.push(Round {
            anchor,
            draft: draft.clone(),
            scores: block.iter().map(|&(_, s)| s).collect(),
        });
        let mut verify = vec![anchor];
        verify.extend_from_slice(&draft);
        let t = target
            .forward_batch_with_taps(&verify, committed, &mut caches, &layers)
            .unwrap();
        let accepted = draft
            .iter()
            .zip(&t.logits)
            .take_while(|(&d, l)| argmax(l) == d)
            .count();
        let next = argmax(&t.logits[accepted]);
        target.truncate_kv(&mut caches, committed + 1 + accepted);
        drafter.observe_target(committed, &verify[..=accepted], &t.features[..=accepted]);
        committed += 1 + accepted;
        anchor = next;
    }
    out
}

fn assert_matches_libllama(draft_fixture: &str, golden_name: &str) {
    assert_rounds_match(draft_fixture, golden_name, 4, 0.0);
}

fn assert_rounds_match(draft_fixture: &str, golden_name: &str, n_max: usize, p_min: f32) {
    let target = load_graph_fixture("dflash_target");
    assert_target_rounds_match(&target, draft_fixture, golden_name, n_max, p_min);
}

fn assert_target_rounds_match(
    target: &Decoder,
    draft_fixture: &str,
    golden_name: &str,
    n_max: usize,
    p_min: f32,
) {
    let draft = draft(draft_fixture).unwrap();
    let mut drafter = DFlashDrafter::new(draft, target, n_max, p_min).unwrap();
    let want = golden(golden_name);
    let got = replay(target, &mut drafter, want.len());
    for (r, (g, w)) in got.iter().zip(&want).enumerate() {
        assert_eq!(g.anchor, w.anchor, "{golden_name} round {r}: anchor");
        assert_eq!(g.draft, w.draft, "{golden_name} round {r}: drafted tokens");
        for (i, (a, b)) in g.scores.iter().zip(&w.scores).enumerate() {
            assert!(
                (a - b).abs() <= common::tolerance(SCORE_TOL),
                "{golden_name} round {r} position {i}: score {a} vs libllama {b}"
            );
        }
    }
}

#[test]
fn dflash2_rounds_match_libllama() {
    assert_matches_libllama("dflash2_draft", "dflash2_draft");
}

#[test]
fn dflash1_rounds_match_libllama() {
    assert_matches_libllama("dflash1_draft", "dflash1_draft");
}

#[test]
fn dflash2_with_a_sliding_window_matches_libllama() {
    assert_matches_libllama("dflash2_swa_draft", "dflash2_swa_draft");
}

/// A target that norms its embeddings and scales and caps its logits
/// (`muse-glimmer.cpp:69,186-193`). The draft borrows the embedding rows
/// and the output head as the file has them (`dflash.cpp:332-352`), and
/// does none of the three.
///
/// Sabotage: in `DFlashDraft::token_row`, RMS-norm the target's row; red.
#[test]
fn a_muse_glimmer_target_drafts_as_libllama_does() {
    assert_muse_glimmer_matches_libllama();
}

fn assert_muse_glimmer_matches_libllama() {
    let mut target = load_graph_fixture("muse_glimmer");
    // `dflash_reference.cpp` takes back a whole block of 4, further than
    // a cache evicting behind this fixture's window of 3 can go.
    target.kv_window = KvWindowPolicy::off();
    let name = "muse_glimmer_draft";
    assert_target_rounds_match(&target, "dflash2_swa_draft", name, 4, 0.0);
}

/// And the answer is the one without a draft, with every row kept and with
/// the caches evicting behind the window, where the loop drafts no more
/// than they can take back.
///
/// Sabotage: in `speculative_decode_with`, leave `rollback` out of
/// `draft_budget`; red.
#[test]
fn a_muse_glimmer_answer_is_the_same_with_a_draft() {
    let mut target = load_graph_fixture("muse_glimmer");
    for policy in [KvWindowPolicy::off(), KvWindowPolicy::on()] {
        target.kv_window = policy;
        let mut accepted = 0;
        for first in 3..19 {
            let prompt = [first, 7, 11, 19, 23, 5];
            let (plain, spec, kept) =
                plain_and_speculative(&target, "dflash2_swa_draft", &prompt, 40);
            assert_eq!(spec, plain, "{policy:?}, prompt {prompt:?}");
            accepted += kept;
        }
        assert!(accepted > 0, "{policy:?}: no draft was ever accepted");
    }
}

/// A bias on every attention projection (K's reaching the shared V of
/// layer 1), no QK norm, `fc_norm` on each target layer's slice, and the
/// erf GELU (`dflash.cpp:16-20,180-189,284-288`).
#[test]
fn a_biased_draft_without_qk_norms_matches_libllama() {
    assert_matches_libllama("dflash1_biased_draft", "dflash1_biased_draft");
}

/// A sigmoid gate per head, the tanh GELU, and a `rope_pattern` that
/// leaves layer 1 unrotated (`dflash.cpp:97,550-565`).
#[test]
fn a_gated_draft_with_a_rope_pattern_matches_libllama() {
    assert_matches_libllama("dflash1_gated_draft", "dflash1_gated_draft");
}

/// `gelu` is the exact form and `gelu_pytorch_tanh` the approximation
/// (`dflash.cpp:16-20`). They are closer together than [`SCORE_TOL`], so
/// the goldens do not tell one from the other.
#[test]
fn each_gelu_spelling_is_its_own_activation() {
    use frink_moe::GluAct;
    let act = |name| draft(name).unwrap().config().act;
    assert_eq!(act("dflash1_biased_draft"), GluAct::GegluErf);
    assert_eq!(act("dflash1_gated_draft"), GluAct::Geglu);
    assert_eq!(act("dflash1_draft"), GluAct::Swiglu);
}

/// `selector_softcap_after_correction`: the cap bounds the selector's
/// scores, not the logits (`dflash2.cpp:180`).
#[test]
fn a_softcap_on_the_selector_scores_matches_libllama() {
    assert_matches_libllama("dflash2_softcap_draft", "dflash2_softcap_draft");
}

/// The Markov head chained from the anchor's own row, which drafts a token
/// more than the block has masks (`dspark.cpp:259-498`).
///
/// Sabotage: in `MarkovHead::walk`, bias every row by the anchor; red.
#[test]
fn dspark_rounds_match_libllama() {
    assert_rounds_match("dspark_confidence_draft", "dspark_confidence_draft", 9, 0.0);
}

/// `--spec-draft-p-min` on a DSpark draft is held against its confidence
/// head, and cuts these rounds at 0, 1, 2 and 5 tokens.
///
/// Sabotage: in `ConfidenceHead::at`, drop the bias; red.
#[test]
fn a_dspark_draft_ends_where_its_confidence_does() {
    let name = "dspark_confidence_cut";
    assert_rounds_match("dspark_confidence_draft", name, 9, 0.3);
    let lengths: std::collections::BTreeSet<usize> =
        golden(name).iter().map(|r| r.draft.len()).collect();
    assert_eq!(lengths.into_iter().collect::<Vec<_>>(), [0, 1, 2, 5]);
}

/// `sample_from_anchor` false, a reduced vocabulary with an output head of
/// its own, a bias on the Markov head and a norm on every embedding.
///
/// Sabotage: in `MarkovHead::walk`, leave out `bias`; red.
#[test]
fn a_dspark_draft_of_a_reduced_vocabulary_matches_libllama() {
    assert_rounds_match("dspark_bonus_draft", "dspark_bonus_draft", 9, 0.0);
}

/// An embedding per masked slot, the token norm on the anchor alone, and
/// the anchor's window for the whole block (`dspark.cpp:193-224,528`).
///
/// Sabotage: in `block_forward`, set `seen_from` to `b`; red.
#[test]
fn a_dspark_draft_with_mask_rows_matches_libllama() {
    assert_rounds_match("dspark_masks_draft", "dspark_masks_draft", 9, 0.0);
}

/// As `common_speculative_impl_draft_dspark` refuses it.
#[test]
fn a_probability_without_a_confidence_head_is_refused() {
    let target = load_graph_fixture("dflash_target");
    let draft = draft("dspark_bonus_draft").unwrap();
    let err = DFlashDrafter::new(draft, &target, 4, 0.5).err().unwrap();
    assert!(err.to_string().contains("--spec-draft-p-min 0"), "{err}");
}

/// What another graph reads is refused by the name of the thing, on a file
/// frink otherwise runs.
#[test]
fn a_draft_frink_would_misread_is_refused_by_name() {
    use frink_gguf::GgufValue;
    for (key, value, why) in [
        (
            "dflash.target_feature_tap",
            GgufValue::String("attn_input".into()),
            "attn_input",
        ),
        (
            "dflash.has_markov_context",
            GgufValue::Bool(true),
            "recurrent Markov head",
        ),
    ] {
        let path = graph_fixture_path("dspark_confidence_draft");
        let mut file = frink_gguf::GgufFile::open(path).unwrap();
        file.metadata.insert(key.into(), value);
        let err = DFlashDraft::load(&file).err().expect("refused");
        assert!(err.to_string().contains(why), "{err}");
    }
}

/// A prompt on which the random fixture draft is right at least once
/// in 40 greedy tokens. On [`GRAPH_PROMPT`] it never is, and a test of
/// speculation that accepts nothing has not tested acceptance.
const ACCEPTING_PROMPT: [usize; 6] = [21, 22, 11, 16, 47, 20];

/// Plain greedy decoding of `n` tokens after `prompt`, and the
/// speculative loop with the draft over the same tokens: both outputs
/// and the drafted tokens the target accepted.
fn plain_and_speculative(
    target: &Decoder,
    draft_fixture: &str,
    prompt: &[usize],
    n: usize,
) -> (Vec<usize>, Vec<usize>, usize) {
    let mut plain = Vec::new();
    let mut caches = graph_caches(target);
    let mut logits = target.forward_batch(prompt, 0, &mut caches).pop().unwrap();
    for pos in (prompt.len()..).take(n) {
        let t = argmax(&logits);
        plain.push(t);
        logits = target.forward_token(t, pos, &mut caches);
    }

    let mut drafter = DFlashDrafter::new(draft(draft_fixture).unwrap(), target, 4, 0.0).unwrap();
    let mut caches = graph_caches(target);
    let result = speculative_decode_with(
        target,
        prompt,
        &mut caches,
        &mut drafter,
        &SpeculativeOptions {
            max_new_tokens: n,
            start_pos: 0,
            sampling: SamplingParams::default(),
            seed: 0,
        },
    )
    .unwrap();
    (plain, result.generated_tokens, result.accepted_tokens)
}

/// The point of speculation: with a DFlash draft the target's greedy
/// output is token for token the output without one. Checked over
/// enough tokens that blocks are both accepted and rejected.
#[test]
fn speculative_decoding_with_a_dflash_draft_is_greedy_decoding() {
    let target = load_graph_fixture("dflash_target");
    let n = 40;
    let (plain, spec, accepted) =
        plain_and_speculative(&target, "dflash2_draft", &ACCEPTING_PROMPT, n);
    assert_eq!(spec, plain);
    assert!(
        accepted > 0,
        "every block was rejected, so the loop never exercised an accepted draft"
    );
}

/// The same on Metal, where a rejected block must also rewind the
/// device KV arena (`Decoder::truncate_kv`): rolling back only the
/// host cache, whose rows Metal prefill leaves as placeholders, made
/// the next verify rebuild the arena from them, and the output left the
/// greedy path two tokens in.
///
/// `cargo test -p frink-models --features metal --test dflash_graphs -- --ignored --exact metal_speculation_rewinds_the_device_kv`
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_speculation_rewinds_the_device_kv() {
    #[cfg(not(feature = "metal"))]
    eprintln!("skip: built without --features metal");
    #[cfg(feature = "metal")]
    {
        common::pin_backend(common::Backend::Metal);
        let target = load_graph_fixture("dflash_target");
        let (plain, spec, accepted) =
            plain_and_speculative(&target, "dflash2_draft", &ACCEPTING_PROMPT, 48);
        assert_eq!(spec, plain);
        assert!(
            accepted > 0,
            "no block was accepted, so nothing was rolled back past"
        );
    }
}

/// The features a draft reads come from a target on the device here, and
/// the rounds are the CPU's.
///
/// Sabotage: in `replay`, truncate the host caches alone; red.
///
/// `cargo test -p frink-models --features metal --test dflash_graphs -- --ignored`
#[test]
#[ignore = "needs Apple Metal GPU"]
fn metal_targets_draft_as_libllama_does() {
    #[cfg(not(feature = "metal"))]
    eprintln!("skip: built without --features metal");
    #[cfg(feature = "metal")]
    {
        common::pin_backend(common::Backend::Metal);
        assert_matches_libllama("dflash1_draft", "dflash1_draft");
        assert_matches_libllama("dflash2_draft", "dflash2_draft");
        assert_muse_glimmer_matches_libllama();
        for (draft, golden, p_min) in [
            ("dspark_confidence_draft", "dspark_confidence_draft", 0.0),
            ("dspark_confidence_draft", "dspark_confidence_cut", 0.3),
            ("dspark_bonus_draft", "dspark_bonus_draft", 0.0),
            ("dspark_masks_draft", "dspark_masks_draft", 0.0),
        ] {
            assert_rounds_match(draft, golden, 9, p_min);
        }
    }
}

#[test]
fn a_draft_whose_width_differs_from_the_target_is_refused_by_name() {
    // The maincoder fixture is 24 wide; the draft reads 32-wide rows.
    let other = load_graph_fixture("maincoder");
    let err = DFlashDrafter::new(draft("dflash2_draft").unwrap(), &other, 4, 0.0)
        .err()
        .expect("refused");
    assert!(err.to_string().contains("does not fit its target"), "{err}");
}

#[test]
fn a_target_is_not_a_draft() {
    let err = draft("dflash_target").err().expect("refused");
    assert!(err.to_string().contains("not a DFlash draft"), "{err}");
}
