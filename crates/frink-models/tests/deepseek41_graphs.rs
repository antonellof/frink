//! DeepSeek-V4.1 (`src/models/deepseek41.cpp`) at the pin, checked
//! against llama.cpp itself, on the DeepSeek-V4 engine
//! (`frink_models::models::{deepseek4, deepseek41}`).
//!
//! # Where the numbers come from
//!
//! `fixtures/decode_steps/deepseek41*.txt` are libllama's greedy 32-step
//! decode (`scripts/gptoss_reference_logits.cpp`, CPU, F32 KV, flash
//! attention off, the last prompt token's logits the only ones asked
//! for); `tools/oracle/goldens.tsv` holds the commands. The fixtures are
//! `scripts/make_deepseek41_fixture.py`'s.
//!
//! The layers past the last one that holds compressed rows run only the
//! tokens the batch's last position can see, so the answer depends on
//! where a prompt's batches end: one golden per split that gives an
//! answer of its own.

mod common;
use common::deepseek4::{
    assert_batches_match_llama, assert_matches_llama, greedy, load, long_prompt, read_golden,
    worst_rows, STEPS,
};
use common::{tolerance, GRAPH_PROMPT};
use frink_models::Engine;

/// f32 accumulation order only.
const TOL: f32 = 2e-4;

#[test]
fn deepseek41_matches_llama_cpp_prefill_and_greedy_decode() {
    assert_matches_llama("deepseek41", "deepseek41", &GRAPH_PROMPT, None, TOL);
}

#[test]
fn deepseek41_matches_llama_cpp_on_a_prompt_cut_at_its_last_layers() {
    assert_matches_llama("deepseek41_long", "deepseek41", &long_prompt(), None, TOL);
}

/// Every token its own batch: each runs every layer, so nothing is cut.
#[test]
fn deepseek41_matches_llama_cpp_one_token_at_a_time() {
    let batches = [1; 230];
    assert_batches_match_llama(
        "deepseek41_long_by_one",
        "deepseek41",
        &long_prompt(),
        &batches,
        None,
        TOL,
    );
}

/// A last batch shorter than the window: its tokens see rows the batch
/// before kept for its own last position.
#[test]
fn deepseek41_matches_llama_cpp_when_the_last_batch_is_short() {
    assert_batches_match_llama(
        "deepseek41_long_227_3",
        "deepseek41",
        &long_prompt(),
        &[227, 3],
        None,
        TOL,
    );
}

/// The three answers differ by far more than the tolerance, so a frink
/// that ignored the cut, or cut where the ubatch ends, would fail one of
/// the tests above.
#[test]
fn the_goldens_of_different_splits_are_different_answers() {
    let first = |name: &str| read_golden(name).logits.swap_remove(0);
    let (one, each, short) = (
        first("deepseek41_long"),
        first("deepseek41_long_by_one"),
        first("deepseek41_long_227_3"),
    );
    for (a, b) in [(&one, &each), (&one, &short), (&each, &short)] {
        assert!(worst_rows(std::slice::from_ref(a), std::slice::from_ref(b)) > 100.0 * TOL);
    }
}

/// A token kept for the batch's last position has a window of its own
/// behind it, so an earlier boundary changes nothing from a last batch of
/// two windows less one token on: not the pairs pooled across it, the
/// n-grams hashed across it, nor the rows it left. One token fewer and
/// the first kept token sees a row of the batch before. libllama's own
/// answers move by 0 at 15 and by 0.48 at 14.
#[test]
fn an_earlier_batch_boundary_changes_nothing_two_windows_back() {
    let engine = load("deepseek41", None);
    let prompt = long_prompt();
    let golden = read_golden("deepseek41_long");
    let worst = |batches: &[usize], steps: usize| {
        let rows = greedy(&engine, &prompt, batches, steps);
        worst_rows(&rows, &golden.logits[..steps])
    };
    for batches in [vec![100, 130], vec![101, 129], vec![1, 2, 212, 15]] {
        let worst = worst(&batches, STEPS);
        assert!(worst < tolerance(TOL), "{batches:?}: {worst:e}");
    }
    assert!(worst(&[216, 14], 1) > 0.1);
}

/// The n-gram of a batch's first tokens reaches into the batches before.
/// Every split of six tokens, which are within one window: no layer leaves
/// any of them out.
#[test]
fn a_split_inside_an_n_gram_changes_nothing() {
    let engine = load("deepseek41", None);
    let golden = read_golden("deepseek41");
    for cuts in 0..32u32 {
        let mut batches = vec![1];
        for at in 0..5 {
            match cuts & (1 << at) {
                0 => *batches.last_mut().expect("one") += 1,
                _ => batches.push(1),
            }
        }
        let rows = greedy(&engine, &golden.prompt, &batches, STEPS);
        let worst = worst_rows(&rows, &golden.logits);
        assert!(worst < tolerance(TOL), "{batches:?}: {worst:e}");
    }
}

/// A sequence cannot go on from an earlier place: the tokens that n-gram
/// needs are gone.
#[test]
#[should_panic(expected = "are fed in order")]
fn a_sequence_taken_back_is_stopped() {
    let engine = load("deepseek41", None);
    let mut state = engine.new_state();
    engine.prefill(&GRAPH_PROMPT, 0, &mut state);
    engine.prefill(&GRAPH_PROMPT[4..], 4, &mut state);
}

/// `-b` is where a prompt's batches end: an engine told 227 gives the
/// answer of the batches `227,3`.
#[test]
fn the_engines_batch_size_is_llama_cpps() {
    let mut engine = load("deepseek41", None);
    assert_eq!(engine.n_batch, 2048);
    engine.n_batch = 227;
    let rows = greedy(&engine, &long_prompt(), &[230], STEPS);
    let golden = read_golden("deepseek41_long_227_3");
    assert!(worst_rows(&rows, &golden.logits) < tolerance(TOL));
}

/// Streaming decides where an expert's bytes come from and nothing else:
/// with a store below one layer's experts the logits are the resident
/// ones to the bit.
#[test]
fn a_small_expert_store_answers_bit_for_bit() {
    for name in ["deepseek41_q8", "deepseek41_mxfp4"] {
        let resident = load(name, None);
        assert!(resident.expert_store().is_none());
        let prompt = long_prompt();
        let want = greedy(&resident, &prompt, &[230], 12);
        let layers = &resident.weights.layers;
        let layer = |l: usize| -> usize {
            let moe = &layers[l].moe.routed;
            (0..4).map(|e| moe.expert_bytes(e)).sum()
        };
        let total: usize = (0..layers.len()).map(layer).sum();
        let streamed = load(name, Some(total as u64 / 12));
        assert_eq!(greedy(&streamed, &prompt, &[230], 12), want, "{name}");
        let stats = streamed.expert_store().expect("streamed").stats();
        assert!(stats.evictions > 0, "{name}: {stats:?}");
    }
}
