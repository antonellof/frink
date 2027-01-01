//! Gemma 4's drafter (`gemma4-assistant`) against libllama (ADR 0011): the
//! rounds `tools/oracle/mtp_reference.cpp` runs over a target and its
//! assistant, replayed through [`Gemma4Sequence`]'s tap, and the speculative
//! loop held to plain greedy decoding, with a drafter that is wrong too.
//!
//! The weights are f32 and the configuration the goldens': an f32 cache and
//! flash attention off.

mod common;
#[path = "common/draft_rounds.rs"]
mod draft_rounds;

use frink_models::sampling::usable_row::UnusableRow;
use std::sync::Arc;

use common::{graph_fixture_path, GRAPH_PROMPT};
use draft_rounds::{assert_rounds_are_libllamas, plain_and_drafted, prompts, Target, N_MAX};
use frink_core::kv_store::KvDtype;
use frink_gguf::GgufFile;
use frink_models::gemma4_gguf_loader::load_gemma4_engine;
use frink_models::speculative::Drafter;
use frink_models::{Gemma4Assistant, Gemma4AssistantDrafter, Gemma4Engine};

/// `gemma4_graphs.rs`' reason: an input's last bit can move a GELU by one
/// step of ggml's table, and three drafts feed on each other.
const SCORE_TOL: f32 = 5e-3;

fn target() -> Gemma4Engine {
    common::backend();
    let file = GgufFile::open(graph_fixture_path("gemma4")).expect("fixture opens");
    let mut engine = load_gemma4_engine(&file).expect("fixture loads");
    engine.kv_dtype = KvDtype::F32;
    engine.flash_attn = common::golden_flash_attn();
    engine
}

fn assistant(target: &Gemma4Engine) -> Arc<Gemma4Assistant> {
    let path = graph_fixture_path("gemma4_assistant");
    Arc::new(Gemma4Assistant::load(path, target).expect("loads"))
}

fn drafter(target: &Gemma4Engine) -> Gemma4AssistantDrafter<'_> {
    Gemma4AssistantDrafter::new(assistant(target), target, N_MAX, 0.0)
}

/// Sabotage, each red: the whole window in place of one row less; another
/// position for the tokens after the first; the target's `rope_freqs`; the
/// row `h` again in place of the drafter's own.
#[test]
fn the_rounds_are_libllamas() {
    let target = target();
    let rounds = |shown| {
        let golden = "mtp/gemma4_assistant";
        assert_rounds_are_libllamas(golden, &target, drafter(&target), SCORE_TOL, shown);
    };
    rounds(false);
    // The anchor and the block shown before they are verified.
    rounds(true);
}

/// Sabotage: do not cut the caches in `Gemma4Sequence::undo`; red.
#[test]
fn drafting_is_greedy_decoding() {
    // The goldens' configuration, and the one a run has by default.
    for kv in [KvDtype::F32, KvDtype::F16] {
        let mut target = target();
        if kv == KvDtype::F16 {
            (target.kv_dtype, target.flash_attn) = (kv, Default::default());
        }
        let (mut accepted, mut rounds) = (0, 0);
        for prompt in prompts() {
            let (plain, drafted, kept) = plain_and_drafted(&target, drafter(&target), &prompt, 24);
            assert_eq!(drafted, plain, "{kv:?} {prompt:?}");
            accepted += kept;
            rounds += 1;
        }
        assert!(accepted > 0, "no draft of {rounds} answers was ever right");
    }
}

/// Drafts `N_MAX` tokens of its own, right for the first `right` of them.
struct Told {
    answer: Vec<usize>,
    prompt: usize,
    right: usize,
}

impl Drafter for Told {
    fn propose(
        &mut self,
        history: &[usize],
        _: &[f32],
        max: usize,
    ) -> Result<Vec<usize>, UnusableRow> {
        let done = history.len() - self.prompt;
        let ahead = self.answer.iter().skip(done).take(N_MAX.min(max));
        let block = ahead.enumerate();
        Ok(block
            .map(|(i, &t)| if i < self.right { t } else { (t + 1) % 48 })
            .collect())
    }
}

/// Whatever is drafted, the answer is the target's: blocks that are wrong
/// from the first token on, or from a later one, and blocks that are right.
#[test]
fn a_wrong_drafter_changes_nothing() {
    let target = target();
    let want = target.plain(&GRAPH_PROMPT, 24);
    for right in 0..=N_MAX {
        let told = Told {
            answer: want.clone(),
            prompt: GRAPH_PROMPT.len(),
            right,
        };
        let (_, got, kept) = plain_and_drafted(&target, told, &GRAPH_PROMPT, 24);
        assert_eq!(got, want, "{right} right");
        assert_eq!(kept > 0, right > 0, "{right} right, {kept} kept");
    }
}

/// An assistant beside a target it was not made for is refused, by what
/// does not fit.
#[test]
fn a_target_it_was_not_made_for_is_refused_by_name() {
    let path = graph_fixture_path("gemma4_assistant");
    let refusal = |change: fn(&mut Gemma4Engine)| {
        let mut target = target();
        change(&mut target);
        let refused = Gemma4Assistant::load(&path, &target);
        refused.err().expect("refused").to_string()
    };
    for (change, why) in [
        (
            (|t| t.hp.hidden_dim = 40) as fn(&mut Gemma4Engine),
            "a target width of 32, and the target's is 40",
        ),
        (|t| t.hp.sliding_window = 5, "a sliding window of 4"),
        (
            |t| t.hp.n_kv_heads[2] = 2,
            "a number of K/V heads of [1, 1, 1], and the target's is [1, 2]",
        ),
        (|t| t.hp.head_dim_swa = 16, "a sliding head width of 8"),
        (|t| t.hp.head_dim_full = 8, "a full head width of 16"),
        (|t| t.hp.is_swa[4] = false, "does not end in them"),
        (|t| t.hp.is_swa[5] = true, "does not end in them"),
        (
            |t| {
                std::mem::swap(
                    &mut t.weights.output_head,
                    &mut t.weights.layers[0].attn.q_proj,
                )
            },
            "a vocabulary of 48, and the target's is 16",
        ),
    ] {
        let refused = refusal(change);
        assert!(refused.contains(why), "{refused}");
    }

    let other = Gemma4Assistant::load(graph_fixture_path("gemma4"), &target());
    let refused = other.err().expect("refused").to_string();
    assert!(refused.contains("gemma4-assistant file"), "{refused}");
}

/// The fixture with the first `from` in its bytes made `to`, of one length.
fn patched(name: &str, from: &[u8], to: &[u8]) -> std::path::PathBuf {
    assert_eq!(from.len(), to.len());
    let mut bytes = std::fs::read(graph_fixture_path("gemma4_assistant")).unwrap();
    let at = bytes.windows(from.len()).position(|w| w == from);
    let at = at.unwrap_or_else(|| panic!("{name}: not in the fixture"));
    bytes[at..at + to.len()].copy_from_slice(to);
    let dir = std::env::temp_dir();
    let path = dir.join(format!(
        "frink_assistant_{}_{name}.gguf",
        std::process::id()
    ));
    std::fs::write(&path, bytes).unwrap();
    path
}

/// What llama.cpp's loader throws on is refused here too, by name.
#[test]
fn a_file_llama_cpp_does_not_load_is_refused_by_name() {
    let target = target();
    let refusal = |path: std::path::PathBuf| {
        let refused = Gemma4Assistant::load(&path, &target);
        let _ = std::fs::remove_file(&path);
        refused.err().expect("refused").to_string()
    };
    for key in [
        "attention.layer_norm_rms_epsilon",
        "attention.key_length_swa",
        "attention.value_length_swa",
        "attention.sliding_window_pattern",
        "embedding_length_out",
        "nextn_predict_layers",
    ] {
        let mut other = key.to_string().into_bytes();
        *other.last_mut().unwrap() = b'?';
        let refused = refusal(patched(key, key.as_bytes(), &other));
        assert!(refused.contains(key), "{key}: {refused}");
    }

    // A u32 is its type, 4, and its value.
    let number = |key: &str, value: u32| {
        [key.as_bytes(), &4u32.to_le_bytes(), &value.to_le_bytes()].concat()
    };
    for (key, from, to, why) in [
        ("nextn_predict_layers", 3, 2, "is 2 of 3 blocks"),
        ("embedding_length_out", 32, 24, "the file's own width"),
        ("attention.value_length", 16, 8, "not the key length 16"),
        ("attention.value_length_swa", 8, 4, "not the key length 8"),
        ("attention.sliding_window", 4, 1, "less than 2"),
        ("feed_forward_length", 40, 48, "ffn_gate.weight is 40 by 24"),
    ] {
        let refused = refusal(patched(key, &number(key, from), &number(key, to)));
        assert!(refused.contains(why), "{key}: {refused}");
    }

    for (tensor, other, why) in [
        (
            "blk.1.layer_output_scale.weight",
            "blk.1.layer_output_scalf.weight",
            "layer_output_scale.weight is absent",
        ),
        (
            "rope_freqs.weight",
            "rope_freqz.weight",
            "rope_freqs.weight is absent",
        ),
        (
            "nextn.pre_projection",
            "nextn.pre_projectiom",
            "nextn.pre_projection",
        ),
    ] {
        let refused = refusal(patched(tensor, tensor.as_bytes(), other.as_bytes()));
        assert!(refused.contains(why), "{tensor}: {refused}");
    }

    let masked = Gemma4Assistant::load(graph_fixture_path("gemma4_assistant_masked"), &target);
    let refused = masked.err().expect("refused").to_string();
    assert!(refused.contains("masked_embd_centroids"), "{refused}");
}
