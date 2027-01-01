//! Gemma 3n on Metal, held to libllama's own Metal build at the pin over the
//! same files: `-ngl 99` with its f16 cache and flash attention left on auto
//! (`fixtures/decode_steps/gemma3n_wide*_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! The layers run on the stacks Gemma 4 runs on, with the steps of the four
//! streams between theirs (`frink_metal::altup`). `gemma3n_wide_q8` is all 22
//! layers stored as a Q8_0 release stores them, `gemma3n_wide` the first 4 in
//! F16 (`scripts/make_gemma3n_fixture.py`, which says how libllama alone chose
//! both).
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::metal_cases::{hold_to_libllamas_metal, whole_and_40_by_20, MetalCase};
use common::{graph_fixture_path, pin_backend, Backend};
use frink_gguf::GgufFile;
use frink_metal::metal_waits_on_this_thread;
use frink_models::gemma4_gguf_loader::load_gemma4_engine;
use frink_models::{Engine, Gemma4Engine};

fn load(name: &str) -> Gemma4Engine {
    pin_backend(Backend::Metal);
    let file = GgufFile::open(graph_fixture_path(name)).expect("fixture opens");
    load_gemma4_engine(&file).expect("fixture loads")
}

/// Limits with tensor units and without, for the prompt's row, the worst of
/// the 32 rows and the median one: twice how far libllama's 64 copies with the
/// last bit of every F32 weight moved are from its answer. Fixed before Frink
/// ran on the goldens.
///
/// They hold on every GPU as they are: twice the spread is what
/// `engine_golden::metal_limit` gives GitHub's virtual Mac too. A prompt fed a
/// token at a time can be within them; [`a_batch_is_one_submission`] catches
/// that.
const CASES: [MetalCase; 10] = [
    MetalCase {
        file: "gemma3n_wide",
        tokens: 12,
        prompt_row: [3.1e-5, 3.1e-5],
        worst_row: [7.6e-5, 7.6e-5],
        median_row: [1.9e-5, 1.9e-5],
    },
    MetalCase {
        file: "gemma3n_wide",
        tokens: 20,
        prompt_row: [4.6e-3, 3.0e-3],
        worst_row: [4.6e-3, 3.0e-3],
        median_row: [1.3e-4, 1.6e-4],
    },
    MetalCase {
        file: "gemma3n_wide",
        tokens: 40,
        prompt_row: [3.8e-3, 3.8e-3],
        worst_row: [3.8e-3, 3.8e-3],
        median_row: [1.3e-4, 1.8e-4],
    },
    MetalCase {
        file: "gemma3n_wide",
        tokens: 230,
        prompt_row: [3.0e-3, 4.3e-3],
        worst_row: [3.0e-3, 4.3e-3],
        median_row: [2.3e-4, 1.9e-4],
    },
    MetalCase {
        file: "gemma3n_wide",
        tokens: 600,
        prompt_row: [4.0e-3, 4.3e-3],
        worst_row: [4.0e-3, 4.3e-3],
        median_row: [1.4e-4, 1.6e-4],
    },
    MetalCase {
        file: "gemma3n_wide_q8",
        tokens: 12,
        prompt_row: [3.6e-3, 3.6e-3],
        worst_row: [3.6e-3, 3.6e-3],
        median_row: [3.8e-4, 3.8e-4],
    },
    MetalCase {
        file: "gemma3n_wide_q8",
        tokens: 20,
        prompt_row: [1.4e-2, 1.3e-2],
        worst_row: [1.4e-2, 1.3e-2],
        median_row: [3.3e-3, 2.5e-3],
    },
    MetalCase {
        file: "gemma3n_wide_q8",
        tokens: 40,
        prompt_row: [1.4e-2, 1.1e-2],
        worst_row: [1.4e-2, 1.8e-2],
        median_row: [1.9e-3, 2.2e-3],
    },
    MetalCase {
        file: "gemma3n_wide_q8",
        tokens: 230,
        prompt_row: [1.2e-2, 1.3e-2],
        worst_row: [1.2e-2, 1.3e-2],
        median_row: [3.1e-3, 2.8e-3],
    },
    MetalCase {
        file: "gemma3n_wide_q8",
        tokens: 600,
        prompt_row: [1.8e-2, 2.2e-2],
        worst_row: [1.8e-2, 2.2e-2],
        median_row: [1.8e-3, 1.9e-3],
    },
];

/// llama.cpp's tokens, and its logits within its own spread. 40 tokens are
/// also fed as two batches of 20, which is the same answer in libllama.
/// 600 are past one batch of 512, in both.
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    let _alone = common::alone();
    hold_to_libllamas_metal(&CASES, load, |spread| spread, whole_and_40_by_20);
}

/// One command buffer and one wait a batch and a decode step, streams and
/// all. A quantized output head is one more, for the prompt's last row.
#[test]
#[ignore = "needs Metal"]
fn a_batch_is_one_submission() {
    let _alone = common::alone();
    for (file, head) in [("gemma3n_wide", 0), ("gemma3n_wide_q8", 1), ("gemma3n", 0)] {
        let engine = load(file);
        let prompt = common::engine_golden::aperiodic_prompt_of(601);
        let waits = |rows: usize| {
            let mut state = engine.new_state();
            frink_core::par::decode_step(None, || {
                let before = metal_waits_on_this_thread();
                assert!(!engine.prefill(&prompt[..rows], 0, &mut state).is_empty());
                let prefill = metal_waits_on_this_thread();
                assert!(!engine
                    .forward_token(prompt[rows], rows, &mut state)
                    .is_empty());
                [prefill - before, metal_waits_on_this_thread() - prefill]
            })
        };
        let want = [[1 + head, 1], [2 + head, 1]];
        assert_eq!([waits(40), waits(600)], want, "{file}");
    }
}
