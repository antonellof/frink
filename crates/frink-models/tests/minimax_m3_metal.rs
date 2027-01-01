//! MiniMax-M3 on Metal, held to libllama's own Metal build at the pin over the
//! same files: `-ngl 99` with its f16 cache and flash attention left on auto
//! (`fixtures/decode_steps/minimax_m3_wide*_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! Each K/V head chooses the blocks it reads (`frink_metal::grouped_attn`): 12
//! tokens are the 3 blocks it keeps, every longer prompt is more. 600 tokens
//! are 192 blocks with the padding, which ggml-metal ranks with its radix
//! select, the others 64, which it sorts. `minimax_m3_wide` is in F16,
//! `minimax_m3_wide_q8` in Q8_0 (`scripts/make_minimax_m3_fixture.py`, which
//! says how libllama alone chose both).
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::metal_cases::{hold_to_libllamas_metal, whole_and_40_by_20, MetalCase};
use common::{pin_backend, Backend};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_metal::metal_waits_on_this_thread;
use frink_models::{Engine, MlaDsaEngine};

fn load(name: &str) -> MlaDsaEngine {
    pin_backend(Backend::Metal);
    let engine = common::mla_dsa::load(name).expect("loads");
    assert_eq!(engine.device_refusal(), None, "{name}");
    assert!(engine.new_state().on_device(), "{name}");
    engine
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
        file: "minimax_m3_wide",
        tokens: 12,
        prompt_row: [2.4e-3, 2.4e-3],
        worst_row: [6.3e-3, 6.3e-3],
        median_row: [3.3e-3, 3.3e-3],
    },
    MetalCase {
        file: "minimax_m3_wide",
        tokens: 20,
        prompt_row: [2.1e-2, 9.7e-3],
        worst_row: [2.1e-2, 9.7e-3],
        median_row: [7.0e-3, 4.2e-3],
    },
    MetalCase {
        file: "minimax_m3_wide",
        tokens: 40,
        prompt_row: [1.9e-2, 2.8e-2],
        worst_row: [1.9e-2, 2.8e-2],
        median_row: [7.4e-3, 7.5e-3],
    },
    MetalCase {
        file: "minimax_m3_wide",
        tokens: 230,
        prompt_row: [2.7e-2, 3.7e-2],
        worst_row: [2.7e-2, 3.7e-2],
        median_row: [9.4e-3, 1.0e-2],
    },
    MetalCase {
        file: "minimax_m3_wide",
        tokens: 600,
        prompt_row: [2.6e-2, 3.2e-2],
        worst_row: [2.7e-2, 3.2e-2],
        median_row: [9.0e-3, 9.5e-3],
    },
    MetalCase {
        file: "minimax_m3_wide_q8",
        tokens: 12,
        prompt_row: [9.2e-3, 9.2e-3],
        worst_row: [9.2e-3, 9.2e-3],
        median_row: [1.8e-3, 1.8e-3],
    },
    MetalCase {
        file: "minimax_m3_wide_q8",
        tokens: 20,
        prompt_row: [1.2e-2, 1.8e-2],
        worst_row: [1.2e-2, 2.3e-2],
        median_row: [4.0e-3, 7.3e-3],
    },
    MetalCase {
        file: "minimax_m3_wide_q8",
        tokens: 40,
        prompt_row: [1.5e-2, 3.1e-2],
        worst_row: [1.5e-2, 3.1e-2],
        median_row: [4.4e-3, 8.5e-3],
    },
    MetalCase {
        file: "minimax_m3_wide_q8",
        tokens: 230,
        prompt_row: [1.9e-2, 3.1e-2],
        worst_row: [1.9e-2, 3.1e-2],
        median_row: [6.1e-3, 1.1e-2],
    },
    MetalCase {
        file: "minimax_m3_wide_q8",
        tokens: 600,
        prompt_row: [2.0e-2, 2.5e-2],
        worst_row: [2.0e-2, 2.5e-2],
        median_row: [8.9e-3, 1.3e-2],
    },
];

/// llama.cpp's tokens, and its logits within its own spread. 40 tokens are
/// also fed as two batches of 20, which is the same answer in libllama.
/// 600 are past one batch of 512, in both.
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    hold_to_libllamas_metal(&CASES, load, |spread| spread, whole_and_40_by_20);
}

/// An engine set up otherwise than the device runs it is the host's, by name:
/// without flash attention every layer reads the whole history, and an f32
/// cache has other bits than the device's.
#[test]
#[ignore = "needs Metal"]
fn what_the_device_does_not_run_is_the_hosts_by_name() {
    let mut engine = load("minimax_m3");
    let refused = |engine: &MlaDsaEngine, why: &str| {
        let said = engine.device_refusal().expect("a refusal");
        assert!(said.contains(why), "{said}");
        assert!(!engine.new_state().on_device(), "{why}");
        let noted = engine.notes().iter().filter(|n| n.contains(why)).count();
        assert_eq!(noted, 1, "{why}");
    };
    engine.flash_attn = FlashAttn::Off;
    refused(&engine, "flash attention, which is off (-fa)");
    engine.flash_attn = FlashAttn::Auto;
    engine.kv_dtype = KvDtype::F32;
    refused(&engine, "the K/V store is not f16");
}

/// One command buffer and one wait a batch and a decode step, the choice of
/// blocks included; a prompt past one ubatch is two.
#[test]
#[ignore = "needs Metal"]
fn a_batch_is_one_submission() {
    for file in ["minimax_m3_wide", "minimax_m3_wide_q8", "minimax_m3"] {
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
        assert_eq!([waits(40), waits(600)], [[1, 1], [2, 1]], "{file}");
    }
}
