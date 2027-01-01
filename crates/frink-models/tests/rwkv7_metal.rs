//! RWKV-7 on Metal, held to libllama's own Metal build at the pin over the
//! same files: `-ngl 99`, with tensor units and without
//! (`fixtures/decode_steps/*rwkv7_gpu*_metal_*.txt`, `tools/oracle/goldens.tsv`).
//!
//! Three layers of three heads, whose low-rank terms are as wide as a real
//! file's: `rwkv7_gpu` and `arwkv7_gpu` in F16, the `_q8` ones in Q8_0.
//! `arwkv7_gpu` has neither the gate nor the group norm
//! (`scripts/make_rwkv7_fixture.py`, which says how libllama alone chose all).
//!
//! Such an answer is the host's too, or a prompt's fed token by token, so the
//! waits are counted.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::{aperiodic_prompt_of, metal_limit};
use common::metal_cases::{hold_pieces_to_libllamas_metal, hold_to_libllamas_metal, MetalCase};
use common::{device_run, pin_backend, Backend};
use frink_metal::metal_encode_stats;
use frink_models::{Engine, RwkvEngine};

const FILES: [&str; 4] = ["rwkv7_gpu", "rwkv7_gpu_q8", "arwkv7_gpu", "arwkv7_gpu_q8"];

/// Held by every test: one counts the process's dispatches.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn alone() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

/// The file as a run loads it, whose sequences are on the device.
fn load(name: &str) -> RwkvEngine {
    pin_backend(Backend::Metal);
    let engine = common::rwkv7::load(name);
    assert_eq!(engine.device_refusal(), None, "{name}");
    assert!(engine.new_state().on_device(), "{name}");
    engine
}

/// How far libllama's 64 copies with the last bit of every F32 weight moved
/// are from its answer, with tensor units and without: the prompt's row, the
/// worst of the 32 rows and the median one, each prompt whole. These are the
/// limits themselves, not twice them, and were fixed before the device had a
/// kernel for the model. On GitHub's virtual Mac they are doubled.
const CASES: [MetalCase; 16] = [
    MetalCase {
        file: "rwkv7_gpu",
        tokens: 12,
        prompt_row: [3.8e-4, 4.5e-4],
        worst_row: [3.8e-4, 4.5e-4],
        median_row: [6.2e-5, 5.2e-5],
    },
    MetalCase {
        file: "rwkv7_gpu",
        tokens: 20,
        prompt_row: [3.7e-3, 4.2e-3],
        worst_row: [3.7e-3, 4.2e-3],
        median_row: [4.4e-4, 4.1e-4],
    },
    MetalCase {
        file: "rwkv7_gpu",
        tokens: 40,
        prompt_row: [3.5e-3, 4.1e-3],
        worst_row: [3.5e-3, 4.1e-3],
        median_row: [5.4e-4, 6.2e-4],
    },
    MetalCase {
        file: "rwkv7_gpu",
        tokens: 600,
        prompt_row: [5.4e-3, 5.2e-3],
        worst_row: [5.4e-3, 5.2e-3],
        median_row: [6.0e-4, 5.7e-4],
    },
    MetalCase {
        file: "rwkv7_gpu_q8",
        tokens: 12,
        prompt_row: [4.7e-4, 5.0e-4],
        worst_row: [4.9e-4, 5.6e-4],
        median_row: [5.6e-5, 9.4e-5],
    },
    MetalCase {
        file: "rwkv7_gpu_q8",
        tokens: 20,
        prompt_row: [3.8e-3, 3.8e-3],
        worst_row: [3.8e-3, 3.8e-3],
        median_row: [4.8e-4, 5.3e-4],
    },
    MetalCase {
        file: "rwkv7_gpu_q8",
        tokens: 40,
        prompt_row: [3.9e-3, 4.3e-3],
        worst_row: [3.9e-3, 4.3e-3],
        median_row: [5.9e-4, 5.2e-4],
    },
    MetalCase {
        file: "rwkv7_gpu_q8",
        tokens: 600,
        prompt_row: [3.4e-3, 3.5e-3],
        worst_row: [3.4e-3, 3.5e-3],
        median_row: [5.5e-4, 5.8e-4],
    },
    MetalCase {
        file: "arwkv7_gpu",
        tokens: 12,
        prompt_row: [3.2e-4, 3.0e-4],
        worst_row: [3.2e-4, 3.0e-4],
        median_row: [2.3e-5, 3.0e-5],
    },
    MetalCase {
        file: "arwkv7_gpu",
        tokens: 20,
        prompt_row: [2.4e-3, 4.1e-3],
        worst_row: [2.4e-3, 4.1e-3],
        median_row: [2.5e-4, 2.5e-4],
    },
    MetalCase {
        file: "arwkv7_gpu",
        tokens: 40,
        prompt_row: [3.2e-3, 2.7e-3],
        worst_row: [3.2e-3, 2.7e-3],
        median_row: [3.3e-4, 3.6e-4],
    },
    MetalCase {
        file: "arwkv7_gpu",
        tokens: 600,
        prompt_row: [5.2e-3, 5.7e-3],
        worst_row: [5.2e-3, 5.7e-3],
        median_row: [3.1e-4, 3.2e-4],
    },
    MetalCase {
        file: "arwkv7_gpu_q8",
        tokens: 12,
        prompt_row: [4.3e-4, 2.7e-4],
        worst_row: [4.3e-4, 3.2e-4],
        median_row: [7.8e-5, 4.6e-5],
    },
    MetalCase {
        file: "arwkv7_gpu_q8",
        tokens: 20,
        prompt_row: [6.6e-3, 5.1e-3],
        worst_row: [6.6e-3, 5.1e-3],
        median_row: [4.5e-4, 6.0e-4],
    },
    MetalCase {
        file: "arwkv7_gpu_q8",
        tokens: 40,
        prompt_row: [3.9e-3, 4.3e-3],
        worst_row: [3.9e-3, 4.3e-3],
        median_row: [6.2e-4, 6.1e-4],
    },
    MetalCase {
        file: "arwkv7_gpu_q8",
        tokens: 600,
        prompt_row: [4.2e-3, 5.4e-3],
        worst_row: [4.2e-3, 5.4e-3],
        median_row: [5.8e-4, 6.0e-4],
    },
];

/// The same of prompts in pieces of 20 and 20 tokens, against libllama's
/// answer to the same pieces.
const PIECES: [(usize, MetalCase); 4] = [
    (
        20,
        MetalCase {
            file: "rwkv7_gpu",
            tokens: 40,
            prompt_row: [3.5e-3, 4.1e-3],
            worst_row: [3.5e-3, 4.1e-3],
            median_row: [5.4e-4, 6.2e-4],
        },
    ),
    (
        20,
        MetalCase {
            file: "rwkv7_gpu_q8",
            tokens: 40,
            prompt_row: [3.9e-3, 4.3e-3],
            worst_row: [3.9e-3, 4.3e-3],
            median_row: [5.9e-4, 5.2e-4],
        },
    ),
    (
        20,
        MetalCase {
            file: "arwkv7_gpu",
            tokens: 40,
            prompt_row: [3.2e-3, 2.7e-3],
            worst_row: [3.2e-3, 2.7e-3],
            median_row: [3.3e-4, 3.6e-4],
        },
    ),
    (
        20,
        MetalCase {
            file: "arwkv7_gpu_q8",
            tokens: 40,
            prompt_row: [3.9e-3, 4.3e-3],
            worst_row: [3.9e-3, 4.3e-3],
            median_row: [6.2e-4, 6.1e-4],
        },
    ),
];

/// And in pieces of 5, 5 and 2. Batches of 5 are too few for a GEMM, whose
/// tiles are in half precision, so nothing is rounded to less than single
/// precision and the limit is the one of the CPU's goldens
/// (`common/rwkv7.rs`), twice the spread. It is that on every GPU and does not
/// go through `metal_limit` as well (ADR 0011: one or the other).
const PIECES_OF_5: [(usize, MetalCase); 4] = [
    (
        5,
        MetalCase {
            file: "rwkv7_gpu",
            tokens: 12,
            prompt_row: [1.1e-5, 1.1e-5],
            worst_row: [1.3e-5, 1.3e-5],
            median_row: [7.6e-6, 7.6e-6],
        },
    ),
    (
        5,
        MetalCase {
            file: "rwkv7_gpu_q8",
            tokens: 12,
            prompt_row: [1.4e-5, 1.4e-5],
            worst_row: [2.2e-5, 2.2e-5],
            median_row: [9.1e-6, 9.1e-6],
        },
    ),
    (
        5,
        MetalCase {
            file: "arwkv7_gpu",
            tokens: 12,
            prompt_row: [1.0e-5, 1.0e-5],
            worst_row: [1.4e-5, 1.4e-5],
            median_row: [6.7e-6, 6.7e-6],
        },
    ),
    (
        5,
        MetalCase {
            file: "arwkv7_gpu_q8",
            tokens: 12,
            prompt_row: [1.4e-5, 1.4e-5],
            worst_row: [1.8e-5, 1.8e-5],
            median_row: [9.1e-6, 9.1e-6],
        },
    ),
];

/// 600 tokens as 512 and 88, libllama's `n_ubatch`; the others at once.
fn batches(case: &MetalCase) -> Vec<usize> {
    vec![case.tokens.min(512)]
}

/// llama.cpp's tokens, and its logits within its own spread.
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    let _alone = alone();
    hold_to_libllamas_metal(&CASES, load, metal_limit, batches);
}

/// The same where a batch starts from the state of the one before.
#[test]
#[ignore = "needs Metal"]
fn a_prompt_in_pieces_is_llama_cpps_own_metal() {
    let _alone = alone();
    hold_pieces_to_libllamas_metal(&PIECES, load, metal_limit);
    hold_pieces_to_libllamas_metal(&PIECES_OF_5, load, |twice| twice);
}

/// One command buffer and one wait a batch.
#[test]
#[ignore = "needs Metal"]
fn a_batch_is_one_submission() {
    let _alone = alone();
    for name in FILES {
        device_run::a_batch_is_one_submission(name, &load(name));
    }
}

/// Sequences share the engine and nothing else.
#[test]
#[ignore = "needs Metal"]
fn sequences_do_not_meet() {
    let _alone = alone();
    for name in FILES {
        device_run::sequences_do_not_meet(name, &load(name));
    }
}

/// A batch the device did not finish ends its own sequence, by name, and no
/// other.
#[test]
#[ignore = "needs Metal"]
fn a_failed_batch_ends_its_own_sequence() {
    let _alone = alone();
    let engine = load("rwkv7_gpu");
    device_run::a_failed_batch_ends_its_own_sequence(&engine, &engine.fail_batch);
}

/// A model the device does not serve is named, and its sequence runs on the
/// host without a dispatch.
#[test]
#[ignore = "needs Metal"]
fn what_the_device_cannot_run_is_refused_by_name() {
    let _alone = alone();
    pin_backend(Backend::Metal);
    let mut engine = common::rwkv7::load("rwkv7_gpu");
    // Both heads' widths divide the stream, and the device has one of them.
    engine = engine.with_head_size(192);
    let refusal = engine.device_refusal().expect("refused");
    assert!(refusal.contains("is not 64"), "{refusal}");
    let before = metal_encode_stats().dispatches;
    let mut state = engine.new_state();
    assert!(!state.on_device());
    let prompt = aperiodic_prompt_of(20);
    assert!(!engine.prefill(&prompt, 0, &mut state).is_empty());
    assert!(!engine.forward_token(3, 20, &mut state).is_empty());
    assert_eq!(metal_encode_stats().dispatches, before);
}
