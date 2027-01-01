//! RWKV-6 on Metal, held to libllama's own Metal build at the pin over the
//! same files: `-ngl 99`, with tensor units and without
//! (`fixtures/decode_steps/rwkv6*_gpu*_metal_*.txt`, `tools/oracle/goldens.tsv`).
//!
//! The `rwkv6qwen2` goldens are a mixed run. ggml-metal has no kernel for
//! `GGML_OP_GATED_LINEAR_ATTN`, so libllama's scheduler takes that one step of
//! every layer to the CPU and back, and its log (`GGML_SCHED_DEBUG=2`) shows
//! every other step of the layers on the GPU. Frink runs the step there too.
//!
//! Three layers with the converter's own ranks, `rwkv6_gpu` and `rwkv6qwen2_gpu`
//! in F16, the `_q8` ones in Q8_0 (`scripts/make_rwkv6_fixture.py`, which says
//! how libllama alone chose all).
//!
//! Such an answer is the host's too, or a prompt's fed token by token, so the
//! waits are counted.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::metal_limit;
use common::metal_cases::{hold_pieces_to_libllamas_metal, hold_to_libllamas_metal, MetalCase};
use common::{device_run, pin_backend, Backend};
use frink_models::{Engine, RwkvEngine};

const FILES: [&str; 4] = [
    "rwkv6_gpu",
    "rwkv6_gpu_q8",
    "rwkv6qwen2_gpu",
    "rwkv6qwen2_gpu_q8",
];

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

/// Limits from how far libllama's 64 copies with the last bit of every F32
/// weight moved are from its answer, with tensor units and without: the
/// prompt's row, the worst of the 32 rows and the median one, each prompt
/// whole. Fixed before the device had a kernel for the model.
///
/// `rwkv6` is held to that spread itself, which `metal_limit` doubles on
/// GitHub's virtual Mac.
const CASES: [MetalCase; 8] = [
    MetalCase {
        file: "rwkv6_gpu",
        tokens: 12,
        prompt_row: [1.1e-4, 3.5e-4],
        worst_row: [1.1e-4, 3.5e-4],
        median_row: [2.9e-5, 1.1e-4],
    },
    MetalCase {
        file: "rwkv6_gpu",
        tokens: 20,
        prompt_row: [5.3e-3, 5.6e-3],
        worst_row: [5.3e-3, 5.6e-3],
        median_row: [1.4e-3, 1.4e-3],
    },
    MetalCase {
        file: "rwkv6_gpu",
        tokens: 40,
        prompt_row: [7.1e-3, 8.3e-3],
        worst_row: [7.1e-3, 8.3e-3],
        median_row: [1.4e-3, 1.4e-3],
    },
    MetalCase {
        file: "rwkv6_gpu",
        tokens: 600,
        prompt_row: [7.4e-3, 6.9e-3],
        worst_row: [7.4e-3, 6.9e-3],
        median_row: [1.2e-3, 1.3e-3],
    },
    MetalCase {
        file: "rwkv6_gpu_q8",
        tokens: 12,
        prompt_row: [7.7e-5, 2.0e-4],
        worst_row: [8.7e-5, 2.0e-4],
        median_row: [1.4e-5, 3.1e-5],
    },
    MetalCase {
        file: "rwkv6_gpu_q8",
        tokens: 20,
        prompt_row: [5.3e-3, 4.8e-3],
        worst_row: [5.3e-3, 4.8e-3],
        median_row: [1.2e-3, 1.2e-3],
    },
    MetalCase {
        file: "rwkv6_gpu_q8",
        tokens: 40,
        prompt_row: [5.2e-3, 6.3e-3],
        worst_row: [6.4e-3, 6.3e-3],
        median_row: [1.5e-3, 1.5e-3],
    },
    MetalCase {
        file: "rwkv6_gpu_q8",
        tokens: 600,
        prompt_row: [6.4e-3, 4.8e-3],
        worst_row: [6.4e-3, 4.8e-3],
        median_row: [1.6e-3, 1.4e-3],
    },
];

/// `rwkv6qwen2` is held to twice the spread of the mixed run, on every GPU:
/// the copies move the weights and not the step the golden computes on a CPU,
/// so they show nothing of how a GPU rounds it. On an M5 Max every answer,
/// those in pieces too, is inside the spread itself: 0.91 of it at most.
///
/// What is twice the spread does not go through `metal_limit` as well (ADR
/// 0011: one or the other).
const MIXED: [MetalCase; 8] = [
    MetalCase {
        file: "rwkv6qwen2_gpu",
        tokens: 12,
        prompt_row: [1.3e-5, 4.0e-5],
        worst_row: [1.3e-5, 4.0e-5],
        median_row: [5.5e-6, 6.7e-6],
    },
    MetalCase {
        file: "rwkv6qwen2_gpu",
        tokens: 20,
        prompt_row: [3.6e-3, 6.4e-3],
        worst_row: [3.6e-3, 6.4e-3],
        median_row: [3.8e-5, 4.2e-5],
    },
    MetalCase {
        file: "rwkv6qwen2_gpu",
        tokens: 40,
        prompt_row: [6.0e-3, 5.4e-3],
        worst_row: [6.0e-3, 5.4e-3],
        median_row: [4.4e-5, 3.9e-5],
    },
    MetalCase {
        file: "rwkv6qwen2_gpu",
        tokens: 600,
        prompt_row: [4.1e-3, 5.6e-3],
        worst_row: [4.1e-3, 5.6e-3],
        median_row: [4.5e-5, 4.5e-5],
    },
    MetalCase {
        file: "rwkv6qwen2_gpu_q8",
        tokens: 12,
        prompt_row: [3.3e-4, 1.4e-4],
        worst_row: [3.3e-4, 1.4e-4],
        median_row: [4.8e-6, 5.1e-6],
    },
    MetalCase {
        file: "rwkv6qwen2_gpu_q8",
        tokens: 20,
        prompt_row: [3.6e-3, 2.0e-3],
        worst_row: [3.6e-3, 2.0e-3],
        median_row: [2.5e-5, 2.6e-5],
    },
    MetalCase {
        file: "rwkv6qwen2_gpu_q8",
        tokens: 40,
        prompt_row: [5.2e-3, 3.5e-3],
        worst_row: [5.2e-3, 3.5e-3],
        median_row: [3.2e-5, 2.9e-5],
    },
    MetalCase {
        file: "rwkv6qwen2_gpu_q8",
        tokens: 600,
        prompt_row: [5.8e-3, 3.9e-3],
        worst_row: [5.8e-3, 3.9e-3],
        median_row: [3.0e-5, 2.7e-5],
    },
];

/// The same of prompts in pieces, of 5, 5 and 2 tokens or of 20 and 20,
/// against libllama's answer to the same pieces: these to the spread.
const PIECES: [(usize, MetalCase); 2] = [
    (
        20,
        MetalCase {
            file: "rwkv6_gpu",
            tokens: 40,
            prompt_row: [7.1e-3, 8.3e-3],
            worst_row: [7.1e-3, 8.3e-3],
            median_row: [1.4e-3, 1.4e-3],
        },
    ),
    (
        20,
        MetalCase {
            file: "rwkv6_gpu_q8",
            tokens: 40,
            prompt_row: [5.2e-3, 6.3e-3],
            worst_row: [6.4e-3, 6.3e-3],
            median_row: [1.5e-3, 1.5e-3],
        },
    ),
];

/// And these to twice the spread, on every GPU: `rwkv6qwen2`'s as above, and
/// batches of 5, which are too few for a GEMM, whose tiles are in half
/// precision. Nothing is rounded to less than single precision in them, and the
/// limit is the CPU's.
const PIECES_TWICE: [(usize, MetalCase); 6] = [
    (
        5,
        MetalCase {
            file: "rwkv6_gpu",
            tokens: 12,
            prompt_row: [2.0e-5, 2.0e-5],
            worst_row: [2.5e-5, 2.5e-5],
            median_row: [1.2e-5, 1.2e-5],
        },
    ),
    (
        5,
        MetalCase {
            file: "rwkv6_gpu_q8",
            tokens: 12,
            prompt_row: [1.7e-5, 1.7e-5],
            worst_row: [3.0e-5, 3.0e-5],
            median_row: [1.1e-5, 1.1e-5],
        },
    ),
    (
        5,
        MetalCase {
            file: "rwkv6qwen2_gpu",
            tokens: 12,
            prompt_row: [7.7e-6, 7.7e-6],
            worst_row: [9.6e-6, 9.6e-6],
            median_row: [5.3e-6, 5.3e-6],
        },
    ),
    (
        20,
        MetalCase {
            file: "rwkv6qwen2_gpu",
            tokens: 40,
            prompt_row: [6.0e-3, 5.4e-3],
            worst_row: [6.0e-3, 5.4e-3],
            median_row: [4.4e-5, 3.9e-5],
        },
    ),
    (
        5,
        MetalCase {
            file: "rwkv6qwen2_gpu_q8",
            tokens: 12,
            prompt_row: [6.4e-6, 6.4e-6],
            worst_row: [9.6e-6, 9.6e-6],
            median_row: [4.8e-6, 4.8e-6],
        },
    ),
    (
        20,
        MetalCase {
            file: "rwkv6qwen2_gpu_q8",
            tokens: 40,
            prompt_row: [5.2e-3, 3.5e-3],
            worst_row: [5.2e-3, 3.5e-3],
            median_row: [3.2e-5, 2.9e-5],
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
    hold_to_libllamas_metal(&MIXED, load, |twice| twice, batches);
}

/// The same where a batch starts from the state of the one before.
#[test]
#[ignore = "needs Metal"]
fn a_prompt_in_pieces_is_llama_cpps_own_metal() {
    let _alone = alone();
    hold_pieces_to_libllamas_metal(&PIECES, load, metal_limit);
    hold_pieces_to_libllamas_metal(&PIECES_TWICE, load, |twice| twice);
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
    let engine = load("rwkv6_gpu");
    device_run::a_failed_batch_ends_its_own_sequence(&engine, &engine.fail_batch);
}
