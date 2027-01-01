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

use common::metal_cases::MetalCase;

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

/// The same of prompts in pieces, of 5, 5 and 2 tokens or of 20 and 20,
/// against libllama's answer to the same pieces.
///
/// Batches of 5 are too few for a GEMM, whose tiles are in half precision, so
/// nothing is rounded to less than single precision and the limit is the one of
/// the CPU's goldens (`common/rwkv7.rs`), twice the spread.
const PIECES: [(usize, MetalCase); 8] = [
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
        5,
        MetalCase {
            file: "arwkv7_gpu_q8",
            tokens: 12,
            prompt_row: [1.4e-5, 1.4e-5],
            worst_row: [1.8e-5, 1.8e-5],
            median_row: [9.1e-6, 9.1e-6],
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
