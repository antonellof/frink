//! Metis 1.6 on Metal, held to libllama's own Metal build at the pin over the
//! same files: `-ngl 99` with its f16 cache and flash attention on auto
//! (`fixtures/decode_steps/metis16_gpu*_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! `metis16_gpu` is in F16 and runs a Mamba-2, an attention and a Mamba-2
//! layer twice, over four streams; `metis16_gpu_q8` is in Q8_0 and runs an
//! attention and a Mamba-2 layer three times, over three
//! (`scripts/make_metis16_fixture.py`, which says how libllama alone chose
//! both). Every choice has a margin.
//!
//! Such an answer is the host's too, or a prompt's fed token by token, so
//! the waits are counted.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::metal_limit;
use common::metal_cases::{hold_to_libllamas_metal, MetalCase};
use common::{pin_backend, Backend};
use frink_models::Metis16Engine;

fn load(name: &str) -> Metis16Engine {
    pin_backend(Backend::Metal);
    common::metis16::streamed(name, None)
}

/// How far libllama's 64 copies with the last bit of every F32 weight moved
/// are from its answer, with tensor units and without: the prompt's row, the
/// worst of the 32 rows and the median one, over the batches of [`batches`].
/// These are the limits themselves, not twice them, and were fixed before the
/// device had a kernel for the model. On GitHub's virtual Mac they are doubled
/// ([`metal_limit`]).
const CASES: [MetalCase; 8] = [
    MetalCase {
        file: "metis16_gpu",
        tokens: 12,
        prompt_row: [1.4e-3, 4.2e-3],
        worst_row: [1.4e-3, 4.2e-3],
        median_row: [2.1e-4, 2.8e-4],
    },
    MetalCase {
        file: "metis16_gpu",
        tokens: 20,
        prompt_row: [5.5e-3, 6.5e-3],
        worst_row: [5.5e-3, 6.5e-3],
        median_row: [4.8e-4, 5.5e-4],
    },
    MetalCase {
        file: "metis16_gpu",
        tokens: 40,
        prompt_row: [6.8e-3, 6.3e-3],
        worst_row: [9.1e-3, 1.2e-2],
        median_row: [7.3e-4, 7.8e-4],
    },
    MetalCase {
        file: "metis16_gpu",
        tokens: 600,
        prompt_row: [7.7e-3, 5.2e-3],
        worst_row: [1.0e-2, 6.2e-3],
        median_row: [2.0e-3, 1.6e-3],
    },
    MetalCase {
        file: "metis16_gpu_q8",
        tokens: 12,
        prompt_row: [3.9e-3, 9.2e-3],
        worst_row: [3.9e-3, 9.2e-3],
        median_row: [4.3e-4, 5.8e-4],
    },
    MetalCase {
        file: "metis16_gpu_q8",
        tokens: 20,
        prompt_row: [1.2e-2, 1.5e-2],
        worst_row: [1.2e-2, 1.5e-2],
        median_row: [1.2e-3, 7.8e-4],
    },
    MetalCase {
        file: "metis16_gpu_q8",
        tokens: 40,
        prompt_row: [8.4e-3, 1.1e-2],
        worst_row: [3.8e-2, 3.3e-2],
        median_row: [1.2e-3, 9.0e-4],
    },
    MetalCase {
        file: "metis16_gpu_q8",
        tokens: 600,
        prompt_row: [1.8e-2, 1.8e-2],
        worst_row: [3.9e-2, 1.8e-2],
        median_row: [1.2e-2, 2.8e-3],
    },
];

/// The prompt whole. 12 tokens also in batches of 5, 5 and 2, which are too
/// few for the GEMM of most matrices and where the convolution reads rows of
/// two batches, and 40 also in two of 20. Each is the same answer in libllama.
/// It takes 600 as 512 and 88, its `n_ubatch`.
fn batches(case: &MetalCase) -> Vec<usize> {
    match case.tokens {
        12 => vec![12, 5],
        40 => vec![40, 20],
        600 => vec![512],
        n => vec![n],
    }
}

/// llama.cpp's tokens, and its logits within its own spread.
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    hold_to_libllamas_metal(&CASES, load, metal_limit, batches);
}
