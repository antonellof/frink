//! ZAYA1 on Metal, held to libllama's own Metal build at the pin over the same
//! files: `-ngl 99` with its f16 cache and flash attention on auto
//! (`fixtures/decode_steps/zaya1_gpu*_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! `zaya1_gpu` is in F16, `zaya1_gpu_q8` in Q8_0
//! (`scripts/make_zaya1_fixture.py`, which says how libllama alone chose
//! both): three layers of 4 heads 64 wide, half of each turned, and 4 experts.
//! Some tokens skip their expert, and every choice has a margin.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::metal_limit;
use common::metal_cases::{hold_to_libllamas_metal, MetalCase};
use common::{pin_backend, Backend};
use frink_models::Zaya1Engine;

/// The file as a run loads it, whose f16 cache libllama's answers were taken
/// with.
fn load(name: &str) -> Zaya1Engine {
    pin_backend(Backend::Metal);
    common::zaya1::streamed(name, None)
}

/// How far libllama's 64 copies with the last bit of every F32 weight moved
/// are from its answer, with tensor units and without: the prompt's row, the
/// worst of the 32 rows and the median one, over the batches of [`batches`].
/// These are the limits themselves, not twice them, and were fixed before the
/// device had a kernel for the model. On GitHub's virtual Mac they are doubled
/// ([`metal_limit`]).
const CASES: [MetalCase; 8] = [
    MetalCase {
        file: "zaya1_gpu",
        tokens: 12,
        prompt_row: [2.9e-3, 2.9e-3],
        worst_row: [1.1e-2, 1.1e-2],
        median_row: [1.0e-3, 1.0e-3],
    },
    MetalCase {
        file: "zaya1_gpu",
        tokens: 20,
        prompt_row: [9.3e-2, 4.8e-2],
        worst_row: [9.3e-2, 4.8e-2],
        median_row: [3.9e-3, 4.0e-3],
    },
    MetalCase {
        file: "zaya1_gpu",
        tokens: 40,
        prompt_row: [2.9e-2, 2.9e-2],
        worst_row: [3.6e-2, 6.3e-2],
        median_row: [3.5e-3, 4.6e-3],
    },
    MetalCase {
        file: "zaya1_gpu",
        tokens: 600,
        prompt_row: [4.6e-2, 4.0e-2],
        worst_row: [4.6e-2, 4.0e-2],
        median_row: [2.1e-3, 3.1e-3],
    },
    MetalCase {
        file: "zaya1_gpu_q8",
        tokens: 12,
        prompt_row: [3.1e-3, 3.1e-3],
        worst_row: [6.4e-3, 6.4e-3],
        median_row: [2.3e-3, 2.3e-3],
    },
    MetalCase {
        file: "zaya1_gpu_q8",
        tokens: 20,
        prompt_row: [1.8e-2, 3.5e-2],
        worst_row: [1.8e-2, 3.5e-2],
        median_row: [2.8e-3, 4.3e-3],
    },
    MetalCase {
        file: "zaya1_gpu_q8",
        tokens: 40,
        prompt_row: [7.0e-2, 8.1e-2],
        worst_row: [7.0e-2, 8.1e-2],
        median_row: [3.4e-3, 4.3e-3],
    },
    MetalCase {
        file: "zaya1_gpu_q8",
        tokens: 600,
        prompt_row: [3.8e-2, 3.5e-2],
        worst_row: [3.8e-2, 3.5e-2],
        median_row: [6.2e-3, 5.6e-3],
    },
];

/// The prompt whole. 12 tokens also in batches of 5, 5 and 2, which are too
/// few for the GEMM and where the convolutions read rows of two batches, and 40
/// also in two of 20. Each is the same answer in libllama. It takes 600 as 512
/// and 88, its `n_ubatch`.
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
