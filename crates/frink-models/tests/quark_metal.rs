//! Quark on Metal, held to libllama's own Metal build at the pin over the same
//! files: `-ngl 99` with its f16 cache and flash attention on auto
//! (`fixtures/decode_steps/quark_wide*_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! `quark_wide` is in F16, `quark_wide_q8` in Q8_0
//! (`scripts/make_quark_fixture.py`, which says how libllama alone chose both):
//! a layer that slides, one that rests and two that slide, with 2, 4, 1 and 2
//! K/V heads 64 wide, over a window of 24 that the two longer prompts pass.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::metal_limit;
use common::metal_cases::{hold_to_libllamas_metal, MetalCase};
use common::{load_graph_fixture, pin_backend, Backend};
use frink_core::kv_store::{KvDtype, KvTypes};
use frink_models::Decoder;

/// The file with the f16 cache libllama's answers were taken with, and
/// without which the prefill run leaves a prompt to the host.
fn load(name: &str) -> Decoder {
    pin_backend(Backend::Metal);
    let mut d = load_graph_fixture(name);
    d.config.kv_types = KvTypes::same(KvDtype::F16);
    d
}

/// How far libllama's 64 copies with the last bit of every F32 weight moved
/// are from its answer, with tensor units and without: the prompt's row, the
/// worst of the 32 rows and the median one, over the batches of [`batches`].
/// These are the limits themselves, not twice them, and were fixed before the
/// device had a kernel for the model. On GitHub's virtual Mac they are doubled
/// ([`metal_limit`]).
const CASES: [MetalCase; 8] = [
    MetalCase {
        file: "quark_wide",
        tokens: 12,
        prompt_row: [7.3e-3, 7.3e-3],
        worst_row: [7.3e-3, 7.3e-3],
        median_row: [2.6e-3, 2.6e-3],
    },
    MetalCase {
        file: "quark_wide",
        tokens: 20,
        prompt_row: [5.7e-2, 5.2e-2],
        worst_row: [5.7e-2, 5.2e-2],
        median_row: [1.9e-2, 1.8e-2],
    },
    MetalCase {
        file: "quark_wide",
        tokens: 40,
        prompt_row: [3.8e-2, 3.5e-2],
        worst_row: [4.1e-2, 4.5e-2],
        median_row: [1.6e-2, 1.7e-2],
    },
    MetalCase {
        file: "quark_wide",
        tokens: 600,
        prompt_row: [6.1e-2, 7.0e-2],
        worst_row: [6.1e-2, 7.0e-2],
        median_row: [1.7e-2, 2.2e-2],
    },
    MetalCase {
        file: "quark_wide_q8",
        tokens: 12,
        prompt_row: [4.3e-3, 4.3e-3],
        worst_row: [1.1e-2, 1.1e-2],
        median_row: [3.4e-3, 3.4e-3],
    },
    MetalCase {
        file: "quark_wide_q8",
        tokens: 20,
        prompt_row: [3.4e-2, 3.2e-2],
        worst_row: [4.5e-2, 3.2e-2],
        median_row: [2.1e-2, 1.3e-2],
    },
    MetalCase {
        file: "quark_wide_q8",
        tokens: 40,
        prompt_row: [5.2e-2, 3.6e-2],
        worst_row: [5.2e-2, 3.6e-2],
        median_row: [1.8e-2, 1.6e-2],
    },
    MetalCase {
        file: "quark_wide_q8",
        tokens: 600,
        prompt_row: [4.8e-2, 5.8e-2],
        worst_row: [4.8e-2, 6.7e-2],
        median_row: [2.3e-2, 2.0e-2],
    },
];

/// The prompt whole. 12 tokens also in batches of 5, 5 and 2, which are too
/// few for the GEMM and where the window takes rows from two batches, and 40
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
