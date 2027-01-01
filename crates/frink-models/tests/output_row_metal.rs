//! The end of a prompt on Metal, held to libllama's own Metal build at the pin:
//! the last layer's FFN runs on the output row alone (`inp_out_ids`), and F16
//! matrices run on the prefill stack as Q8_0 ones do. `-ngl 99` with its f16
//! cache and flash attention on auto
//! (`fixtures/decode_steps/{llama,deepseek}_gpu*_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! `llama` runs as one stack, and with one layer or with biases in its FFN a
//! layer at a time, as `deepseek` with its shared expert does
//! (`scripts/make_output_row_fixture.py`, which says how libllama alone chose
//! files and prompts).
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::metal_limit;
use common::metal_cases::{hold_pieces_to_libllamas_metal, hold_to_libllamas_metal, MetalCase};
use common::{alone, load_graph_fixture, pin_backend, Backend};
use frink_core::kv_store::{KvDtype, KvTypes};
use frink_models::Decoder;

/// The file with the f16 cache libllama's answers were taken with.
fn load(name: &str) -> Decoder {
    pin_backend(Backend::Metal);
    let mut d = load_graph_fixture(name);
    d.config.kv_types = KvTypes::same(KvDtype::F16);
    d
}

/// [`MetalCase`] says what the limits are; 3e-6 where no copy moves a logit.
const CASES: [MetalCase; 24] = [
    MetalCase {
        file: "llama_gpu",
        tokens: 12,
        prompt_row: [1.6e-3, 1.6e-3],
        worst_row: [1.1e-2, 1.1e-2],
        median_row: [1.1e-3, 1.1e-3],
    },
    MetalCase {
        file: "llama_gpu",
        tokens: 20,
        prompt_row: [1.3e-2, 6.5e-6],
        worst_row: [1.3e-2, 6.6e-3],
        median_row: [2.7e-3, 2.1e-4],
    },
    MetalCase {
        file: "llama_gpu",
        tokens: 40,
        prompt_row: [2.0e-3, 4.8e-6],
        worst_row: [3.1e-2, 3.7e-3],
        median_row: [3.1e-3, 7.9e-4],
    },
    MetalCase {
        file: "llama_gpu",
        tokens: 600,
        prompt_row: [5.7e-3, 2.5e-4],
        worst_row: [2.1e-2, 2.5e-3],
        median_row: [4.3e-3, 1.3e-4],
    },
    MetalCase {
        file: "llama_gpu_q8",
        tokens: 12,
        prompt_row: [1.7e-3, 1.7e-3],
        worst_row: [7.0e-3, 7.0e-3],
        median_row: [5.1e-4, 5.1e-4],
    },
    MetalCase {
        file: "llama_gpu_q8",
        tokens: 20,
        prompt_row: [6.7e-6, 1.4e-2],
        worst_row: [5.3e-3, 1.7e-2],
        median_row: [3.0e-4, 4.5e-3],
    },
    MetalCase {
        file: "llama_gpu_q8",
        tokens: 40,
        prompt_row: [7.7e-4, 9.2e-3],
        worst_row: [2.0e-2, 1.8e-2],
        median_row: [7.5e-4, 4.2e-3],
    },
    MetalCase {
        file: "llama_gpu_q8",
        tokens: 600,
        prompt_row: [1.6e-4, 1.2e-2],
        worst_row: [4.6e-3, 1.7e-2],
        median_row: [1.6e-4, 7.7e-3],
    },
    MetalCase {
        file: "llama_gpu_q8_bias",
        tokens: 12,
        prompt_row: [3.4e-4, 3.4e-4],
        worst_row: [5.7e-3, 5.7e-3],
        median_row: [8.2e-4, 8.2e-4],
    },
    MetalCase {
        file: "llama_gpu_q8_bias",
        tokens: 20,
        prompt_row: [6.8e-4, 2.1e-3],
        worst_row: [7.1e-3, 7.2e-3],
        median_row: [3.4e-4, 3.5e-4],
    },
    MetalCase {
        file: "llama_gpu_q8_bias",
        tokens: 40,
        prompt_row: [9.1e-6, 3.8e-3],
        worst_row: [6.6e-3, 1.7e-2],
        median_row: [2.4e-4, 1.8e-3],
    },
    MetalCase {
        file: "llama_gpu_q8_bias",
        tokens: 600,
        prompt_row: [6.5e-4, 2.6e-3],
        worst_row: [6.0e-3, 1.5e-2],
        median_row: [1.7e-4, 3.7e-3],
    },
    MetalCase {
        file: "llama_gpu_one_layer",
        tokens: 12,
        prompt_row: [4.2e-4, 4.2e-4],
        worst_row: [1.4e-3, 1.4e-3],
        median_row: [9.6e-6, 9.6e-6],
    },
    MetalCase {
        file: "llama_gpu_one_layer",
        tokens: 20,
        prompt_row: [6.7e-6, 7.7e-6],
        worst_row: [7.5e-3, 7.5e-3],
        median_row: [1.6e-5, 1.5e-5],
    },
    MetalCase {
        file: "llama_gpu_one_layer",
        tokens: 40,
        prompt_row: [6.2e-6, 6.7e-6],
        worst_row: [5.0e-3, 5.0e-3],
        median_row: [1.5e-5, 1.1e-5],
    },
    MetalCase {
        file: "llama_gpu_one_layer",
        tokens: 600,
        prompt_row: [6.7e-6, 8.6e-4],
        worst_row: [4.8e-3, 8.7e-3],
        median_row: [1.1e-5, 9.7e-4],
    },
    MetalCase {
        file: "deepseek_gpu",
        tokens: 12,
        prompt_row: [3.4e-3, 3.4e-3],
        worst_row: [1.2e-2, 1.2e-2],
        median_row: [4.5e-4, 4.5e-4],
    },
    MetalCase {
        file: "deepseek_gpu",
        tokens: 20,
        prompt_row: [2.5e-2, 1.7e-3],
        worst_row: [2.5e-2, 8.3e-3],
        median_row: [2.3e-4, 3.7e-4],
    },
    MetalCase {
        file: "deepseek_gpu",
        tokens: 40,
        prompt_row: [1.7e-3, 1.2e-3],
        worst_row: [6.9e-3, 8.4e-3],
        median_row: [3.5e-4, 1.1e-3],
    },
    MetalCase {
        file: "deepseek_gpu",
        tokens: 600,
        prompt_row: [4.3e-3, 3.3e-3],
        worst_row: [2.3e-2, 6.5e-3],
        median_row: [4.2e-3, 2.1e-3],
    },
    MetalCase {
        file: "deepseek_gpu_q8",
        tokens: 12,
        prompt_row: [1.1e-3, 1.1e-3],
        worst_row: [8.0e-3, 8.0e-3],
        median_row: [1.8e-3, 1.8e-3],
    },
    MetalCase {
        file: "deepseek_gpu_q8",
        tokens: 20,
        prompt_row: [4.2e-3, 1.2e-3],
        worst_row: [4.9e-3, 1.6e-2],
        median_row: [4.4e-4, 2.1e-3],
    },
    MetalCase {
        file: "deepseek_gpu_q8",
        tokens: 40,
        prompt_row: [4.1e-3, 3.3e-2],
        worst_row: [5.5e-3, 3.3e-2],
        median_row: [2.8e-4, 3.3e-3],
    },
    MetalCase {
        file: "deepseek_gpu_q8",
        tokens: 600,
        prompt_row: [5.7e-6, 9.3e-3],
        worst_row: [7.4e-3, 3.3e-2],
        median_row: [1.3e-4, 4.8e-3],
    },
];

/// 12 tokens in batches of 5, 5 and 2, too few for the GEMM.
const PIECES: [(usize, MetalCase); 6] = [
    (
        5,
        MetalCase {
            file: "llama_gpu",
            tokens: 12,
            prompt_row: [2.4e-3, 2.4e-3],
            worst_row: [1.1e-2, 1.1e-2],
            median_row: [1.4e-3, 1.4e-3],
        },
    ),
    (
        5,
        MetalCase {
            file: "llama_gpu_q8",
            tokens: 12,
            prompt_row: [1.8e-3, 1.8e-3],
            worst_row: [7.1e-3, 7.1e-3],
            median_row: [6.5e-4, 6.5e-4],
        },
    ),
    (
        5,
        MetalCase {
            file: "llama_gpu_q8_bias",
            tokens: 12,
            prompt_row: [5.8e-4, 5.8e-4],
            worst_row: [9.1e-3, 9.1e-3],
            median_row: [1.1e-3, 1.1e-3],
        },
    ),
    (
        5,
        MetalCase {
            file: "llama_gpu_one_layer",
            tokens: 12,
            prompt_row: [4.1e-4, 4.1e-4],
            worst_row: [1.4e-3, 1.4e-3],
            median_row: [1.1e-5, 1.1e-5],
        },
    ),
    (
        5,
        MetalCase {
            file: "deepseek_gpu",
            tokens: 12,
            prompt_row: [3.6e-3, 3.6e-3],
            worst_row: [1.2e-2, 1.2e-2],
            median_row: [4.5e-4, 4.5e-4],
        },
    ),
    (
        5,
        MetalCase {
            file: "deepseek_gpu_q8",
            tokens: 12,
            prompt_row: [1.3e-3, 1.3e-3],
            worst_row: [1.1e-2, 1.1e-2],
            median_row: [1.2e-3, 1.2e-3],
        },
    ),
];

/// The prompt whole, 40 tokens also as two batches of 20, which is the same
/// answer in libllama. It takes 600 as 512 and 88, its `n_ubatch`.
fn batches(case: &MetalCase) -> Vec<usize> {
    match case.tokens {
        40 => vec![40, 20],
        600 => vec![512],
        n => vec![n],
    }
}

/// llama.cpp's tokens, and its logits within its own spread.
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    let _alone = alone();
    hold_to_libllamas_metal(&CASES, load, metal_limit, batches);
}

/// The same of a prompt in pieces.
#[test]
#[ignore = "needs Metal"]
fn a_prompt_in_pieces_is_llama_cpps_own_metal() {
    let _alone = alone();
    hold_pieces_to_libllamas_metal(&PIECES, load, metal_limit);
}
