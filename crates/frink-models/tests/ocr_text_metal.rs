//! The text halves of `paddleocr`, `deepseek2-ocr` and `cogvlm` on Metal, held
//! to libllama's own Metal build at the pin over the same files: `-ngl 99`
//! with its f16 cache and flash attention on auto
//! (`fixtures/decode_steps/*_gpu*_metal_*.txt`, `tools/oracle/goldens.tsv`),
//! with tensor units and without.
//!
//! The `_gpu` files are in F16, the `_gpu_q8` ones in Q8_0
//! (`scripts/make_ocr_text_fixture.py`, which says how libllama alone chose
//! files and prompts).
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::metal_limit;
use common::metal_cases::{hold_pieces_to_libllamas_metal, hold_to_libllamas_metal, MetalCase};
use common::{alone, load_graph_fixture, pin_backend, Backend};
use frink_core::kv_store::{KvDtype, KvTypes};
use frink_metal::metal_waits_on_this_thread;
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
        file: "paddleocr_gpu",
        tokens: 12,
        prompt_row: [1.1e-3, 1.1e-3],
        worst_row: [5.2e-3, 5.2e-3],
        median_row: [1.3e-3, 1.3e-3],
    },
    MetalCase {
        file: "paddleocr_gpu",
        tokens: 20,
        prompt_row: [2.1e-3, 1.2e-2],
        worst_row: [1.3e-2, 1.7e-2],
        median_row: [2.3e-3, 5.6e-3],
    },
    MetalCase {
        file: "paddleocr_gpu",
        tokens: 40,
        prompt_row: [3.7e-3, 7.1e-3],
        worst_row: [1.1e-2, 1.8e-2],
        median_row: [3.1e-3, 4.0e-3],
    },
    MetalCase {
        file: "paddleocr_gpu",
        tokens: 600,
        prompt_row: [1.4e-2, 1.1e-2],
        worst_row: [1.4e-2, 1.3e-2],
        median_row: [5.2e-3, 5.0e-3],
    },
    MetalCase {
        file: "paddleocr_gpu_q8",
        tokens: 12,
        prompt_row: [3.3e-3, 3.3e-3],
        worst_row: [8.9e-3, 8.9e-3],
        median_row: [1.2e-3, 1.2e-3],
    },
    MetalCase {
        file: "paddleocr_gpu_q8",
        tokens: 20,
        prompt_row: [7.4e-3, 1.7e-2],
        worst_row: [2.5e-2, 2.1e-2],
        median_row: [3.9e-3, 3.9e-3],
    },
    MetalCase {
        file: "paddleocr_gpu_q8",
        tokens: 40,
        prompt_row: [3.4e-3, 3.0e-3],
        worst_row: [2.6e-2, 1.1e-2],
        median_row: [3.3e-3, 3.9e-3],
    },
    MetalCase {
        file: "paddleocr_gpu_q8",
        tokens: 600,
        prompt_row: [8.6e-3, 1.4e-2],
        worst_row: [3.0e-2, 1.8e-2],
        median_row: [6.5e-3, 7.8e-3],
    },
    MetalCase {
        file: "deepseek2_ocr_gpu",
        tokens: 12,
        prompt_row: [5.2e-3, 5.2e-3],
        worst_row: [8.8e-3, 8.8e-3],
        median_row: [9.6e-4, 9.6e-4],
    },
    MetalCase {
        file: "deepseek2_ocr_gpu",
        tokens: 20,
        prompt_row: [9.9e-3, 2.7e-3],
        worst_row: [2.0e-2, 1.2e-2],
        median_row: [1.5e-3, 1.8e-4],
    },
    MetalCase {
        file: "deepseek2_ocr_gpu",
        tokens: 40,
        prompt_row: [9.7e-3, 1.2e-5],
        worst_row: [1.4e-2, 1.4e-2],
        median_row: [3.5e-3, 4.7e-4],
    },
    MetalCase {
        file: "deepseek2_ocr_gpu",
        tokens: 600,
        prompt_row: [1.8e-3, 1.1e-3],
        worst_row: [1.4e-2, 2.1e-3],
        median_row: [3.1e-3, 1.3e-4],
    },
    MetalCase {
        file: "deepseek2_ocr_gpu_q8",
        tokens: 12,
        prompt_row: [2.7e-3, 2.7e-3],
        worst_row: [7.0e-3, 7.0e-3],
        median_row: [1.1e-3, 1.1e-3],
    },
    MetalCase {
        file: "deepseek2_ocr_gpu_q8",
        tokens: 20,
        prompt_row: [10.0e-3, 5.1e-3],
        worst_row: [1.6e-2, 7.0e-3],
        median_row: [4.6e-3, 8.6e-4],
    },
    MetalCase {
        file: "deepseek2_ocr_gpu_q8",
        tokens: 40,
        prompt_row: [1.6e-3, 1.9e-5],
        worst_row: [2.1e-2, 1.1e-2],
        median_row: [4.7e-3, 5.2e-4],
    },
    MetalCase {
        file: "deepseek2_ocr_gpu_q8",
        tokens: 600,
        prompt_row: [9.8e-3, 1.6e-2],
        worst_row: [3.7e-2, 2.2e-2],
        median_row: [9.1e-3, 2.0e-3],
    },
    MetalCase {
        file: "cogvlm_gpu",
        tokens: 12,
        prompt_row: [4.0e-4, 4.0e-4],
        worst_row: [4.7e-3, 4.7e-3],
        median_row: [5.1e-4, 5.1e-4],
    },
    MetalCase {
        file: "cogvlm_gpu",
        tokens: 20,
        prompt_row: [6.0e-3, 3.0e-6],
        worst_row: [7.4e-3, 8.1e-3],
        median_row: [4.6e-4, 4.2e-4],
    },
    MetalCase {
        file: "cogvlm_gpu",
        tokens: 40,
        prompt_row: [4.8e-3, 9.0e-3],
        worst_row: [4.8e-3, 9.0e-3],
        median_row: [5.9e-5, 7.5e-4],
    },
    MetalCase {
        file: "cogvlm_gpu",
        tokens: 600,
        prompt_row: [9.2e-3, 6.1e-3],
        worst_row: [9.2e-3, 1.2e-2],
        median_row: [1.1e-3, 2.3e-3],
    },
    MetalCase {
        file: "cogvlm_gpu_q8",
        tokens: 12,
        prompt_row: [1.1e-3, 1.1e-3],
        worst_row: [2.0e-2, 2.0e-2],
        median_row: [9.1e-4, 9.1e-4],
    },
    MetalCase {
        file: "cogvlm_gpu_q8",
        tokens: 20,
        prompt_row: [7.1e-3, 1.8e-2],
        worst_row: [1.1e-2, 1.8e-2],
        median_row: [2.9e-3, 1.7e-3],
    },
    MetalCase {
        file: "cogvlm_gpu_q8",
        tokens: 40,
        prompt_row: [1.2e-2, 1.2e-2],
        worst_row: [2.3e-2, 3.3e-2],
        median_row: [5.2e-3, 3.1e-3],
    },
    MetalCase {
        file: "cogvlm_gpu_q8",
        tokens: 600,
        prompt_row: [7.6e-3, 1.7e-2],
        worst_row: [1.8e-2, 3.7e-2],
        median_row: [3.3e-3, 5.1e-3],
    },
];

/// 12 tokens in batches of 5, 5 and 2, too few for the GEMM.
const PIECES: [(usize, MetalCase); 6] = [
    (
        5,
        MetalCase {
            file: "paddleocr_gpu",
            tokens: 12,
            prompt_row: [1.1e-3, 1.1e-3],
            worst_row: [5.2e-3, 5.2e-3],
            median_row: [1.3e-3, 1.3e-3],
        },
    ),
    (
        5,
        MetalCase {
            file: "paddleocr_gpu_q8",
            tokens: 12,
            prompt_row: [3.0e-3, 3.0e-3],
            worst_row: [9.0e-3, 9.0e-3],
            median_row: [8.2e-4, 8.2e-4],
        },
    ),
    (
        5,
        MetalCase {
            file: "deepseek2_ocr_gpu",
            tokens: 12,
            prompt_row: [5.2e-3, 5.2e-3],
            worst_row: [8.9e-3, 8.9e-3],
            median_row: [9.6e-4, 9.6e-4],
        },
    ),
    (
        5,
        MetalCase {
            file: "deepseek2_ocr_gpu_q8",
            tokens: 12,
            prompt_row: [2.6e-3, 2.6e-3],
            worst_row: [6.9e-3, 6.9e-3],
            median_row: [1.0e-3, 1.0e-3],
        },
    ),
    (
        5,
        MetalCase {
            file: "cogvlm_gpu",
            tokens: 12,
            prompt_row: [4.0e-4, 4.0e-4],
            worst_row: [4.7e-3, 4.7e-3],
            median_row: [5.1e-4, 5.1e-4],
        },
    ),
    (
        5,
        MetalCase {
            file: "cogvlm_gpu_q8",
            tokens: 12,
            prompt_row: [1.6e-4, 1.6e-4],
            worst_row: [2.1e-2, 2.1e-2],
            median_row: [8.7e-4, 8.7e-4],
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

/// PaddleOCR-VL's and CogVLM's layers are one wait for a batch of any size from
/// two rows, and for a token: a prompt fed to the decode stack token by token,
/// or left to the host, can answer within the limits too. The head after a
/// batch is a second wait where it is Q8_0, and where CogVLM's F16 one reads
/// more rows than the host multiplies. DeepSeek-OCR's routed layer waits for
/// its experts on the host, as every layer with a shared expert.
#[test]
#[ignore = "needs Metal"]
fn the_layers_of_a_batch_are_one_submission() {
    let _alone = alone();
    let prompt = common::engine_golden::aperiodic_prompt_of(513);
    for (file, head) in [
        ("paddleocr_gpu", [0, 0, 0, 0, 0]),
        ("paddleocr_gpu_q8", [1, 1, 1, 1, 1]),
        ("cogvlm_gpu", [0, 0, 0, 1, 1]),
        ("cogvlm_gpu_q8", [1, 1, 1, 1, 1]),
    ] {
        let d = load(file);
        for (rows, head) in [2, 5, 12, 40, 512].into_iter().zip(head) {
            let mut kv = d.config.new_kv_caches();
            let (n, _) = waits(|| d.forward_batch_last(&prompt[..rows], 0, &mut kv));
            assert_eq!(n, 1 + head, "{file}: {rows} rows");
            let (n, _) = waits(|| d.forward_token(prompt[rows], rows, &mut kv));
            assert_eq!(n, 1, "{file}: a token after {rows}");
        }
    }
}

/// Runs `f` where the decoder's own waits are counted.
fn waits<T: Send>(f: impl FnOnce() -> T + Send) -> (u64, T) {
    frink_core::par::decode_step(None, || {
        let before = metal_waits_on_this_thread();
        let out = f();
        (metal_waits_on_this_thread() - before, out)
    })
}
