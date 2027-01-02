//! The end of a prompt on Metal, held to libllama's own Metal build at the pin:
//! the last layer's FFN runs on the output row alone (`inp_out_ids`), and F16
//! matrices run on the prefill stack as Q8_0 ones do. `-ngl 99` with its f16
//! cache and flash attention on auto
//! (`fixtures/decode_steps/{llama,deepseek}_gpu*_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! `llama` runs as one stack, and with one layer by itself; `deepseek` a layer
//! at a time, the second with its experts and the shared one
//! (`scripts/make_output_row_fixture.py`, which says how libllama alone chose
//! files and prompts). The file with biases in its FFN is
//! `ffn_bias_metal.rs`'s.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::metal_limit;
use common::metal_cases::{hold_pieces_to_libllamas_metal, hold_to_libllamas_metal, MetalCase};
use common::{alone, load_graph_fixture, pin_backend, worst_vs, Backend};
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
const CASES: [MetalCase; 20] = [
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
const PIECES: [(usize, MetalCase); 5] = [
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
///
/// Sabotage: in `OutputRowTrim::outputs`, return `All`; red on `llama`. In the
/// decoder's `did_metal_prefill` arm, leave out `trim.apply`; red on `deepseek`.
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

/// Runs `f` where the decoder's own waits are counted.
fn waits<T: Send>(f: impl FnOnce() -> T + Send) -> (u64, T) {
    frink_core::par::decode_step(None, || {
        let before = metal_waits_on_this_thread();
        let out = f();
        (metal_waits_on_this_thread() - before, out)
    })
}

/// An F16 prompt's layers are one submission, as a Q8_0 one's are. The head is
/// another for Q8_0; one row of an F16 head is the host's.
///
/// Sabotage: in `metal_prefill.rs`, take `mul_mm_sg_launch` for `gemm`; red.
#[test]
#[ignore = "needs Metal"]
fn a_float_prompt_is_as_few_submissions_as_a_quantized_one() {
    let _alone = alone();
    let prompt = common::engine_golden::aperiodic_prompt_of(512);
    for (file, want) in [("llama_gpu", 1), ("llama_gpu_q8", 2)] {
        let d = load(file);
        for rows in [1, 2, 12, 40, 512] {
            let mut kv = d.config.new_kv_caches();
            let (n, _) = waits(|| d.forward_batch_last(&prompt[..rows], 0, &mut kv));
            assert_eq!(n, want, "{file}: {rows} rows");
        }
    }
}

/// Where a prompt is cut moves no bit of these F32 files: libllama's Metal
/// answers each the same for all of these cuts, as its kernels for matrices
/// this narrow do not go by the number of rows. Frink ran a chunk of one row
/// on the host's norms and sums, up to 5e-5 from the same row in a longer one.
///
/// Sabotage: in `decoder/batch.rs`, ask `batch_size >= 2` before the stack and
/// before the launch of one layer; red.
#[test]
#[ignore = "needs Metal"]
fn where_a_prompt_is_cut_moves_no_bit() {
    let _alone = alone();
    let prompt: Vec<usize> = (1..=8).collect();
    for file in ["mistral3", "exaone", "smollm3", "seed_oss", "ernie4_5"] {
        let d = load(file);
        let run = |cuts: &[usize]| {
            let (mut kv, mut pos, mut out) = (d.config.new_kv_caches(), 0, vec![]);
            for &rows in cuts {
                out = d.forward_batch_last(&prompt[pos..pos + rows], pos, &mut kv);
                pos += rows;
            }
            assert_eq!(pos, prompt.len());
            out.iter().map(|x| x.to_bits()).collect::<Vec<u32>>()
        };
        let whole = run(&[8]);
        for cuts in [&[3usize, 3, 2][..], &[7, 1], &[1, 1, 1, 1, 3, 1]] {
            assert!(run(cuts) == whole, "{file}: {cuts:?}");
        }
    }
}

/// A caller that reads every row still gets every row: each is what the prompt
/// that ends there answers, and the next row is far from it.
#[test]
#[ignore = "needs Metal"]
fn a_caller_that_reads_every_row_gets_every_row() {
    let _alone = alone();
    let prompt = common::engine_golden::aperiodic_prompt_of(20);
    for file in [
        "llama_gpu",
        "llama_gpu_q8",
        "llama_gpu_one_layer",
        "deepseek_gpu_q8",
    ] {
        let d = load(file);
        let fresh = || d.config.new_kv_caches();
        let (rows, hidden) = d.forward_batch_with_hidden(&prompt, 0, &mut fresh());
        assert_eq!((rows.len(), hidden.len()), (20, 20), "{file}");
        for (r, row) in rows.iter().enumerate() {
            let alone = d.forward_batch_last(&prompt[..=r], 0, &mut fresh());
            let (far, next) = (worst_vs(row, &alone), worst_vs(&rows[(r + 1) % 20], &alone));
            assert!(far * 20.0 < next, "{file}, row {r}: {far:.1e}, {next:.1e}");
        }
    }
}
