//! Gemma 4 on Metal, held to libllama's own Metal build at the pin over the
//! same files: `-ngl 99` with its f16 cache and flash attention
//! (`fixtures/decode_steps/gemma4_{wide,wide_kv_as_v,q8}_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! A prompt is one batch a ubatch, and ggml-metal multiplies a batch of more
//! than 8 rows in the GEMM, which rounds both operands to half. Frink took an
//! F32 file's prompt a token at a time, and ran the layers that share
//! another's K/V on every row where llama.cpp runs them on the last (#1192).
//! A file without `attn_v` on its full layers ran on the host (#1198).
//!
//! The files have products wide enough for the GEMM and heads ggml-metal has
//! flash attention for; `gemma4_q8` holds what a quantized release quantizes
//! in Q8_0 (`scripts/make_gemma4_fixture.py` with `--wide`, `--wide
//! --no-full-attn-v` and `--q8`, which says how libllama alone chose their
//! seeds).
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::{
    cut, greedy_of, median_row, metal_limit, read_golden, worst_rows, STEPS,
};
use common::{argmax, graph_fixture_path, pin_backend, worst_vs, Backend};
use frink_gguf::GgufFile;
use frink_metal::metal_waits_on_this_thread;
use frink_models::gemma4_gguf_loader::load_gemma4_engine;
use frink_models::{Engine, Gemma4Engine};

fn load(name: &str) -> Gemma4Engine {
    pin_backend(Backend::Metal);
    let file = GgufFile::open(graph_fixture_path(name)).expect("fixture opens");
    load_gemma4_engine(&file).expect("fixture loads")
}

/// How far libllama's 64 copies with the last bit of every F32 weight moved
/// are from its answer, with tensor units and without: the prompt's row, the
/// worst of the 32 rows and the median one. These are the limits themselves,
/// not twice them, and were fixed before Frink ran on the goldens. The Q8_0
/// file's are of its twin stored as F32, which is within 1.2e-3 of it.
///
/// GitHub's virtual Mac has twice them ([`metal_limit`]), since two were missed
/// there with libllama's tokens: 5.3e-3 of 4.2e-3 on the prompt's row of 20
/// tokens and 1.9e-3 of 1.8e-3 on the median row of 600, where the same build is
/// at 2.1e-3 and 7.4e-4 on an M5 Max without its tensor units. Twice would let
/// most prompts fed a token at a time pass;
/// [`a_prompt_is_one_submission_a_ubatch`] catches those on every GPU.
struct Case {
    file: &'static str,
    tokens: usize,
    prompt_row: [f32; 2],
    worst_row: [f32; 2],
    median_row: [f32; 2],
}

const CASES: [Case; 12] = [
    // The layers' products round, the attention does not.
    Case {
        file: "gemma4_wide",
        tokens: 12,
        prompt_row: [2.2e-3, 3.3e-3],
        worst_row: [2.4e-3, 3.3e-3],
        median_row: [9.1e-4, 8.7e-4],
    },
    // The attention too.
    Case {
        file: "gemma4_wide",
        tokens: 20,
        prompt_row: [4.8e-3, 4.2e-3],
        worst_row: [1.6e-2, 1.1e-2],
        median_row: [2.9e-3, 2.5e-3],
    },
    Case {
        file: "gemma4_wide",
        tokens: 40,
        prompt_row: [5.4e-3, 6.5e-3],
        worst_row: [1.1e-2, 1.2e-2],
        median_row: [2.9e-3, 2.9e-3],
    },
    // Two ubatches, 512 and 88: nothing of the first is read but its K/V.
    Case {
        file: "gemma4_wide",
        tokens: 600,
        prompt_row: [6.0e-3, 5.0e-3],
        worst_row: [6.0e-3, 5.8e-3],
        median_row: [1.8e-3, 1.8e-3],
    },
    // V is K's product on the full layers.
    Case {
        file: "gemma4_wide_kv_as_v",
        tokens: 12,
        prompt_row: [2.8e-3, 3.1e-3],
        worst_row: [2.9e-3, 3.1e-3],
        median_row: [1.0e-3, 1.0e-3],
    },
    Case {
        file: "gemma4_wide_kv_as_v",
        tokens: 20,
        prompt_row: [8.8e-3, 8.1e-3],
        worst_row: [8.8e-3, 9.8e-3],
        median_row: [1.9e-3, 1.9e-3],
    },
    Case {
        file: "gemma4_wide_kv_as_v",
        tokens: 40,
        prompt_row: [8.9e-3, 1.1e-2],
        worst_row: [8.9e-3, 1.1e-2],
        median_row: [2.7e-3, 2.4e-3],
    },
    Case {
        file: "gemma4_wide_kv_as_v",
        tokens: 600,
        prompt_row: [5.2e-3, 5.2e-3],
        worst_row: [5.2e-3, 5.6e-3],
        median_row: [1.8e-3, 1.7e-3],
    },
    Case {
        file: "gemma4_q8",
        tokens: 12,
        prompt_row: [3.2e-3, 3.4e-3],
        worst_row: [3.9e-3, 4.0e-3],
        median_row: [1.2e-3, 1.2e-3],
    },
    Case {
        file: "gemma4_q8",
        tokens: 20,
        prompt_row: [1.9e-2, 1.5e-2],
        worst_row: [1.9e-2, 1.5e-2],
        median_row: [3.8e-3, 3.6e-3],
    },
    Case {
        file: "gemma4_q8",
        tokens: 40,
        prompt_row: [1.3e-2, 7.5e-3],
        worst_row: [1.8e-2, 1.3e-2],
        median_row: [4.5e-3, 4.4e-3],
    },
    Case {
        file: "gemma4_q8",
        tokens: 600,
        prompt_row: [9.9e-3, 7.7e-3],
        worst_row: [1.4e-2, 1.2e-2],
        median_row: [2.8e-3, 2.8e-3],
    },
];

/// llama.cpp's tokens, and its logits within its own spread. 40 tokens are
/// also fed as two batches of 20, which is the same answer in libllama.
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    let simd = usize::from(!frink_metal::gemm_on_tensor_units());
    let mut wrong = Vec::new();
    for case in &CASES {
        let engine = load(case.file);
        let name = format!("{}_metal_{}{}", case.file, case.tokens, ["", "_simd"][simd]);
        let g = read_golden(&name);
        assert_eq!(g.prompt.len(), case.tokens, "{name}");
        let limits =
            [case.prompt_row, case.worst_row, case.median_row].map(|l| metal_limit(l[simd]));
        let batches: &[usize] = if case.tokens == 40 {
            &[40, 20]
        } else {
            &[case.tokens]
        };
        for &rows in batches {
            let got = greedy_of(&name, &engine, &g.prompt, &cut(&g.prompt, rows), STEPS);
            let far = [
                worst_vs(&got[0], &g.logits[0]),
                worst_rows(&got, &g.logits),
                median_row(&got, &g.logits, &name),
            ];
            let tokens: Vec<usize> = got.iter().map(|r| argmax(r)).collect();
            let shown = [far, limits].map(|f| f.map(|x| format!("{x:.1e}")).join(" "));
            let line = format!(
                "{name} by {rows}: prompt, worst, median row {}",
                shown.join(" of ")
            );
            eprintln!("{line}, tokens {}", tokens == g.tokens);
            if tokens != g.tokens || far.iter().zip(limits).any(|(f, l)| f.is_nan() || *f >= l) {
                wrong.push(line);
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// One command buffer and one wait a ubatch, whatever the file's matrices are
/// stored as: a prompt is a batch. A quantized output head is one more, for
/// the last row.
#[test]
#[ignore = "needs Metal"]
fn a_prompt_is_one_submission_a_ubatch() {
    for (file, head) in [
        ("gemma4_wide", 0),
        ("gemma4_wide_kv_as_v", 0),
        ("gemma4_q8", 1),
        ("gemma4", 0),
    ] {
        let engine = load(file);
        let prompt = common::engine_golden::aperiodic_prompt_of(600);
        let waits = |rows: usize| {
            let mut state = engine.new_state();
            frink_core::par::decode_step(None, || {
                let before = metal_waits_on_this_thread();
                assert!(!engine.prefill(&prompt[..rows], 0, &mut state).is_empty());
                metal_waits_on_this_thread() - before
            })
        };
        assert_eq!([waits(40), waits(600)], [1 + head, 2 + head], "{file}");
    }
}
