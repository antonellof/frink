//! MiniMax-01 on Metal, held to libllama's own Metal build at the pin over
//! the same files: `-ngl 99` with its f16 cache and flash attention
//! (`fixtures/decode_steps/minimax_01*_metal*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without. The CPU's
//! goldens are in `minimax_01_graphs.rs`.
//!
//! The lightning layers multiplied a row at a time while ggml-metal rounds
//! a batch, and gave other tokens (#1184). `minimax_01_wide` has the 128
//! wide heads of the real model, where the products inside the attention
//! are rounded too.
//!
//! Flash attention is forced in these goldens. For the heads of `minimax_01`
//! and `minimax_01_fused_qkv` ggml-metal has no flash kernel, so libllama ran
//! that attention on its CPU, and its default run computes plain products and a
//! softmax on the GPU. They stay on the forced form, which is the one Frink
//! runs (ADR 0009): against the default run Frink's median row is up to 2.1e-2
//! away, as far as a row at a time was before #1184, so the goldens would
//! no longer catch that. `minimax_01_wide` holds the default run, which keeps
//! flash attention on for its heads (#1217).
//!
//! libllama alone chose the prompts and the wide file: the first of a list
//! written before, `aperiodic_prompt` from seeds 1 to 8 over four fixture
//! seeds, on which 64 copies with the last bit of every F32 weight moved
//! (`moved` in `tools/oracle/prompt_margin.py`) keep every token.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::{aperiodic_prompt_of, median_row, read_golden, worst_rows, STEPS};
use common::{argmax, load_graph_fixture, pin_backend, worst_vs, Backend};
use frink_core::kv_store::{KvDtype, KvTypes};
use frink_models::Decoder;

fn load(name: &str) -> Decoder {
    pin_backend(Backend::Metal);
    let mut d = load_graph_fixture(name);
    d.config.kv_types = KvTypes::same(KvDtype::F16);
    d
}

/// The prompt in batches of at most `rows`, then a token at a time, each the
/// argmax of the row before, over the f16 cache. `Engine::prefill` is a
/// token at a time on this decoder, so it would not do.
fn greedy(d: &Decoder, prompt: &[usize], rows: usize) -> Vec<Vec<f32>> {
    let mut kv = d.config.new_kv_caches();
    let mut out = vec![Vec::new()];
    for (i, batch) in prompt.chunks(rows).enumerate() {
        out[0] = d.forward_batch_last(batch, i * rows, &mut kv);
    }
    while out.len() < STEPS {
        let next = argmax(&out[out.len() - 1]);
        out.push(d.forward_token(next, prompt.len() + out.len() - 1, &mut kv));
    }
    out
}

/// How far libllama's copies are from its answer, with tensor units and
/// without: the prompt's row, and the median row of the 32. One logit of
/// one row moves by up to 1.8e-1.
///
/// These are the limits themselves, not twice them: a row at a time, as
/// before #1184, is 2.1e-2 or more on the median row, and frink is within
/// 5.0e-3.
struct Case {
    golden: &'static str,
    file: &'static str,
    rows: usize,
    prompt_row: [f32; 2],
    median_row: [f32; 2],
}

const CASES: [Case; 4] = [
    Case {
        golden: "minimax_01_metal",
        file: "minimax_01",
        rows: 20,
        prompt_row: [1.0e-1, 5.7e-2],
        median_row: [1.2e-2, 1.9e-2],
    },
    Case {
        golden: "minimax_01_fused_qkv_metal",
        file: "minimax_01_fused_qkv",
        rows: 20,
        prompt_row: [2.1e-2, 1.4e-2],
        median_row: [6.9e-3, 7.0e-3],
    },
    // Over 32 tokens all four products inside the attention round.
    Case {
        golden: "minimax_01_wide_metal",
        file: "minimax_01_wide",
        rows: 40,
        prompt_row: [1.2e-2, 1.6e-2],
        median_row: [1.2e-2, 9.9e-3],
    },
    // Two batches of 20: the two over the head's width round, and the
    // state goes from one batch to the next.
    Case {
        golden: "minimax_01_wide_metal_by_20",
        file: "minimax_01_wide",
        rows: 20,
        prompt_row: [2.4e-2, 1.3e-2],
        median_row: [1.1e-2, 1.5e-2],
    },
];

/// llama.cpp's tokens, and its logits within its own spread.
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    let simd = usize::from(!frink_metal::gemm_on_tensor_units());
    let mut wrong = Vec::new();
    for case in &CASES {
        let name = format!("{}{}", case.golden, ["", "_simd"][simd]);
        let (g, d) = (read_golden(&name), load(case.file));
        let got = greedy(&d, &g.prompt, case.rows);
        let prompt = worst_vs(&got[0], &g.logits[0]);
        let median = median_row(&got, &g.logits, &name);
        let tokens: Vec<usize> = got.iter().map(|r| argmax(r)).collect();
        let line = format!("{name}: prompt {prompt:.1e}, median row {median:.1e}");
        eprintln!("{line}, tokens {}", tokens == g.tokens);
        if tokens != g.tokens || prompt >= case.prompt_row[simd] || median >= case.median_row[simd]
        {
            wrong.push(line);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// Up to 8 rows nothing rounds, so a prompt in short batches is the same
/// tokens one at a time, and so is what is decoded after it.
#[test]
#[ignore = "needs Metal"]
fn short_batches_are_the_single_tokens() {
    for file in ["minimax_01", "minimax_01_wide"] {
        let d = load(file);
        let prompt = aperiodic_prompt_of(24);
        let one = greedy(&d, &prompt, 1);
        for rows in [3, 8] {
            let got = greedy(&d, &prompt, rows);
            let worst = worst_rows(&got, &one);
            eprintln!("{file} by {rows}: {worst:e}");
            assert!(worst < SHORT_TOL, "{file} by {rows}: {worst:e}");
        }
    }
}

/// 1.1e-5 on an M5 Max, the order of an f32 sum.
const SHORT_TOL: f32 = 1e-4;
