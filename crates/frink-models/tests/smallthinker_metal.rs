//! SmallThinker on Metal, held to libllama's own Metal build at the pin over
//! the same files: `-ngl 99`, an f16 cache and flash attention on auto
//! (`fixtures/decode_steps/smallthinker*_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! libllama turns flash attention off for the heads of 8 that two of the files
//! have, and Frink does not (ADR 0009). That shows with a prompt of 40 and
//! not of 12, so those two have 12, and `smallthinker_wide`, with heads of 32, one of 40.
//! `scripts/make_smallthinker_fixture.py --wide` makes it; libllama alone chose
//! its seed and prompt, the first whose 64 copies keep every token and where the
//! lowest index takes a wrong expert in the prompt and in the steps.
//!
//! Its router is a sigmoid without a bias, which ggml-metal does not fuse:
//! the experts come from its argsort, and of equal scores that takes others
//! than the lowest index (#1193, `frink_quant::tie_order`). The fixtures'
//! routers give equal scores often, all of a row's at times, so the order
//! shows in the logits.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::{median_row, metal_limit, read_golden, worst_rows, STEPS};
use common::{argmax, graph_caches, load_graph_fixture, pin_backend, worst_vs, Backend};
use frink_models::Decoder;

/// How far libllama's 64 copies with the last bit of every F32 weight moved
/// are from its answer, with tensor units and without: the prompt's row, the
/// worst of the 32 rows and the median one. These are the limits themselves,
/// not twice them, and were fixed before Frink ran on the goldens. On
/// GitHub's virtual Mac they are doubled ([`metal_limit`]); the lowest index
/// misses `smallthinker_wide`'s worst row by 100 times, so it shows there too.
struct Case {
    file: &'static str,
    tokens: usize,
    prompt_row: [f32; 2],
    worst_row: [f32; 2],
    median_row: [f32; 2],
}

const CASES: [Case; 3] = [
    Case {
        file: "smallthinker",
        tokens: 12,
        prompt_row: [3.0e-4, 5.5e-4],
        worst_row: [3.0e-4, 5.6e-4],
        median_row: [1.3e-4, 2.9e-4],
    },
    Case {
        file: "smallthinker_swa2",
        tokens: 12,
        prompt_row: [4.0e-4, 4.7e-4],
        worst_row: [4.0e-4, 4.7e-4],
        median_row: [9.2e-5, 3.2e-4],
    },
    Case {
        file: "smallthinker_wide",
        tokens: 40,
        prompt_row: [2.2e-3, 2.6e-3],
        worst_row: [5.6e-3, 1.9e-2],
        median_row: [2.0e-3, 1.9e-3],
    },
];

/// The prompt as one batch, as `frink` and the server feed it, then a token at
/// a time. `engine_golden::greedy` would feed the prompt by single tokens too:
/// `Engine::prefill` is not `Decoder`'s batch.
fn decoded(d: &Decoder, prompt: &[usize]) -> Vec<Vec<f32>> {
    let mut caches = graph_caches(d);
    let mut rows = vec![d.forward_batch_last(prompt, 0, &mut caches)];
    while rows.len() < STEPS {
        let next = argmax(&rows[rows.len() - 1]);
        rows.push(d.forward_token(next, prompt.len() + rows.len() - 1, &mut caches));
    }
    rows
}

/// llama.cpp's tokens, and its logits within its own spread.
#[test]
#[ignore = "needs Metal"]
fn equal_router_scores_take_llama_cpps_experts() {
    pin_backend(Backend::Metal);
    let simd = usize::from(!frink_metal::gemm_on_tensor_units());
    let mut wrong = Vec::new();
    for case in &CASES {
        let d = load_graph_fixture(case.file);
        let name = format!("{}_metal_{}{}", case.file, case.tokens, ["", "_simd"][simd]);
        let g = read_golden(&name);
        assert_eq!(g.prompt.len(), case.tokens, "{name}");
        let limits =
            [case.prompt_row, case.worst_row, case.median_row].map(|l| metal_limit(l[simd]));
        let got = decoded(&d, &g.prompt);
        let far = [
            worst_vs(&got[0], &g.logits[0]),
            worst_rows(&got, &g.logits),
            median_row(&got, &g.logits, &name),
        ];
        let tokens: Vec<usize> = got.iter().map(|r| argmax(r)).collect();
        let shown = [far, limits].map(|f| f.map(|x| format!("{x:.1e}")).join(" "));
        let line = format!("{name}: prompt, worst, median row {}", shown.join(" of "));
        eprintln!("{line}, tokens {}", tokens == g.tokens);
        if tokens != g.tokens || far.iter().zip(limits).any(|(f, l)| f.is_nan() || *f >= l) {
            wrong.push(line);
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
