//! SmallThinker on Metal, held to libllama's own Metal build at the pin over
//! the same files: `-ngl 99`, an f16 cache and flash attention on auto, which
//! libllama turns off for heads this narrow
//! (`fixtures/decode_steps/smallthinker{,_swa2}_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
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

use common::engine_golden::{greedy_of, median_row, read_golden, worst_rows, STEPS};
use common::{argmax, load_graph_fixture, pin_backend, worst_vs, Backend};

/// How far libllama's 64 copies with the last bit of every F32 weight moved
/// are from its answer, with tensor units and without: the prompt's row, the
/// worst of the 32 rows and the median one. These are the limits themselves,
/// not twice them, and were fixed before Frink ran on the goldens.
struct Case {
    file: &'static str,
    tokens: usize,
    prompt_row: [f32; 2],
    worst_row: [f32; 2],
    median_row: [f32; 2],
}

const CASES: [Case; 4] = [
    Case {
        file: "smallthinker",
        tokens: 12,
        prompt_row: [3.0e-4, 5.5e-4],
        worst_row: [3.0e-4, 5.6e-4],
        median_row: [1.3e-4, 2.9e-4],
    },
    Case {
        file: "smallthinker",
        tokens: 40,
        prompt_row: [8.2e-4, 3.7e-4],
        worst_row: [8.2e-4, 4.6e-4],
        median_row: [4.3e-4, 2.7e-4],
    },
    Case {
        file: "smallthinker_swa2",
        tokens: 12,
        prompt_row: [4.0e-4, 4.7e-4],
        worst_row: [4.0e-4, 4.7e-4],
        median_row: [9.2e-5, 3.2e-4],
    },
    Case {
        file: "smallthinker_swa2",
        tokens: 40,
        prompt_row: [5.3e-4, 3.8e-4],
        worst_row: [6.6e-4, 5.9e-4],
        median_row: [3.1e-4, 2.8e-4],
    },
];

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
        let limits = [case.prompt_row, case.worst_row, case.median_row].map(|l| l[simd]);
        let got = greedy_of(&name, &d, &g.prompt, &[case.tokens], STEPS);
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
