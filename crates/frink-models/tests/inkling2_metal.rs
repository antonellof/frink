//! Inkling 2 (looped) on Metal, held to libllama's own Metal build at the
//! pin over the same file: `-ngl 99` with its f16 cache
//! (`fixtures/decode_steps/inkling2_loop_wide_metal*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! A prompt is one batch a ubatch, and ggml-metal multiplies a batch of
//! more than 8 rows in the GEMM, which rounds both operands to half: the
//! layers' products at 12 rows, the attention's two from 17, the routed
//! experts' from 32 (#1191). `inkling2_loop_wide` has every product wide
//! enough for it (`scripts/make_inkling2_fixture.py --wide`).
//!
//! libllama alone chose the file and the prompt: the first of a list
//! written before, `aperiodic_prompt` from seeds 1 to 8 over the fixture
//! seeds, on which 64 copies with the last bit of every F32 weight moved
//! (`moved` in `tools/oracle/prompt_margin.py`) keep every token.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::{cut, greedy_of, median_row, read_golden, worst_rows, STEPS};
use common::{argmax, graph_fixture_path, pin_backend, worst_vs, Backend};
use frink_metal::metal_waits_on_this_thread;
use frink_models::{load_inkling2_engine_from_path, Engine, Inkling2Engine, ServedEngine};

fn load() -> Inkling2Engine {
    pin_backend(Backend::Metal);
    let path = graph_fixture_path("inkling2_loop_wide");
    let Ok(ServedEngine::Inkling2(engine)) = load_inkling2_engine_from_path(path.as_ref()) else {
        panic!("the wide Inkling fixture loads");
    };
    assert_eq!(engine.device_refusal(), None);
    assert!(engine.new_state().on_device());
    *engine
}

/// How far libllama's 64 copies are from its answer, with tensor units and
/// without: the prompt's row, the worst of the 32 rows and the median one.
/// These are the limits themselves, not twice them.
struct Case {
    golden: &'static str,
    rows: usize,
    prompt_row: [f32; 2],
    worst_row: [f32; 2],
    median_row: [f32; 2],
}

const CASES: [Case; 5] = [
    // The layers' products round, the attention does not.
    Case {
        golden: "inkling2_loop_wide_metal_12",
        rows: 12,
        prompt_row: [3.2e-3, 2.2e-3],
        worst_row: [3.2e-3, 2.8e-3],
        median_row: [6.7e-4, 7.0e-4],
    },
    // The attention too.
    Case {
        golden: "inkling2_loop_wide_metal_20",
        rows: 20,
        prompt_row: [4.9e-3, 4.3e-3],
        worst_row: [5.3e-3, 6.1e-3],
        median_row: [2.4e-3, 2.8e-3],
    },
    // The routed experts too.
    Case {
        golden: "inkling2_loop_wide_metal_40",
        rows: 40,
        prompt_row: [1.2e-2, 1.6e-2],
        worst_row: [1.5e-2, 1.6e-2],
        median_row: [2.8e-3, 4.0e-3],
    },
    // The cache, the windows and the conv histories go from one batch to
    // the next.
    Case {
        golden: "inkling2_loop_wide_metal_40_by_20",
        rows: 20,
        prompt_row: [8.4e-3, 8.6e-3],
        worst_row: [8.4e-3, 1.0e-2],
        median_row: [1.5e-3, 2.1e-3],
    },
    // Two ubatches of one call, 512 and 88.
    Case {
        golden: "inkling2_loop_wide_metal_600",
        rows: 600,
        prompt_row: [7.8e-3, 5.8e-3],
        worst_row: [1.3e-2, 1.7e-2],
        median_row: [3.8e-3, 4.0e-3],
    },
];

/// llama.cpp's tokens, and its logits within its own spread.
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    let simd = usize::from(!frink_metal::gemm_on_tensor_units());
    let engine = load();
    let mut wrong = Vec::new();
    for case in &CASES {
        let name = format!("{}{}", case.golden, ["", "_simd"][simd]);
        let g = read_golden(&name);
        let got = greedy_of(&name, &engine, &g.prompt, &cut(&g.prompt, case.rows), STEPS);
        let far = [
            worst_vs(&got[0], &g.logits[0]),
            worst_rows(&got, &g.logits),
            median_row(&got, &g.logits, &name),
        ];
        let limits = [case.prompt_row, case.worst_row, case.median_row].map(|l| l[simd]);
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

/// Up to 8 rows nothing is rounded to half, so a prompt in short batches is
/// the same tokens one at a time but for the order of an f32 sum, and so is
/// what is decoded after it.
#[test]
#[ignore = "needs Metal"]
fn short_batches_are_the_single_tokens() {
    let engine = load();
    let prompt = read_golden("inkling2_loop_wide_metal_40").prompt;
    let one = greedy_of("by 1", &engine, &prompt, &cut(&prompt, 1), STEPS);
    for rows in [3, 8] {
        let what = format!("by {rows}");
        let got = greedy_of(&what, &engine, &prompt, &cut(&prompt, rows), STEPS);
        let worst = worst_rows(&got, &one);
        eprintln!("{what}: {worst:e}");
        assert!(worst < SHORT_TOL, "{what}: {worst:e}");
    }
}

/// Twice the most libllama's own Metal moves on this prompt between a batch
/// of one and one of 2, 3 or 8 (9.9e-4, at 3 rows without tensor units):
/// the few-row kernel sums in another order, and the file amplifies it.
const SHORT_TOL: f32 = 2e-3;

/// One command buffer and one wait a batch, a prompt past one ubatch being
/// two, all of it on the device. The attention's scratch is sized by the
/// keys in use, and a token of the decode gives it back.
#[test]
#[ignore = "needs Metal"]
fn a_batch_is_one_submission_and_its_scratch_is_the_keys_in_use() {
    let engine = load();
    let prompt = read_golden("inkling2_loop_wide_metal_600").prompt;
    let mut state = engine.new_state();
    let mut run = |tokens: &[usize], at: usize| {
        let waits = frink_core::par::decode_step(None, || {
            let before = metal_waits_on_this_thread();
            assert!(!engine.prefill(tokens, at, &mut state).is_empty());
            metal_waits_on_this_thread() - before
        });
        assert!(engine.failure(&state).is_none() && state.on_device());
        (
            waits,
            state.device_attention_bytes().expect("on the device"),
        )
    };
    let (short, few_keys) = run(&prompt[..40], 0);
    let (token, none) = run(&prompt[40..41], 40);
    let (past, _) = run(&prompt, 41);
    let (again, many_keys) = run(&prompt[..40], 641);
    assert_eq!([short, token, past, again], [1, 1, 2, 1]);
    assert_eq!(none, 0, "a token's attention needs no scratch");
    eprintln!("attention scratch: {few_keys} bytes at 40 keys, {many_keys} at 681");
    assert!(few_keys > 0 && few_keys * 4 < many_keys);
}
