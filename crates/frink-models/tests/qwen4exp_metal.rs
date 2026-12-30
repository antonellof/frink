//! Qwen4 whole on Metal (`frink_metal::qwen4exp`): libllama's goldens for
//! the f32 fixtures of `qwen4exp_graphs.rs`, and frink's host for the
//! Q8_0 one, whose golden is the int-dot kernels' (`qwen4exp_int_dot.rs`).
//!
//! # What a batch's width decides
//!
//! Up to 8 rows every product is f32 (`frink_metal::few_row`), and the
//! answer is held as close as the f16 cache allows. A wider batch takes
//! ggml-metal's GEMM, which rounds both operands to half, and these small
//! random models carry such a rounding far: a delta net's state multiplies
//! it and the indexer turns it into another choice of blocks. llama.cpp's
//! own Metal build at the pin, given the same tokens and an f16 cache, is
//! 0.13 from its CPU golden on `qwen4exp_dense_long`, 0.10 on
//! `qwen4exp_long` and 4.6 on `qwen4exp_merged_long`, with one, one and
//! four of the 32 greedy choices different. So one wide batch is checked
//! on the first two, feeding the golden's tokens.
//!
//! A binary of its own: a process computes on one backend, and the host
//! runs here only for a state made under a `HostScope`.
#![cfg(feature = "metal")]

mod common;
use common::engine_golden::{greedy, long_prompt, read_golden, worst_rows, STEPS};
use common::{argmax, pin_backend, worst_vs, Backend, GRAPH_PROMPT};
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::HostScope;
use frink_metal::{metal_encode_stats, metal_waits_on_this_thread};
use frink_models::{Engine, Qwen4expEngine};

/// Held by every test: one counts the process's dispatches.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn alone() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

/// Every layout.
const LAYOUTS: [&str; 5] = [
    "qwen4exp",
    "qwen4exp_merged",
    "qwen4exp_dense",
    "qwen4exp_mtp",
    "qwen4exp_q8",
];

fn load_with(name: &str, expert_cache_bytes: Option<u64>) -> Qwen4expEngine {
    pin_backend(Backend::Metal);
    std::env::set_var("FRINK_CPU_INT_DOT", "0");
    let mut engine = common::qwen4exp::load(name, expert_cache_bytes);
    engine.kv_dtype = KvDtype::F16;
    engine.flash_attn = Default::default();
    engine
}

/// An engine whose sequences are on the device.
fn load(name: &str) -> Qwen4expEngine {
    let engine = load_with(name, None);
    assert_eq!(engine.device_refusal(), None, "{name}");
    assert!(engine.new_state().on_device(), "{name}");
    engine
}

/// `prompt` in batches of at most `rows`.
fn cut(prompt: &[usize], rows: usize) -> Vec<usize> {
    prompt.chunks(rows).map(<[usize]>::len).collect()
}

/// The rows of `tokens` fed after `prompt`, whichever ones the engine
/// would have chosen.
fn forced(
    engine: &Qwen4expEngine,
    state: &mut <Qwen4expEngine as Engine>::State,
    prompt: &[usize],
    batches: &[usize],
    tokens: &[usize],
) -> Vec<Vec<f32>> {
    let (mut at, mut last) = (0, Vec::new());
    for &b in batches {
        last = engine.prefill(&prompt[at..at + b], at, state);
        at += b;
    }
    let mut rows = vec![last];
    for (i, &t) in tokens[..tokens.len() - 1].iter().enumerate() {
        rows.push(engine.forward_token(t, prompt.len() + i, state));
    }
    rows
}

/// The median over the steps of each row's distance. The largest is one
/// step where a rounding chose another block.
fn median_row(got: &[Vec<f32>], want: &[Vec<f32>], what: &str) -> f32 {
    let mut each: Vec<f32> = got.iter().zip(want).map(|(a, b)| worst_vs(a, b)).collect();
    each.sort_by(f32::total_cmp);
    let (median, worst) = (each[each.len() / 2], each[each.len() - 1]);
    eprintln!("{what}: |delta logit| median {median:e}, worst {worst:e}");
    median
}

/// llama.cpp's tokens and, within `tol`, its logits.
fn check(engine: &Qwen4expEngine, golden: &str, batches: &[usize], tol: f32) {
    let g = read_golden(golden);
    let rows = greedy(engine, &g.prompt, batches, STEPS);
    let worst = worst_rows(&rows, &g.logits);
    let what = format!("{golden} in {} batches from {}", batches.len(), batches[0]);
    eprintln!("{what}: worst |delta logit| {worst:e}");
    assert!(worst < tol, "{what}: {worst:e}");
    let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
    assert_eq!(tokens, g.tokens, "{what}");
}

/// Separate and merged tensors, three streams and four, experts and none,
/// the MTP block skipped: a short prompt, and one far past the indexer's
/// budget in batches that end inside a block, on its edge and after every
/// token.
#[test]
#[ignore = "needs Metal"]
fn every_layout_is_llama_cpps_on_metal() {
    let _alone = alone();
    let long = long_prompt();
    for name in &LAYOUTS[..3] {
        let engine = load(name);
        check(&engine, name, &[6], 2e-2);
        for rows in [1, 7, 8] {
            check(&engine, &format!("{name}_long"), &cut(&long, rows), 2e-2);
        }
    }
    check(&load("qwen4exp_mtp"), "qwen4exp", &[6], 2e-2);
}

/// The half-staged GEMM, and its block choices for 230 tokens at once.
#[test]
#[ignore = "needs Metal"]
fn one_wide_batch_is_as_close_as_llama_cpps_own_metal() {
    let _alone = alone();
    for (name, golden, batches) in [
        ("qwen4exp_dense", "qwen4exp_dense_long", vec![230]),
        ("qwen4exp", "qwen4exp_long", vec![230]),
        ("qwen4exp", "qwen4exp_long_cut", vec![227, 3]),
    ] {
        let engine = load(name);
        let g = read_golden(golden);
        let mut state = engine.new_state();
        let rows = forced(&engine, &mut state, &g.prompt, &batches, &g.tokens);
        let median = median_row(&rows, &g.logits, golden);
        assert!(median < 5e-2, "{golden}: {median:e}");
        let other = rows.iter().zip(&g.tokens).filter(|(r, &t)| argmax(r) != t);
        let other = other.count();
        assert!(other <= 2, "{golden}: {other} other greedy choices");
    }
}

/// Q8_0 matrices, experts and a Q8_0 router, against the host.
#[test]
#[ignore = "needs Metal"]
fn q8_0_answers_as_the_host_does() {
    let _alone = alone();
    let engine = load("qwen4exp_q8");
    let host = || {
        let _host = HostScope::new();
        engine.new_state()
    };
    assert!(!host().on_device());
    let long = long_prompt();
    let tokens: Vec<usize> = long.iter().rev().copied().take(12).collect();
    for (prompt, rows, tol) in [
        (&GRAPH_PROMPT[..], 6, 1e-2),
        (&long, 1, 1e-2),
        (&long, 8, 1e-2),
        (&long, 230, 9.0),
    ] {
        let batches = cut(prompt, rows);
        let want = forced(&engine, &mut host(), prompt, &batches, &tokens);
        let got = forced(&engine, &mut engine.new_state(), prompt, &batches, &tokens);
        let median = median_row(&got, &want, &format!("q8, batches of {rows}"));
        assert!(median < tol, "batches of {rows}: {median:e}");
    }
}

/// One command buffer and one wait a batch, whatever its width, and a
/// prompt past one ubatch is cut by [`Engine::prefill`] itself.
#[test]
#[ignore = "needs Metal"]
fn a_batch_is_one_submission() {
    let _alone = alone();
    for name in LAYOUTS {
        let engine = load(name);
        let mut state = engine.new_state();
        let prompt: Vec<usize> = long_prompt().into_iter().cycle().take(600).collect();
        // The engine's steps run on a worker, and stay on it when they are
        // called from one.
        let waits = |f: &mut (dyn FnMut() + Send)| {
            frink_core::par::decode_step(None, || {
                let before = metal_waits_on_this_thread();
                f();
                metal_waits_on_this_thread() - before
            })
        };
        let short = waits(&mut || drop(engine.prefill(&prompt[..40], 0, &mut state)));
        assert_eq!(short, 1, "{name}: a prompt");
        let token = waits(&mut || drop(engine.forward_token(3, 40, &mut state)));
        assert_eq!(token, 1, "{name}: a token");
        let past = waits(&mut || drop(engine.prefill(&prompt, 41, &mut state)));
        assert_eq!(past, 2, "{name}: two ubatches");
    }
}

/// What the device does not serve is named, and such a sequence runs on
/// the host without a dispatch.
#[test]
#[ignore = "needs Metal"]
fn what_the_device_cannot_run_is_refused_by_name() {
    let _alone = alone();
    let mut f32_cache = load_with("qwen4exp", None);
    f32_cache.kv_dtype = KvDtype::F32;
    let streamed = load_with("qwen4exp_q8", Some(16 * 1024));
    for (engine, why) in [(&f32_cache, "not f16"), (&streamed, "streamed")] {
        let refusal = engine.device_refusal().expect("refused");
        assert!(refusal.contains(why), "{refusal}");
        let before = metal_encode_stats().dispatches;
        let mut state = engine.new_state();
        assert!(!state.on_device());
        engine.prefill(&GRAPH_PROMPT, 0, &mut state);
        engine.forward_token(3, GRAPH_PROMPT.len(), &mut state);
        assert_eq!(metal_encode_stats().dispatches, before, "{why}");
    }
}
