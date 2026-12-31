//! GLM-5.3-Flash whole on Metal (`frink_metal::glm5_next`): libllama's
//! goldens for the f32 fixtures of `glm5_next_graphs.rs`, and for the Q8_0
//! one libllama's own Metal build at the pin, `-ngl 99` with its f16
//! cache. The CPU's answer to that file is another one: its Q8_0 product
//! rounds the activations to Q8_0 and Metal's does not.
//!
//! Up to 8 rows every product is f32 (`frink_metal::few_row`), and the
//! answer is held as close as the f16 cache allows. A wider batch takes
//! ggml-metal's GEMM, which rounds both operands to half;
//! `glm5_next_metal_f32_tiles.rs` holds the wide batch to the narrow ones'
//! distance with that rounding taken out.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;
use std::sync::atomic::Ordering::Relaxed;

use common::engine_golden::{
    aperiodic_prompt, cut, forced, greedy, greedy_of, median_row, read_golden, worst_rows, STEPS,
};
use common::{argmax, pin_backend, worst_vs, Backend, GRAPH_PROMPT};
use frink_core::kv_store::KvDtype;
use frink_metal::{metal_encode_stats, metal_waits_on_this_thread};
use frink_models::{Engine, Glm5NextEngine};

/// Held by every test: one counts the process's dispatches.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn alone() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

/// The bounded decay with a shared indexer, dense layers and clamps; the
/// free one without; no experts; and Q8_0.
const LAYOUTS: [&str; 4] = [
    "glm5_next",
    "glm5_next_open",
    "glm5_next_dense",
    "glm5_next_q8",
];

fn load_with(name: &str, expert_cache_bytes: Option<u64>) -> Glm5NextEngine {
    pin_backend(Backend::Metal);
    std::env::set_var("FRINK_CPU_INT_DOT", "0");
    let mut engine = common::glm5_next::load(name, expert_cache_bytes);
    engine.kv_dtype = KvDtype::F16;
    engine.flash_attn = Default::default();
    engine
}

/// An engine whose sequences are on the device.
fn load(name: &str) -> Glm5NextEngine {
    let engine = load_with(name, None);
    assert_eq!(engine.device_refusal(), None, "{name}");
    assert!(engine.new_state().on_device(), "{name}");
    engine
}

/// llama.cpp's tokens and, within `tol`, its logits.
fn check(engine: &Glm5NextEngine, golden: &str, batches: &[usize], tol: f32) {
    let g = read_golden(golden);
    let rows = greedy_of(golden, engine, &g.prompt, batches, STEPS);
    let worst = worst_rows(&rows, &g.logits);
    let what = format!("{golden} in {} batches from {}", batches.len(), batches[0]);
    eprintln!("{what}: worst |delta logit| {worst:e}");
    let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
    assert_eq!(tokens, g.tokens, "{what}: worst {worst:e}");
    assert!(worst < tol, "{what}: {worst:e}");
}

/// A short prompt that crosses the indexer's budget while it decodes, and
/// one far past it in batches that end inside a block, on its edge and
/// after every token.
#[test]
#[ignore = "needs Metal"]
fn every_layout_is_llama_cpps_on_metal() {
    let _alone = alone();
    for name in &LAYOUTS[..3] {
        let engine = load(name);
        check(&engine, name, &[6], 2e-2);
        for rows in [1, 7, 8] {
            let batches = cut(&aperiodic_prompt(), rows);
            check(&engine, &format!("{name}_long"), &batches, 2e-2);
        }
    }
    check(&load("glm5_next_mtp"), "glm5_next", &[6], 2e-2);
}

/// How far a row's best logit is above the next.
fn margin(row: &[f32]) -> f32 {
    let mut row = row.to_vec();
    row.sort_by(|a, b| b.total_cmp(a));
    row[0] - row[1]
}

/// The half-staged GEMM, and its block choices for 230 tokens at once,
/// feeding the golden's tokens. Beside each golden is what libllama's own
/// Metal build at the pin does with the same tokens and an f16 cache, on
/// the M5's tensor units and without them (`GGML_METAL_TENSOR_DISABLE`):
/// the median over the steps of its distance, and how many of its greedy
/// choices are others.
///
/// Two steps of the dense fixture are ties without the tensor units, and
/// are not counted there. At step 11 (position 240) blocks 6 and 40 score
/// 0.060 apart on libllama's CPU, 0.0021 on its Metal (0.0007 with its
/// flash attention) and -0.0021 here, and the last kept block is the other
/// one. At step 13 the golden's best two logits are 0.063 apart; libllama's
/// Metal is 0.030 from it there, and the GPU of CI's runner 0.054.
#[test]
#[ignore = "needs Metal"]
fn one_wide_batch_is_as_close_as_llama_cpps_own_metal() {
    let _alone = alone();
    let arm = usize::from(!frink_metal::gemm_on_tensor_units());
    for (name, golden, batches, theirs) in [
        (
            "glm5_next",
            "glm5_next_long",
            &[230][..],
            [(0.045, 1), (0.045, 1)],
        ),
        (
            "glm5_next_open",
            "glm5_next_open_long",
            &[230],
            [(0.030, 0), (0.029, 2)],
        ),
        (
            "glm5_next_dense",
            "glm5_next_dense_long",
            &[230],
            [(0.050, 1), (0.012, 0)],
        ),
        (
            "glm5_next",
            "glm5_next_long_cut",
            &[227, 3],
            [(0.040, 1), (0.036, 1)],
        ),
    ] {
        let (median, others) = theirs[arm];
        let ties: &[usize] = match (arm, golden) {
            (1, "glm5_next_dense_long") => &[11, 13],
            _ => &[],
        };
        let engine = load(name);
        let g = read_golden(golden);
        let mut state = engine.new_state();
        let rows = forced(&engine, &mut state, &g.prompt, batches, &g.tokens);
        let got = median_row(&rows, &g.logits, golden);
        assert!(got < 2.0 * median, "{golden}: {got:e}");
        let other = (rows.iter().zip(&g.tokens).zip(&g.logits).enumerate())
            .filter(|(i, ((r, &t), _))| argmax(r) != t && !ties.contains(i))
            .map(|(i, ((r, _), want))| (i, margin(want), worst_vs(r, want)))
            .collect::<Vec<_>>();
        assert!(
            other.len() <= others,
            "{golden}: other greedy choices (step, the golden's margin, distance): {other:?}"
        );
    }
}

/// Q8_0 matrices, heads, experts and a Q8_0 router: what llama.cpp answers
/// with the same file on Metal, tokens and logits.
#[test]
#[ignore = "needs Metal"]
fn q8_0_is_llama_cpps_own_metal() {
    let _alone = alone();
    let engine = load("glm5_next_q8");
    check(&engine, "glm5_next_q8_metal", &[6], 2e-2);
    for rows in [1, 7, 8] {
        let batches = cut(&aperiodic_prompt(), rows);
        check(&engine, "glm5_next_q8_metal_long", &batches, 2e-2);
    }
}

/// Sequences share the engine and nothing else: two fed in turns, one of
/// them past its stores' first growth, answer as each does alone, and so
/// does one started after another was dropped half way.
#[test]
#[ignore = "needs Metal"]
fn sequences_do_not_meet() {
    let _alone = alone();
    let engine = load("glm5_next");
    let (short, long) = (read_golden("glm5_next"), read_golden("glm5_next_long"));
    let (mut a, mut b) = (engine.new_state(), engine.new_state());
    let mut rows = [Vec::new(), Vec::new()];
    rows[0].push(engine.prefill(&short.prompt, 0, &mut a));
    for (i, part) in long.prompt.chunks(7).enumerate() {
        let row = engine.prefill(part, i * 7, &mut b);
        if (i + 1) * 7 >= long.prompt.len() {
            rows[1].push(row);
        }
    }
    for i in 0..STEPS - 1 {
        rows[0].push(engine.forward_token(short.tokens[i], short.prompt.len() + i, &mut a));
        rows[1].push(engine.forward_token(long.tokens[i], long.prompt.len() + i, &mut b));
    }
    for (rows, g) in rows.iter().zip([&short, &long]) {
        let worst = worst_rows(rows, &g.logits);
        assert!(worst < 2e-2, "{worst:e}");
    }
    let mut cancelled = engine.new_state();
    engine.prefill(&long.prompt[..100], 0, &mut cancelled);
    drop(cancelled);
    check(&engine, "glm5_next", &[6], 2e-2);
}

/// A sequence decodes across every growth of its stores: 600 tokens, whose
/// rows a narrower cut gives too.
#[test]
#[ignore = "needs Metal"]
fn a_growing_store_keeps_its_rows() {
    let _alone = alone();
    let engine = load("glm5_next_open");
    let prompt: Vec<usize> = aperiodic_prompt().into_iter().cycle().take(600).collect();
    let end = |batches: &[usize]| greedy(&engine, &prompt, batches, 4);
    let (eights, fives) = (end(&cut(&prompt, 8)), end(&cut(&prompt, 5)));
    let worst = worst_rows(&eights, &fives);
    eprintln!("600 tokens by 8 and by 5: {worst:e}");
    assert!(worst < 2e-2, "{worst:e}");
}

/// A batch the device did not finish ends its own sequence, by name, and
/// no other.
#[test]
#[ignore = "needs Metal"]
fn a_failed_batch_ends_its_own_sequence() {
    let _alone = alone();
    let engine = load("glm5_next");
    let (mut failed, mut other) = (engine.new_state(), engine.new_state());
    engine.prefill(&GRAPH_PROMPT, 0, &mut failed);
    let want = engine.prefill(&GRAPH_PROMPT, 0, &mut other);
    engine.fail_batch.store(1, Relaxed);
    assert!(engine.forward_token(3, 6, &mut failed).is_empty());
    let why = engine.failure(&failed).expect("named").to_string();
    assert!(why.contains("a test said so"), "{why}");
    assert!(engine.prefill(&[4, 5], 7, &mut failed).is_empty());
    assert!(engine.failure(&other).is_none());
    assert_eq!(engine.forward_token(argmax(&want), 6, &mut other).len(), 48);
    check(&engine, "glm5_next", &[6], 2e-2);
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
        let prompt: Vec<usize> = aperiodic_prompt().into_iter().cycle().take(600).collect();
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
    let mut f32_cache = load_with("glm5_next", None);
    f32_cache.kv_dtype = KvDtype::F32;
    let streamed = load_with("glm5_next_q8", Some(16 * 1024));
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
