//! DeepSeek-V4 whole on Metal (`frink_metal::deepseek4`), held to libllama's
//! own Metal build at the pin, `-ngl 99` with its f16 cache, and for the f32
//! file to its CPU's goldens too. The CPU's answer to the Q8_0 and MXFP4
//! files is another one: its products round the activations to Q8_0 and
//! Metal's do not.
//!
//! Up to 8 rows every product is f32 (`frink_metal::few_row`), and the
//! answer is held as close as the f16 cache allows. A wider batch takes
//! ggml-metal's GEMM, which rounds both operands to half;
//! `deepseek4_metal_f32_tiles.rs` holds the wide batch to the narrow ones'
//! distance with that rounding taken out.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;
use std::sync::atomic::Ordering::Relaxed;

use common::deepseek4::{greedy, metal_tol, read_golden, worst_rows, STEPS};
use common::engine_golden::{
    aperiodic_prompt, aperiodic_prompt_of, assert_growing_keeps_the_rows, cut, greedy_of,
};
use common::{argmax, pin_backend, Backend, GRAPH_PROMPT};
use frink_core::kv_store::KvDtype;
use frink_metal::{metal_encode_stats, metal_waits_on_this_thread};
use frink_models::{Deepseek4Engine, Engine};

/// Held by every test: one counts the process's dispatches.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn alone() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

/// F32, Q8_0, and MXFP4 experts with BF16 hyper-connections.
const LAYOUTS: [&str; 3] = ["deepseek4", "deepseek4_q8", "deepseek4_mxfp4"];

/// libllama's medians for [`a_wide_batch_costs_what_it_costs_llama_cpp`],
/// by [`LAYOUTS`]: on the tensor units and without them.
const WIDE_MEDIANS: [[f32; 2]; 3] = [[0.0287, 0.0248], [0.0256, 0.0190], [0.0194, 0.0190]];

fn load_with(name: &str, expert_cache_bytes: Option<u64>) -> Deepseek4Engine {
    pin_backend(Backend::Metal);
    std::env::set_var("FRINK_CPU_INT_DOT", "0");
    let mut engine = common::deepseek4::load(name, expert_cache_bytes);
    engine.kv_dtype = KvDtype::F16;
    engine.flash_attn = Default::default();
    engine
}

/// An engine whose sequences are on the device.
fn load(name: &str) -> Deepseek4Engine {
    let engine = load_with(name, None);
    assert_eq!(engine.device_refusal(), None, "{name}");
    assert!(engine.new_state().on_device(), "{name}");
    engine
}

/// llama.cpp's tokens and, within `tol`, its logits.
fn check(engine: &Deepseek4Engine, golden: &str, batches: &[usize], tol: f32) {
    let g = read_golden(golden);
    let rows = greedy_of(golden, engine, &g.prompt, batches, STEPS);
    let worst = worst_rows(&rows, &g.logits);
    let what = format!("{golden} in {} batches from {}", batches.len(), batches[0]);
    eprintln!("{what}: worst |delta logit| {worst:e}");
    let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
    assert_eq!(tokens, g.tokens, "{what}: worst {worst:e}");
    assert!(worst < tol, "{what}: {worst:e}");
}

/// A short prompt, and one past the indexer's budget and the first block of
/// 128, in batches that end inside a block, on its edge and after every
/// token.
#[test]
#[ignore = "needs Metal"]
fn every_layout_is_llama_cpps_on_metal() {
    let _alone = alone();
    for name in LAYOUTS {
        let engine = load(name);
        check(&engine, &format!("{name}_metal"), &[6], 1e-2);
        for kind in ["long", "aperiodic"] {
            let golden = format!("{name}_metal_{kind}");
            let prompt = read_golden(&golden).prompt;
            for rows in [1, 3, 7, 8] {
                check(&engine, &golden, &cut(&prompt, rows), metal_tol(&golden));
            }
        }
    }
}

/// The f32 file's goldens from the CPU and its f32 cache, which CI's oracle
/// regenerates. An f16 cache alone moves libllama's own CPU answer by up to
/// 2.0e-2. Only the short prompt: to `deepseek4_long` libllama's CPU and Metal,
/// whose attention rounds the query to half, are 1.6 apart.
#[test]
#[ignore = "needs Metal"]
fn f32_is_the_cpus_within_the_f16_cache() {
    let _alone = alone();
    let engine = load("deepseek4");
    check(&engine, "deepseek4", &[6], 3e-2);
    check(&load("deepseek4_mtp"), "deepseek4", &[6], 3e-2);
}

/// What the half-staged GEMM costs a prompt of 48 tokens in one batch: the
/// median, over 40 prompts, of its distance from the same prompt in sevens,
/// whose products are f32. One prompt says little, because a rounding that
/// moves a block or an expert past another changes the logits by up to 3:
/// libllama's own Metal at the pin, with an f16 cache and the same prompts,
/// has the medians named here, on the M5's tensor units and without them.
#[test]
#[ignore = "needs Metal"]
fn a_wide_batch_costs_what_it_costs_llama_cpp() {
    let _alone = alone();
    let mut stream = aperiodic_prompt_of(40 * 48).into_iter();
    let prompts: Vec<Vec<usize>> = (0..40)
        .map(|_| stream.by_ref().take(48).collect())
        .collect();
    for (name, theirs) in LAYOUTS.iter().zip(WIDE_MEDIANS) {
        let engine = load(name);
        let mut each: Vec<f32> = prompts
            .iter()
            .map(|p| {
                let last = |batches: &[usize]| greedy(&engine, p, batches, 1);
                worst_rows(&last(&[48]), &last(&cut(p, 7)))
            })
            .collect();
        each.sort_by(f32::total_cmp);
        let (median, bound) = (each[20], 2.0 * theirs[0].max(theirs[1]));
        eprintln!("{name}: median {median:e}, worst {:e}", each[39]);
        assert!(median < bound, "{name}: {median:e} against {bound:e}");
        assert!(
            median > 1e-3,
            "{name}: {median:e} is no half-staged product"
        );
    }
}

/// Sequences share the engine and nothing else: two fed in turns, one of
/// them past its stores' first growth, answer as each does alone, and so
/// does one started after another was dropped half way.
#[test]
#[ignore = "needs Metal"]
fn sequences_do_not_meet() {
    let _alone = alone();
    let engine = load("deepseek4");
    let (short, long) = (
        read_golden("deepseek4"),
        read_golden("deepseek4_metal_long"),
    );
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
        assert!(worst < 3e-2, "{worst:e}");
    }
    let mut cancelled = engine.new_state();
    engine.prefill(&long.prompt[..100], 0, &mut cancelled);
    drop(cancelled);
    check(&engine, "deepseek4", &[6], 3e-2);
}

/// What a run is planned with is what the sequence's buffers come to once
/// it has had a full ubatch and grown, and never less before.
///
/// Sabotage: halve `window` in `history::compressed`.
#[test]
#[ignore = "needs Metal"]
fn a_sequence_holds_what_was_planned_for_it() {
    let _alone = alone();
    for name in LAYOUTS {
        let engine = load_with(name, None);
        let path = common::graph_fixture_path(name);
        let file = frink_gguf::ShardedGguf::open(path).unwrap();
        let planned = |n| frink_models::expert_fit::history_bytes(&file, n).unwrap() as usize;
        let mut state = engine.new_state();
        let mut held = 0;
        for n in [6, 512, 512, 40] {
            engine.prefill(&vec![1; n], held, &mut state);
            assert_eq!(engine.failure(&state).map(|e| e.to_string()), None);
            held += n;
            let bytes = state.device_bytes().unwrap();
            assert!(bytes <= planned(held), "{name}: {bytes} at {held}");
        }
        assert_eq!(state.device_bytes(), Some(planned(held)), "{name}");
    }
}

/// Across every growth of its stores, to the bit.
///
/// Two cuts of one prompt are not held to each other. Over 24 prompts of 600
/// tokens, overlapping windows of one stream, libllama's own Metal at the pin
/// moves a logit by up to 0.2 between batches of 8 and of 5, and Frink by up to
/// 1.3. Between 8 and 40 both move one by up to 3.3, as long as the two runs have
/// chosen the same tokens. The indexer's choice of blocks parts: where
/// Frink's 1.3 begins, libllama's two scores are 8.7e-5 apart. With every f32
/// element moved one last bit, that distance is from -7.3e-4 to 8.5e-4 over 64
/// copies, and libllama's logits move by up to 1.3.
///
/// Sabotage: keep a row less in `RowStore::reserve_from`.
#[test]
#[ignore = "needs Metal"]
fn a_growing_store_keeps_its_rows() {
    let _alone = alone();
    let engine = load("deepseek4");
    assert_growing_keeps_the_rows(&engine, |tokens| {
        let mut state = engine.new_state();
        state.reserve_on_device(tokens);
        state
    });
}

/// A batch the device did not finish ends its own sequence, by name, and
/// no other.
#[test]
#[ignore = "needs Metal"]
fn a_failed_batch_ends_its_own_sequence() {
    let _alone = alone();
    let engine = load("deepseek4");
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
    check(&engine, "deepseek4", &[6], 3e-2);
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
    let mut f32_cache = load_with("deepseek4", None);
    f32_cache.kv_dtype = KvDtype::F32;
    let no_slot = load_with("deepseek4_q8", Some(1024));
    for (engine, why) in [(&f32_cache, "not f16"), (&no_slot, "less than one")] {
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
