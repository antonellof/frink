//! GLM-5.2, GLM-5.4, DeepSeek-V3.2, dots3-note and Mistral Large 4 whole on Metal
//! (`frink_metal::mla_dsa`), held to libllama's own Metal build at the pin over
//! the same files: `-ngl 99`, its f16 cache and flash attention on auto
//! (`fixtures/decode_steps/*_metal*.txt`, `tools/oracle/goldens.tsv`).
//! ggml-metal has no flash kernel for rows as narrow as these files', so there
//! libllama computes the attention on the GPU as plain products and a softmax,
//! and its indexer, which has no kernel for their keys, on the CPU. Frink runs
//! the flash form and the indexer on the GPU (`docs/plans/mla-dsa.md`, #1217).
//! In `mistral_large4_wide` and `glm_loop` libllama runs both there too.
//!
//! The long golden's prompt is cut in batches of 7. Up to 8 rows every
//! product is f32 on both sides; a wider batch takes ggml-metal's GEMM,
//! which rounds both operands to half, and with four positions kept of 230
//! the rounding alone then chooses others: libllama's Metal parts from its
//! own CPU by whole logits there.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;
use std::sync::atomic::Ordering::Relaxed;

use common::engine_golden::{cut, greedy, greedy_of, metal_limit, read_golden, worst_rows, STEPS};
use common::{argmax, pin_backend, worst_vs, Backend, GRAPH_PROMPT};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_metal::metal_waits_on_this_thread;
use frink_models::{Engine, MlaDsaEngine};

/// Held by every test: one counts the process's dispatches.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn alone() -> std::sync::MutexGuard<'static, ()> {
    ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner())
}

fn load(name: &str) -> MlaDsaEngine {
    pin_backend(Backend::Metal);
    common::mla_dsa::load(name).expect("loads")
}

/// llama.cpp's tokens and, within `tol`, its logits.
fn check(engine: &MlaDsaEngine, golden: &str, batches: &[usize], tol: f32) {
    let g = read_golden(golden);
    let rows = greedy_of(golden, engine, &g.prompt, batches, STEPS);
    let worst = worst_rows(&rows, &g.logits);
    let what = format!("{golden} in {} batches from {}", batches.len(), batches[0]);
    eprintln!("{what}: worst |delta logit| {worst:e}");
    let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
    assert_eq!(tokens, g.tokens, "{what}: worst {worst:e}");
    assert!(worst < tol, "{what}: {worst:e}");
}

/// Frink is within 3.1e-4 on an M5 Max. For `deepseek32_metal` and
/// `mistral_large4_metal_long` this is under twice libllama's own spread, 2.7e-3
/// and 4.6e-3: those, fixed before Frink was compared, are the limits if
/// another GPU needs more (`docs/plans/mla-dsa.md`, "Limits on auto").
const TOL: f32 = 1e-3;

/// [`TOL`], but no closer than twice what one last bit of the weights moves
/// libllama's own answer (`tools/oracle/prompt_margin.py`): 3.4e-3 on this
/// golden. Frink is 6.2e-4 from it on an M5 Max and 3.4e-3 on GitHub's
/// virtual M1.
fn tol_of(golden: &str) -> f32 {
    match golden {
        "glm_loop_metal_long" => 6.8e-3,
        _ => TOL,
    }
}

#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    let _alone = alone();
    for name in [
        "glm_dsa_topk",
        "deepseek32",
        "deepseek32_plain",
        "dots3note",
        "mistral_large4",
        "glm_loop",
    ] {
        let engine = load(name);
        assert_eq!(engine.device_refusal(), None);
        assert!(engine.new_state().on_device());
        check(&engine, &format!("{name}_metal"), &[6], TOL);
        let golden = format!("{name}_metal_long");
        let long = read_golden(&golden).prompt;
        for rows in [1, 7, 8] {
            check(&engine, &golden, &cut(&long, rows), tol_of(&golden));
        }
    }
}

/// `glm_dsa` keeps 64 positions, and three choices of this prompt fall among
/// keys that all score 0. ggml-metal keeps the lowest of them, as it does of
/// any more than 128 columns. libllama's CPU keeps others and ends elsewhere,
/// which is its C++ library's doing and no want of margin: its Metal in batches
/// of 1, 7 and 8 moves by 2.2e-4, and 64 copies with the last bit of every
/// F32 weight moved by 2.8e-4, the limit (`tools/oracle/prompt_margin.py`).
///
/// Sabotage: the last of equals in `block_top`; red.
#[test]
#[ignore = "needs Metal"]
fn equal_scores_at_the_cut_are_ggml_metals() {
    let _alone = alone();
    let engine = load("glm_dsa");
    assert_eq!(engine.device_refusal(), None);
    let golden = "glm_dsa_metal_long";
    let long = read_golden(golden).prompt;
    for rows in [1, 7, 8] {
        check(&engine, golden, &cut(&long, rows), metal_limit(2.8e-4));
    }
}

/// Attention and indexer on the GPU in both engines, at 20 index heads. The
/// prompt is one whose choices rounding does not turn; which kernel rotates
/// the queries is `frink_metal::index_rotation`'s own test (#1164).
#[test]
#[ignore = "needs Metal"]
fn wide_heads_are_ggml_metals() {
    // Measured at 2.4e-3 in sevens; a last bit of the weights moves
    // libllama's answer by 3.7e-3.
    const WIDE_TOL: f32 = 5e-3;
    let _alone = alone();
    let engine = load("mistral_large4_wide");
    assert_eq!(engine.device_refusal(), None);
    let golden = "mistral_large4_wide_metal_long";
    let long = read_golden(golden).prompt;
    for rows in [1, 7, 8] {
        check(&engine, golden, &cut(&long, rows), WIDE_TOL);
    }
}

/// One command buffer and one wait a batch, a prompt past one ubatch being
/// two, over the first growth of the stores.
#[test]
#[ignore = "needs Metal"]
fn a_batch_is_one_submission() {
    let _alone = alone();
    let engine = load("glm_dsa_topk");
    let mut state = engine.new_state();
    let prompt: Vec<usize> = (0..600).map(|i| 3 + (i * 7919 + 13) % 45).collect();
    let waits = |f: &mut (dyn FnMut() + Send)| {
        frink_core::par::decode_step(None, || {
            let before = metal_waits_on_this_thread();
            f();
            metal_waits_on_this_thread() - before
        })
    };
    let short = waits(&mut || drop(engine.prefill(&prompt[..40], 0, &mut state)));
    let token = waits(&mut || drop(engine.forward_token(3, 40, &mut state)));
    let past = waits(&mut || drop(engine.prefill(&prompt, 41, &mut state)));
    assert_eq!([short, token, past], [1, 1, 2]);
}

/// A sequence decodes across every growth of its stores: 600 tokens, whose
/// rows a narrower cut gives too.
#[test]
#[ignore = "needs Metal"]
fn a_growing_store_keeps_its_rows() {
    let _alone = alone();
    let engine = load("glm_dsa_topk");
    let prompt: Vec<usize> = common::engine_golden::aperiodic_prompt_of(600);
    let end = |rows: usize| greedy(&engine, &prompt, &cut(&prompt, rows), 4);
    let worst = worst_rows(&end(8), &end(5));
    eprintln!("600 tokens by 8 and by 5: {worst:e}");
    assert!(worst < TOL, "{worst:e}");
}

/// A batch the device did not finish ends its own sequence, by name, and
/// no other.
#[test]
#[ignore = "needs Metal"]
fn a_failed_batch_ends_its_own_sequence() {
    let _alone = alone();
    let engine = load("glm_dsa_topk");
    let (mut failed, mut other) = (engine.new_state(), engine.new_state());
    engine.prefill(&GRAPH_PROMPT, 0, &mut failed);
    engine.prefill(&GRAPH_PROMPT, 0, &mut other);
    engine.fail_batch.store(1, Relaxed);
    assert!(engine.forward_token(24, 6, &mut failed).is_empty());
    let why = engine.failure(&failed).expect("named").to_string();
    assert!(why.contains("a test said so"), "{why}");
    assert!(engine.failure(&other).is_none());
    assert_eq!(engine.forward_token(24, 6, &mut other).len(), 48);
}

/// What the device does not take whole is named, and runs as it did before
/// there was a whole run: on the host, its products of
/// quantized matrices on the device.
#[test]
#[ignore = "needs Metal"]
fn what_the_device_does_not_take_whole_runs_on_the_host_and_says_why() {
    let _alone = alone();
    let mut f32_cache = load("glm_dsa_topk");
    f32_cache.kv_dtype = KvDtype::F32;
    f32_cache.flash_attn = FlashAttn::Off;
    let why = "not f16";
    assert!(f32_cache.device_refusal().expect("refused").contains(why));
    let notes = f32_cache.notes();
    assert!(notes[0].contains(why), "{notes:?}");
    let on_device = "but the products of quantized matrices, which go to the device";
    assert!(notes[0].contains(on_device), "{notes:?}");
    assert!(!f32_cache.new_state().on_device());
    let golden = read_golden("glm_dsa_topk");
    let got = f32_cache.prefill(&GRAPH_PROMPT, 0, &mut f32_cache.new_state());
    let worst = worst_vs(&got, &golden.logits[0]);
    eprintln!("f32 rows on the host: {worst:e}");
    assert!(worst < TOL, "{worst:e}");
    for whole in ["glm_dsa_topk", "glm_dsa_softmax"] {
        assert!(load(whole).notes().is_empty(), "{whole}");
    }
}
