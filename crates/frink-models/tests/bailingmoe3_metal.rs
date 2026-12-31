//! Ling 3.0 whole on Metal (`frink_metal::mla_dsa`), held to libllama's own
//! Metal build at the pin over the same files: `-ngl 99` with its f16 cache
//! (`fixtures/decode_steps/bailingmoe3*_metal*.txt`,
//! `tools/oracle/goldens.tsv`). Every layer ran on the GPU there too.
//!
//! Those runs are without flash attention, whose kernels round the queries
//! to half in ggml-metal and not here (#1157), as `kimi_linear_metal.rs`
//! says.
//!
//! Up to 8 rows every product is f32 on both sides. A wider batch takes the
//! GEMM, which rounds both operands to half, on tensor units otherwise than
//! without them, so a prompt in one batch has a golden of each. The first
//! file's is chosen (ADR 0009): of 200 tried, libllama answers 127 alike on
//! both kinds of GPU and row by row. `bailingmoe3_metal_f32_tiles.rs` holds
//! the wide batch to the narrow ones' bound.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::{cut, greedy_of, read_golden, worst_rows, STEPS};
use common::{argmax, pin_backend, Backend};
use frink_metal::metal_waits_on_this_thread;
use frink_models::{Engine, MlaDsaEngine};

fn load(name: &str) -> MlaDsaEngine {
    pin_backend(Backend::Metal);
    let engine = common::mla_dsa::load(name).expect("loads");
    assert_eq!(engine.device_refusal(), None, "{name}");
    assert!(engine.new_state().on_device(), "{name}");
    engine
}

/// llama.cpp's tokens and, within `tol`, its logits.
fn check(engine: &MlaDsaEngine, golden: &str, rows: usize, tol: f32) {
    let g = read_golden(golden);
    let got = greedy_of(golden, engine, &g.prompt, &cut(&g.prompt, rows), STEPS);
    let worst = worst_rows(&got, &g.logits);
    let what = format!("{golden} by {rows}");
    eprintln!("{what}: worst |delta logit| {worst:e}");
    let tokens: Vec<usize> = got.iter().map(|r| argmax(r)).collect();
    assert_eq!(tokens, g.tokens, "{what}: worst {worst:e}");
    assert!(worst < tol, "{what}: {worst:e}");
}

/// libllama's Metal moves by up to 5.4e-3 on the first file and 3.7e-3 on
/// the second when the last bit of every weight does (16 seeds).
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    for name in ["bailingmoe3", "bailingmoe3_open"] {
        let engine = load(name);
        check(&engine, &format!("{name}_metal"), 6, 1e-2);
        for rows in [1, 7, 8] {
            check(&engine, &format!("{name}_metal_long"), rows, 1e-2);
        }
    }
}

/// Q8_0 projections and experts; libllama's own move is 6.1e-3 (16 seeds).
#[test]
#[ignore = "needs Metal"]
fn a_quantized_decode_is_llama_cpps_own_metal() {
    check(&load("bailingmoe3_q8"), "bailingmoe3_q8_metal", 6, 1e-2);
}

/// Here libllama's answers on the two kinds of GPU are up to 6.2e-2 apart
/// on the first file and 1.5e-1 on the second.
#[test]
#[ignore = "needs Metal"]
fn a_prompt_in_one_batch_is_llama_cpps_own_metal() {
    let kind = match frink_metal::gemm_on_tensor_units() {
        true => "metal_wide",
        false => "metal_wide_simd",
    };
    for (name, rows) in [("bailingmoe3", 20), ("bailingmoe3_open", 230)] {
        check(&load(name), &format!("{name}_{kind}"), rows, 1e-1);
    }
}

/// One command buffer and one wait a batch, a prompt past one ubatch being
/// two.
#[test]
#[ignore = "needs Metal"]
fn a_batch_is_one_submission() {
    let engine = load("bailingmoe3");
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
