//! Hy4 Flash whole on Metal (`frink_metal::mla_dsa`), held to libllama's
//! own Metal build at the pin over the same files: `-ngl 99` with its f16
//! cache and flash attention (`fixtures/decode_steps/hy_v4_flash*_metal*.txt`,
//! `tools/oracle/goldens.tsv`). The prompts are chosen as
//! `kimi_linear_metal.rs` says.
//!
//! Every layer ran on the GPU there too, the indexer included.
//!
//! Up to 8 rows every product is f32 on both sides. A wider batch takes the
//! GEMM, which rounds both operands to half, on tensor units otherwise than
//! without them, so a prompt in one batch has a golden of each.
//! `hy_v4_flash_metal_f32_tiles.rs` holds the wide batch to the narrow ones'
//! bound.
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

/// The limits are at most twice what the last bit of every F32 weight moves
/// libllama's Metal by on the long prompt, over 64 copies: 8.9e-3 on the
/// first file, 1.2e-2 on the second and 7.9e-3 on the third, with Engram.
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    for (name, tol) in [
        ("hy_v4_flash", 1.7e-2),
        ("hy_v4_flash_plain", 2.4e-2),
        ("hy_v4_flash_engram", 1.5e-2),
    ] {
        let engine = load(name);
        check(&engine, &format!("{name}_metal"), 6, tol);
        for rows in [1, 7, 8] {
            check(&engine, &format!("{name}_metal_long"), rows, tol);
        }
    }
}

/// Q8_0 projections and experts, without and with Engram. libllama's own
/// move is 5.3e-3 and 9.9e-3 (64 copies), and at most twice that the limit.
#[test]
#[ignore = "needs Metal"]
fn a_quantized_decode_is_llama_cpps_own_metal() {
    for (name, tol) in [("hy_v4_flash_q8", 1e-2), ("hy_v4_flash_engram_q8", 1.9e-2)] {
        check(&load(name), &format!("{name}_metal"), 6, tol);
    }
}

/// Here the same change moves libllama by 3.2e-2 with tensor units and
/// 1.4e-2 without on the first file, by 1.6e-2 and 1.9e-2 on the second, and
/// by 3.8e-2 and 3.5e-2 on the third, where the median copy is at 2.5e-2 and
/// 2.0e-2. The limits are twice the lesser of each.
#[test]
#[ignore = "needs Metal"]
fn a_prompt_in_one_batch_is_llama_cpps_own_metal() {
    let kind = match frink_metal::gemm_on_tensor_units() {
        true => "metal_wide",
        false => "metal_wide_simd",
    };
    for (name, tol) in [
        ("hy_v4_flash", 2.8e-2),
        ("hy_v4_flash_plain", 3.2e-2),
        ("hy_v4_flash_engram", 7.0e-2),
    ] {
        check(&load(name), &format!("{name}_{kind}"), 20, tol);
    }
}

/// One command buffer and one wait a batch, a prompt past one ubatch being
/// two. With Engram: `hy_v4_flash_engram_metal.rs`.
#[test]
#[ignore = "needs Metal"]
fn a_batch_is_one_submission() {
    let engine = load("hy_v4_flash");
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
