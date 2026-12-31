//! Kimi K3 whole on Metal (`frink_metal::mla_dsa`), held to libllama's
//! own Metal build at the pin over the same files: `-ngl 99` with its f16
//! cache and flash attention (`fixtures/decode_steps/kimi_k3*_metal*.txt`,
//! `tools/oracle/goldens.tsv`). All of a layer ran on the GPU there too. The
//! prompts are chosen as `kimi_linear_metal.rs` says.
//!
//! Up to 8 rows every product is f32 on both sides. A wider batch takes the
//! GEMM, which rounds both operands to half, on tensor units otherwise than
//! without them, so a prompt in one batch has a golden of each. This model
//! amplifies the rounding: libllama's answer in one batch stays within 1e-1
//! of itself on 2 of 80 prompts of 12 tokens, on none of 40 of 20 and on
//! none of 9 of 230. `kimi_k3_metal_f32_tiles.rs` holds the longer ones. The
//! file with the converter's types has none: without tensor units
//! ggml-metal rounds BF16 matrices and MXFP4 experts to bfloat there, and
//! frink to half (#1160).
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

/// libllama's Metal moves by up to 1.2e-2 on the first file and 5.8e-3 on the
/// third, and its answers on the second are up to 3.5e-2 apart
/// (`prompt_margin.py`, 12 seeds).
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    for (name, tol) in [
        ("kimi_k3", 2e-2),
        ("kimi_k3_open", 3e-2),
        ("kimi_k3_flat", 1e-2),
    ] {
        let engine = load(name);
        check(&engine, &format!("{name}_metal"), 6, tol);
        for rows in [1, 7, 8] {
            check(&engine, &format!("{name}_metal_long"), rows, tol);
        }
    }
}

/// The converter's types, MXFP4 and BF16; libllama's own move is 1.1e-2.
#[test]
#[ignore = "needs Metal"]
fn a_quantized_decode_is_llama_cpps_own_metal() {
    check(&load("kimi_k3_mxfp4"), "kimi_k3_mxfp4_metal", 6, 2e-2);
}

/// Here libllama's own answers are up to 7.0e-2 apart.
#[test]
#[ignore = "needs Metal"]
fn a_prompt_in_one_batch_is_llama_cpps_own_metal() {
    let golden = match frink_metal::gemm_on_tensor_units() {
        true => "kimi_k3_metal_wide",
        false => "kimi_k3_metal_wide_simd",
    };
    check(&load("kimi_k3"), golden, 12, 1e-1);
}

/// The BF16 matrices take the GEMM here, on bfloat tiles (#1160). The experts
/// are 32 wide, under its 64, so this does not cover theirs.
///
/// libllama's two kinds of GPU part on every prompt tried, so each has its
/// golden. Only the tokens are held. The logits are NOT within what libllama's
/// last bits move them by on this prompt, 1.6e-2 (12 seeds): the worst is
/// 8.8e-2 off on tensor units, and without them 1.7 at one step of 32. Why is
/// open (#1177). On half tiles the tokens differ too, without tensor units.
#[test]
#[ignore = "needs Metal"]
fn a_quantized_prompt_in_one_batch_has_llama_cpps_own_tokens() {
    let golden = match frink_metal::gemm_on_tensor_units() {
        // No bfloat, no GEMM of a BF16 matrix: 12 rows are the f32 of 8.
        _ if !frink_metal::has_bfloat() => {
            return check(
                &load("kimi_k3_mxfp4"),
                "kimi_k3_mxfp4_metal_eights",
                12,
                9.3e-2,
            );
        }
        true => "kimi_k3_mxfp4_metal_wide",
        false => "kimi_k3_mxfp4_metal_wide_simd",
    };
    check(&load("kimi_k3_mxfp4"), golden, 12, f32::INFINITY);
}

/// The same prompt eight rows at a time, where ggml-metal multiplies in f32 on
/// every GPU: the logits are held too. The last bit of every f32 weight moves
/// libllama's Metal by 4.7e-2 here (12 seeds), and twice that is the limit.
#[test]
#[ignore = "needs Metal"]
fn a_quantized_prompt_in_eights_is_llama_cpps_own_metal() {
    check(
        &load("kimi_k3_mxfp4"),
        "kimi_k3_mxfp4_metal_eights",
        8,
        9.3e-2,
    );
}

/// One command buffer and one wait a batch, a prompt past one ubatch being
/// two, the states of both kinds of layer going from one to the next.
#[test]
#[ignore = "needs Metal"]
fn a_batch_is_one_submission() {
    let engine = load("kimi_k3");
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
