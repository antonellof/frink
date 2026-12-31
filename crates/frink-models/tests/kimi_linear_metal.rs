//! Kimi Linear whole on Metal (`frink_metal::mla_dsa`), held to libllama's
//! own Metal build at the pin over the same files: `-ngl 99` with its f16
//! cache and flash attention (`fixtures/decode_steps/kimi_linear*_metal*.txt`,
//! `tools/oracle/goldens.tsv`). All of a layer ran on the GPU there too.
//!
//! The prompts are chosen by libllama's agreement with itself
//! (`tools/oracle/prompt_margin.py`): batches of 1 to 8, tensor units on and
//! off, the last bit of every weight, its CPU.
//!
//! Up to 8 rows every product is f32 on both sides. A wider batch takes the
//! GEMM, which rounds both operands to half, on tensor units otherwise than
//! without them, so a prompt in one batch has a golden of each. Of 40
//! tried, 25 pass the same checks there.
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

/// Whether the tokens are llama.cpp's, and the worst distance of a logit.
fn measure(engine: &MlaDsaEngine, golden: &str, rows: usize) -> (bool, f32) {
    let g = read_golden(golden);
    let got = greedy_of(golden, engine, &g.prompt, &cut(&g.prompt, rows), STEPS);
    let worst = worst_rows(&got, &g.logits);
    let tokens: Vec<usize> = got.iter().map(|r| argmax(r)).collect();
    let same = tokens == g.tokens;
    eprintln!("{golden} by {rows}: worst |delta logit| {worst:e}, same tokens: {same}");
    (same, worst)
}

/// llama.cpp's tokens and, within `tol`, its logits.
fn check(engine: &MlaDsaEngine, golden: &str, rows: usize, tol: f32) {
    let (same, worst) = measure(engine, golden, rows);
    assert!(same && worst < tol, "{golden} by {rows}: {same} {worst:e}");
}

/// libllama's Metal moves by up to 1.7e-3 on the first file and 1.6e-2 on
/// the second when the last bit of every weight does (12 seeds).
#[test]
#[ignore = "needs Metal"]
fn a_greedy_decode_is_llama_cpps_own_metal() {
    for (name, tol) in [("kimi_linear", 4e-3), ("kimi_linear_open", 2e-2)] {
        let engine = load(name);
        check(&engine, &format!("{name}_metal"), 6, tol);
        for rows in [1, 7, 8] {
            check(&engine, &format!("{name}_metal_long"), rows, tol);
        }
    }
}

/// libllama's own move is 2.1e-3 (12 seeds).
#[test]
#[ignore = "needs Metal"]
fn a_quantized_decode_is_llama_cpps_own_metal() {
    check(&load("kimi_linear_q8"), "kimi_linear_q8_metal", 6, 4e-3);
}

/// Here libllama's answers on the two kinds of GPU, on its CPU and with
/// other last bits are up to 2.7e-2 apart.
#[test]
#[ignore = "needs Metal"]
fn a_prompt_in_one_batch_is_llama_cpps_own_metal() {
    let golden = match frink_metal::gemm_on_tensor_units() {
        true => "kimi_linear_metal_wide",
        false => "kimi_linear_metal_wide_simd",
    };
    check(&load("kimi_linear"), golden, 20, 5e-2);
}

/// Every matrix BF16, and the experts MXFP4 beside BF16: ggml-metal's tiles
/// are bfloat for a BF16 matrix and for experts of both types (#1160). At 33
/// tokens over 64 columns the experts take the GEMM too.
///
/// bf16 keeps eight bits of an activation and tensor units read eleven, so
/// libllama's two answers part, by 0.31 and 0.20, with no choice in any layer:
/// a token takes every expert. Each has its golden. The last bit of every f32
/// weight moves either by up to 3.6e-2 (12 seeds), and twice that is the limit.
///
/// A GPU without bfloat multiplies BF16 matrices in f32 here, at 33 rows as at
/// 8 ([`bf16_matrices_in_f32_are_llama_cpps_own_metal`]), so it has that
/// golden, taken in eights. The router in it is therefore the f32 product, and
/// at 33 rows it is on half tiles (#1177). With BF16 experts the limit is the
/// sum of two parts: 4.8e-3, which that router moves ggml's own arithmetic by,
/// and the 4.6e-3 of the eights. The first is from a libllama patched to send
/// BF16 through the f32 matvec (`tools/oracle/bf16_by_row.patch`), 33 rows in
/// one batch beside this golden. MXFP4 experts are on half tiles.
/// libllama computes BF16 matrices on its CPU there, over activations rounded
/// to bf16 (ADR 0009).
#[test]
#[ignore = "needs Metal"]
fn bfloat_tiles_are_llama_cpps_own_metal() {
    let batch = match (
        frink_metal::has_bfloat(),
        frink_metal::gemm_on_tensor_units(),
    ) {
        (false, _) => "eights",
        (true, true) => "wide",
        (true, false) => "wide_simd",
    };
    // Both are measured before either is judged.
    let far = [("bf16", 4.8e-3 + 4.6e-3), ("mxfp4", 7.2e-2)].map(|(kind, in_f32)| {
        let name = format!("kimi_linear_{kind}");
        let (same, worst) = measure(&load(&name), &format!("{name}_metal_{batch}"), 33);
        let tol = match batch {
            "eights" => in_f32,
            _ => 7.2e-2,
        };
        (same, worst, tol)
    });
    assert!(far.iter().all(|(same, d, tol)| *same && d < tol), "{far:?}");
}

/// The same files eight rows at a time, where ggml-metal multiplies in f32 on
/// every GPU. The limits are twice what the last bit of every f32 weight moves
/// libllama's Metal by (12 seeds).
#[test]
#[ignore = "needs Metal"]
fn bf16_matrices_in_f32_are_llama_cpps_own_metal() {
    for (kind, tol) in [("bf16", 4.6e-3), ("mxfp4", 6.0e-3)] {
        let name = format!("kimi_linear_{kind}");
        check(&load(&name), &format!("{name}_metal_eights"), 8, tol);
    }
}

/// One command buffer and one wait a batch, a prompt past one ubatch being
/// two, the states of both kinds of layer going from one to the next.
#[test]
#[ignore = "needs Metal"]
fn a_batch_is_one_submission() {
    let engine = load("kimi_linear");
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
