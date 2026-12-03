//! Inkling 2 BIT FOR BIT against libllama with llama.cpp's default
//! cache: f16 K/V, flash attention AUTO, a sliding window that binds.
//!
//! Each golden under `fixtures/apple_silicon/` is libllama `ee467158`
//! (the oracle's portable build, `tools/oracle/llama_build.sh`) decoding
//! a fixture greedily for 32 steps through `tools/llama_logits.c` with
//! `llama_context_default_params`: a window of 3 on the sliding layers
//! and a relative extent of 4 on the full ones, crossed ten times over.
//! Every logit of every step must be the same bits here.
//!
//! - `inkling2_q8_f16.txt`: `inkling2_q8_tiny`, its projections Q8_0.
//! - `inkling2_bf16_f16.txt`: `inkling2_bf16_tiny`, the same tensors
//!   BF16, whose matmuls round the activations to bf16 and dot them as
//!   `ggml_vec_dot_bf16` (`frink_core::ggml_bf16`, #726).
//!
//! What they hold, each found as a one-ulp difference by dumping
//! libllama's own tensors at a decode step (`frink_core::ggml_f32`):
//! ggml's flash attention rounding (#722), the short convolution's
//! window dot, which kernel each small F32 `ggml_mul_mat` takes and how
//! it reduces (the router's kernel changes between a prompt ubatch and a
//! decode token), the depth mix's softmax, and the MoE weight sum.
//!
//! The arithmetic of those reductions is the host's ggml's, so the
//! goldens are Apple silicon's: the tests run there only, and the
//! goldens sit outside `decode_steps/`, which `tools/oracle/goldens.tsv`
//! regenerates on CI's x86 runner with an f32 cache and flash attention
//! off, the other configuration. Regenerate one on an Apple silicon Mac
//! with the command below (the logits rows of `out.bin`, the argmax of
//! each as `tokens`). Their own binary, because it turns on
//! `FRINK_CPU_INT_DOT` (Q8_0 rows against Q8_0 activations, as `frink`
//! and `frink-server` run), which is read once per process.
//!
//! ```text
//! LLAMA_LOGITS_DECODE_STEPS=32 target/oracle/<pin>/llama_logits \
//!     crates/frink-models/tests/fixtures/<fixture>.gguf out.bin 3 7 11 19 23 5
//! ```
//!
//! The goldens are the HOST's arithmetic, so the process is pinned to
//! the CPU before anything loads (`common::pin_backend`). On a
//! `--features metal` build an unpinned process probed the GPU: the
//! device run refuses these fixtures, but the host body's Q8_0
//! projections still took Metal's matvec, which reduces in its own
//! order, and the first logit was off by 0.24 (#762). The pin also
//! fails the test if any Metal work is encoded after it.

mod common;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn inkling2_q8_matches_libllama_bit_for_bit_with_an_f16_cache() {
    assert_bit_for_bit("inkling2_q8_tiny", "inkling2_q8_f16.txt");
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn inkling2_bf16_matches_libllama_bit_for_bit_with_an_f16_cache() {
    assert_bit_for_bit("inkling2_bf16_tiny", "inkling2_bf16_f16.txt");
}

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn assert_bit_for_bit(fixture: &str, golden: &str) {
    use frink_core::kv_store::KvDtype;
    use frink_models::{load_inkling2_engine_from_path, Engine, ServedEngine};

    // Edition 2021: safe. Nothing in this process has read the switch:
    // every test here sets it before it loads anything.
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    common::pin_backend(common::Backend::Cpu);
    let dir = env!("CARGO_MANIFEST_DIR");
    let text = std::fs::read_to_string(format!("{dir}/tests/fixtures/apple_silicon/{golden}"))
        .expect("golden");
    let (mut prompt, mut tokens, mut rows): (Vec<usize>, Vec<usize>, Vec<Vec<f32>>) =
        (Vec::new(), Vec::new(), Vec::new());
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let mut w = line.split_whitespace();
        match w.next().unwrap_or_default() {
            "prompt" => prompt = w.map(|v| v.parse().unwrap()).collect(),
            "tokens" => tokens = w.map(|v| v.parse().unwrap()).collect(),
            "logits" => rows.push(w.map(|v| v.parse().unwrap()).collect()),
            other => panic!("unknown tag {other}"),
        }
    }
    assert_eq!(rows.len(), 32);
    let ServedEngine::Inkling2(engine) = load_inkling2_engine_from_path(std::path::Path::new(
        &format!("{dir}/tests/fixtures/{fixture}.gguf"),
    ))
    .expect("fixture loads") else {
        panic!("not the Inkling 2 engine");
    };
    let mut engine = *engine;
    engine.kv_dtype = KvDtype::F16;
    let mut state = engine.new_state();
    let mut got = engine.prefill(&prompt, 0, &mut state);
    for (step, want) in rows.iter().enumerate() {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "{fixture} step {step}, logit {i}: frink {g} vs libllama {w}"
            );
        }
        if step + 1 < rows.len() {
            got = engine.forward_token(tokens[step], prompt.len() + step, &mut state);
        }
    }
}
