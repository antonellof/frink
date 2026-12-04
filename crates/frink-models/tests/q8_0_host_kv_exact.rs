//! `qwen3_kv_q8_tiny` BIT FOR BIT against libllama with a q8_0 K/V cache
//! (`--ctk q8_0` on the CPU, #535; `tests/q8_0_host_kv.rs` has the rest).
//!
//! `qwen3_kv_q8_q8_0.txt` (under `fixtures/apple_silicon/`) is libllama
//! `ee467158` (the oracle's portable build, `tools/oracle/llama_build.sh`)
//! decoding the fixture greedily for 32 steps with
//! `type_k = type_v = GGML_TYPE_Q8_0` through `tools/llama_logits.c`:
//! flash attention on (a quantized V requires it) and the attention
//! rotation on (`n_rot_k` 128, `n_rot_v` 64). Every logit of every step
//! must be the same bits here: the store's quantizer, its rotation, the
//! q8_0 K·Q dot, the dequantized V accumulation and the output's rotation
//! back are each ggml's.
//!
//! The arithmetic is the host's ggml's (the `q8_0` quantizer and dot per
//! ISA), so the golden is Apple silicon's and the test runs there only,
//! as the Inkling 2 goldens do; it sits outside `decode_steps/`, which
//! the oracle regenerates on CI's x86 runner with an f32 cache. Its own
//! binary, because it turns on `FRINK_CPU_INT_DOT` (Q8_0 rows against
//! Q8_0 activations, as `frink run` sets it), read once per process.
//! Regenerate the golden on an Apple silicon Mac with
//!
//! ```text
//! FRINK_CTK=q8_0 LLAMA_LOGITS_DECODE_STEPS=32 target/oracle/<pin>/llama_logits \
//!     crates/frink-models/tests/fixtures/qwen3_kv_q8_tiny.gguf out.bin 3 7 11 19 23 5
//! ```
//!
//! (the logits rows of `out.bin`, the argmax of each as `tokens`).

mod common;

#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
#[test]
fn qwen3_kv_q8_matches_libllama_bit_for_bit_with_a_q8_0_cache() {
    use common::{graph_caches, graph_fixture_path};
    use frink_core::kv_store::KvDtype;
    use frink_models::config::ModelConfig;

    // Edition 2021: safe. This binary's one test sets it before it loads
    // anything.
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    common::pin_backend(common::Backend::Cpu);
    let dir = env!("CARGO_MANIFEST_DIR");
    let text = std::fs::read_to_string(format!(
        "{dir}/tests/fixtures/apple_silicon/qwen3_kv_q8_q8_0.txt"
    ))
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
    let path = graph_fixture_path("qwen3_kv_q8");
    let file = frink_gguf::GgufFile::open(&path).expect("fixture");
    let mut config = ModelConfig::from_gguf(&file).expect("config");
    config.kv_dtype = KvDtype::Q8_0;
    let d = common::load_decoder(&path, config);
    let mut kv = graph_caches(&d);
    let mut got = d.forward_batch_last(&prompt, 0, &mut kv);
    for (step, want) in rows.iter().enumerate() {
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert_eq!(
                g.to_bits(),
                w.to_bits(),
                "step {step}, logit {i}: frink {g} vs libllama {w}"
            );
        }
        if step + 1 < rows.len() {
            got = d.forward_token(tokens[step], prompt.len() + step, &mut kv);
        }
    }
}
