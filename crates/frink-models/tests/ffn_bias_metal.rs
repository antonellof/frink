//! A gated FFN with biases on Metal, held to libllama's own Metal build at the
//! pin: `-ngl 99` with its f16 cache and flash attention on auto
//! (`fixtures/decode_steps/llama_gpu_q8_bias_metal_*.txt`,
//! `tools/oracle/goldens.tsv`), with tensor units and without.
//!
//! No stack has a site for these biases (`Decoder::ffn_needs_host`), and the
//! prefill stack ran a quantized layer without them: other tokens, and logits up to
//! 36 away. The one older file with them, `llama_biases`, is in F32, which
//! that stack did not take.
//!
//! The tokens are what is held. The prompt's last logits are up to 1.4e-2 from
//! libllama's, further than its own spread on this file, because the last
//! layer's FFN runs on the whole prompt here and on its last row there. That
//! is so without biases too, and is not this test's subject.
//!
//! The prompts of 12 and 40 tokens were changed once, after GitHub's virtual GPU
//! gave another token on the first 40: libllama's own two best logits come
//! within 3.7e-4 there, and that GPU was up to 2.8e-2 from its answers. The
//! new ones keep them 2.1e-1 apart or more on all prompts but the 20 tokens',
//! which has 1.6e-1 (`tools/oracle/first_prompt.py`).
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::{cut, greedy_of, read_golden, worst_rows, STEPS};
use common::{alone, argmax, load_graph_fixture, pin_backend, Backend};
use frink_core::kv_store::{KvDtype, KvTypes};

const FILE: &str = "llama_gpu_q8_bias";

/// Sabotage: take `dense_bias` out of `Decoder::ffn_needs_host`; red on every
/// prompt.
#[test]
#[ignore = "needs Metal"]
fn the_biases_of_a_quantized_ffn_are_in_the_prompt() {
    let _alone = alone();
    pin_backend(Backend::Metal);
    let mut d = load_graph_fixture(FILE);
    // The cache libllama's answers were taken with.
    d.config.kv_types = KvTypes::same(KvDtype::F16);
    let simd = match frink_metal::gemm_on_tensor_units() {
        true => "",
        false => "_simd",
    };
    let mut wrong = Vec::new();
    for (case, batch) in [
        ("12", 12),
        ("12_by_5", 5),
        ("20", 20),
        ("40", 40),
        ("600", 512),
    ] {
        let name = format!("{FILE}_metal_{case}{simd}");
        let g = read_golden(&name);
        let got = greedy_of(&name, &d, &g.prompt, &cut(&g.prompt, batch), STEPS);
        let tokens: Vec<usize> = got.iter().map(|r| argmax(r)).collect();
        eprintln!(
            "{name}: {:.1e} from libllama's",
            worst_rows(&got, &g.logits)
        );
        if tokens != g.tokens {
            wrong.push(name);
        }
    }
    assert!(wrong.is_empty(), "other tokens: {wrong:#?}");
}
