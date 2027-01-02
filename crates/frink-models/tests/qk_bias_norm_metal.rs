//! A model whose Q and K have a bias and a norm, as GLM-4.5's do, on Metal:
//! libllama's own tokens, and the same bits on every run. The norm ran beside
//! the bias add it reads, with no barrier between the two.
//!
//! Q8_0 files on the prefill stack and both fused decodes: `glm4moe` with a
//! dense layer and a routed one, `qwen3` with dense layers alone
//! (`scripts/make_qk_bias_norm_fixture.py`, which says how libllama alone chose
//! files and prompts). `-ngl 99` with its f16 cache and flash attention on auto
//! (`fixtures/decode_steps/*_qk_bias_q8_metal_*.txt`).
//!
//! The logits are not held here: a prompt's last ones are further from
//! libllama's than its own spread for another reason (#1260).
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;

use common::engine_golden::{greedy_of, read_golden, worst_rows, STEPS};
use common::{alone, argmax, load_graph_fixture, pin_backend, Backend};
use frink_core::kv_store::{KvDtype, KvTypes};
use frink_models::Decoder;

const FILES: [&str; 2] = ["glm4moe_qk_bias_q8", "qwen3_qk_bias_q8"];

/// The file with the cache libllama's answers were taken with.
fn load(name: &str) -> Decoder {
    pin_backend(Backend::Metal);
    let mut d = load_graph_fixture(name);
    d.config.kv_types = KvTypes::same(KvDtype::F16);
    d
}

/// A steady wrong order would pass the test below this one.
///
/// Sabotage: in `frink_metal`'s `encode_attn_extras_batch`, encode the norms
/// ahead of the biases; red on both files.
#[test]
#[ignore = "needs Metal"]
fn the_norm_of_the_biased_rows_gives_llama_cpps_tokens() {
    let _alone = alone();
    let simd = match frink_metal::gemm_on_tensor_units() {
        true => "",
        false => "_simd",
    };
    let mut wrong = Vec::new();
    for file in FILES {
        let d = load(file);
        for n in [12, 40] {
            let name = format!("{file}_metal_{n}{simd}");
            let g = read_golden(&name);
            let got = greedy_of(&name, &d, &g.prompt, &[n], STEPS);
            let tokens: Vec<usize> = got.iter().map(|r| argmax(r)).collect();
            let far = worst_rows(&got, &g.logits);
            eprintln!("{name}: {far:.1e} from libllama's");
            if tokens != g.tokens {
                wrong.push(name);
            }
        }
    }
    assert!(wrong.is_empty(), "other tokens: {wrong:#?}");
}

/// Sabotage: in `encode_attn_extras_batch`, leave out the barrier between the
/// biases and the norms. A race, but red in 20 runs of 20 on an M5, and so was
/// the test above; the `qwen3` file shows the decode's own.
#[test]
#[ignore = "needs Metal"]
fn a_repeated_prompt_and_its_steps_are_the_same_bits() {
    let _alone = alone();
    let mut wrong = Vec::new();
    for file in FILES {
        let d = load(file);
        for rows in [6usize, 40] {
            let prompt = &common::engine_golden::aperiodic_prompt_of(40)[..rows];
            let run = || {
                let mut kv = d.config.new_kv_caches();
                let prompt_row = d.forward_batch_last(prompt, 0, &mut kv);
                let steps = (0..8).map(|i| d.forward_token(5 + i, rows + i, &mut kv));
                (prompt_row, steps.flatten().collect::<Vec<f32>>())
            };
            let first = run();
            let runs: Vec<_> = (1..60).map(|_| run()).collect();
            let prompts = runs.iter().filter(|r| r.0 != first.0).count();
            // Steps after the prompt's own answer: a fault of the decode.
            let same = runs.iter().filter(|r| r.0 == first.0);
            let steps = same.filter(|r| r.1 != first.1).count();
            if prompts + steps > 0 {
                wrong.push(format!(
                    "{file}, {rows} tokens: {prompts} of 59 runs differ in the prompt, \
                     {steps} in the steps alone"
                ));
            }
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}
