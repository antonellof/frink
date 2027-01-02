//! The same prompt is the same answer, bit for bit, on a model whose Q and K
//! have a bias and a norm, as GLM-4.5's do. On Metal the norm ran beside the
//! bias add it reads, with no barrier between the two.
//!
//! A binary of its own: a process computes on one backend.
#![cfg(feature = "metal")]

mod common;
#[path = "common/stored_q8_0.rs"]
mod stored_q8_0;

use common::{alone, load_graph_fixture, pin_backend, Backend};

/// Sabotage: in `frink_metal`'s `encode_attn_extras_batch`, leave out the
/// barrier between the biases and the norms; red.
#[test]
#[ignore = "needs Metal"]
fn a_repeated_prompt_is_the_same_answer() {
    let _alone = alone();
    pin_backend(Backend::Metal);
    let d = stored_q8_0::stored_as_q8_0(load_graph_fixture("glm4moe_mtp"));
    for rows in [2usize, 6, 40] {
        let prompt: Vec<usize> = (0..rows).map(|j| 1 + (7 + j * 11) % 40).collect();
        let run = || {
            let mut kv = d.config.new_kv_caches();
            let mut out = d.forward_batch_last(&prompt, 0, &mut kv);
            for step in 0..4 {
                out.extend(d.forward_token(5 + step, rows + step, &mut kv));
            }
            out
        };
        let first = run();
        for again in 1..60 {
            assert!(
                run() == first,
                "{rows} tokens: run {again} is another answer"
            );
        }
    }
}
