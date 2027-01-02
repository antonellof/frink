//! Masked-diffusion models in a process that computes on Metal. They have no
//! Metal path, so every pass stays on the CPU: not in the Metal prefill
//! stack, whose mask is causal, nor in any other kernel.
//!
//! A binary of its own: it takes the device away at its end.
#![cfg(feature = "metal")]

mod common;
use common::{graph_fixture_path, pin_backend, Backend};
use frink_core::weight_matrix::{metal_dense_enabled, pin_host_backend};
use frink_models::diffusion::DiffusionModel;

#[test]
#[ignore = "needs Metal"]
fn a_pass_is_the_cpu_s_to_the_bit_while_metal_is_on() {
    pin_backend(Backend::Metal);
    let text = |n: usize| -> Vec<usize> { (0..n).map(|i| 3 + i * i % 41).collect() };
    let passes = || -> Vec<Vec<u32>> {
        let mut out = Vec::new();
        for name in ["dream", "dream_tied", "llada", "llada_moe", "rnd1"] {
            let path = graph_fixture_path(name);
            let model = DiffusionModel::from_path(path).expect(name);
            // Under and over the rows from which a batch takes ggml's
            // matrix kernels, and over one head part.
            for n in [2, 24, 300] {
                let mut rows = Vec::new();
                model.logits(&text(n), &mut rows).expect("a pass");
                out.push(rows.iter().map(|v| v.to_bits()).collect());
            }
        }
        out
    };
    assert!(metal_dense_enabled(), "this test needs Metal");
    let on = passes();
    pin_host_backend();
    assert!(!metal_dense_enabled());
    for (i, (on, host)) in on.iter().zip(&passes()).enumerate() {
        let moved = on.iter().zip(host).filter(|(a, b)| a != b).count();
        assert_eq!(moved, 0, "pass {i}: {moved} of {} logits", host.len());
    }
}
