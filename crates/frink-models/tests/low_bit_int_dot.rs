//! `Q1_0`, `Q2_0` and `TQ2_0` models against llama.cpp: a llama whose
//! embedding, projections and output head are all in the kind
//! (`scripts/make_kquant_fixture.py`), libllama's greedy decode of 32
//! steps, on the int-dot kernels `frink` ships (#1093).
//!
//! ggml's ARM and x86 bodies add the same integers in another f32 order;
//! over these 32 steps the two libllamas are within 1.7e-6 of each other,
//! so every host is held to one golden.
//!
//! The int8 kernels are a process-wide switch read once, so this file
//! holds exactly ONE test.

mod common;
use common::engine_golden::assert_engine_matches_golden;
use common::{load_graph_fixture, GRAPH_PROMPT, GRAPH_TOL};

#[test]
fn a_low_bit_model_decodes_as_llama_cpp_does() {
    frink_core::weight_matrix::default_cpu_int_dot_on();
    assert!(frink_core::weight_matrix::cpu_int_dot_enabled());
    for name in ["llama_q1_0", "llama_q2_0", "llama_tq2_0"] {
        let decoder = load_graph_fixture(name);
        assert_engine_matches_golden(
            &decoder,
            name,
            &GRAPH_PROMPT,
            &[GRAPH_PROMPT.len()],
            GRAPH_TOL,
        );
    }
}
