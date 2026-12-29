//! `Q1_0`, `Q2_0` and `TQ2_0` models against llama.cpp: a llama whose
//! embedding, projections and output head are all in the kind
//! (`scripts/make_kquant_fixture.py`), libllama's greedy decode of 32
//! steps, on the int-dot kernels `frink` ships (#1093).
//!
//! The goldens are CI's, an AVX2 libllama's. ggml's NEON bodies add the
//! same integers in another f32 order, so an arm64 host is held to them
//! at [`TOL`]; `tools/oracle/parity.py` holds frink to each host's own.
//!
//! The int8 kernels are a process-wide switch read once, so this file
//! holds exactly ONE test.

mod common;
use common::engine_golden::assert_engine_matches_golden;
use common::{load_graph_fixture, GRAPH_PROMPT};

/// See the module doc.
const TOL: f32 = 2e-4;

#[test]
fn a_low_bit_model_decodes_as_llama_cpp_does() {
    frink_core::weight_matrix::default_cpu_int_dot_on();
    assert!(frink_core::weight_matrix::cpu_int_dot_enabled());
    for name in ["llama_q1_0", "llama_q2_0", "llama_tq2_0"] {
        let decoder = load_graph_fixture(name);
        assert_engine_matches_golden(&decoder, name, &GRAPH_PROMPT, &[GRAPH_PROMPT.len()], TOL);
    }
}
