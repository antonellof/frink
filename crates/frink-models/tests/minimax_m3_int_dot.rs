//! MiniMax-M3 with Q8_0 projections and experts, on the int-dot kernels
//! `frink` ships, against libllama's greedy decode over a run's default cache.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).
//!
//! The file and the prompt are chosen by libllama alone
//! (`scripts/make_minimax_m3_fixture.py`), which gives the same answer on x86
//! and arm64. It does not move when the F32 weights do by up to two last
//! bits, over 64 copies.

mod common;
use common::engine_golden::{assert_engine_matches_golden, read_golden};

#[test]
fn a_quantized_decode_is_llama_cpps() {
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    common::backend();
    assert!(
        frink_core::weight_matrix::cpu_int_dot_enabled(),
        "the switch was read before this test set it"
    );
    let engine = common::mla_dsa::load("minimax_m3_q8").expect("loads");
    let prompt = read_golden("minimax_m3_q8").prompt;
    let batches = [prompt.len()];
    assert_engine_matches_golden(&engine, "minimax_m3_q8", &prompt, &batches, 2e-4);
}
