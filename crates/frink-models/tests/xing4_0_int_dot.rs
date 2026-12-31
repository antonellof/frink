//! Xing 4.0 with Q8_0 projections, experts and stream matrices, on the int-dot kernels
//! `frink` ships, against libllama's greedy decode.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).
//!
//! The file and the prompt are chosen (ADR 0009, "One golden for every host"),
//! by libllama alone: its answer does not move when the last bit of every F32
//! weight does, over 64 copies, here and on the prompt of `frink parity`.

mod common;
use common::engine_golden::assert_engine_matches_golden;

#[test]
fn a_quantized_decode_is_llama_cpps() {
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    common::backend();
    assert!(
        frink_core::weight_matrix::cpu_int_dot_enabled(),
        "the switch was read before this test set it"
    );
    let mut engine = common::mla_dsa::load("xing4_0_q8").expect("loads");
    engine.kv_dtype = frink_core::kv_store::KvDtype::F32;
    engine.flash_attn = frink_core::attention::FlashAttn::Off;
    let prompt = [16, 13, 16, 26, 25, 6];
    assert_engine_matches_golden(&engine, "xing4_0_q8", &prompt, &[6], 2e-4);
}
