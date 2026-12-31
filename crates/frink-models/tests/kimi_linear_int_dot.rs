//! Kimi Linear with Q8_0 projections and experts, on the int-dot kernels
//! `frink` ships, against libllama's greedy decode.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).
//!
//! The prompt is chosen (ADR 0009, "One golden for every host"): of 600
//! tried, libllama's answer to this one does not move when the last bit of
//! every F32 weight does, over 24 seeds.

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
    let mut engine = common::mla_dsa::load("kimi_linear_q8").expect("loads");
    engine.kv_dtype = frink_core::kv_store::KvDtype::F32;
    engine.flash_attn = frink_core::attention::FlashAttn::Off;
    let prompt = [24, 26, 36, 45, 4, 9];
    assert_engine_matches_golden(&engine, "kimi_linear_q8", &prompt, &[6], 2e-4);
}
