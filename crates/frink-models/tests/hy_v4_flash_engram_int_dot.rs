//! Hy4 Flash with Engram, its projection in Q8_0 and its table in BF16, on the int-dot kernels
//! `frink` ships, against libllama's greedy decode.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).
//!
//! The file and the prompt are chosen (ADR 0009, "One golden for every host"),
//! by libllama alone: its answer does not move when every F32 weight does, by
//! up to two last bits, over 64 copies, nor with ggml's generic kernels. An
//! earlier prompt passed with one last bit and gave another answer on x86
//! (`scripts/make_hy_v4_flash_fixture.py`).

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
    let mut engine = common::mla_dsa::load("hy_v4_flash_engram_q8").expect("loads");
    engine.kv_dtype = frink_core::kv_store::KvDtype::F32;
    engine.flash_attn = frink_core::attention::FlashAttn::Off;
    let prompt = [5, 5, 11, 28, 25, 40];
    assert_engine_matches_golden(&engine, "hy_v4_flash_engram_q8", &prompt, &[6], 2e-4);
}
