//! A Q8_0 Gemma 3n of 4 layers, on the int-dot kernels `frink` ships, against
//! libllama's greedy decode. It holds those kernels under the graph that
//! `gemma3n_graphs.rs` holds whole: K/V sharing and where the sparse gate ends
//! need the 22 layers of that file.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).
//!
//! The file and the prompt are chosen (ADR 0009, "One golden for every host"),
//! by libllama alone (`scripts/make_gemma3n_fixture.py`): no logit moves when
//! every F32 weight does, by up to two last bits, over 64 copies.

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
    let path = common::graph_fixture_path("gemma3n_q8");
    let file = frink_gguf::GgufFile::open(path).expect("fixture opens");
    let mut engine =
        frink_models::gemma4_gguf_loader::load_gemma4_engine(&file).expect("fixture loads");
    engine.kv_dtype = frink_core::kv_store::KvDtype::F32;
    engine.flash_attn = common::golden_flash_attn();
    let prompt = [23, 28, 44, 47, 44, 11];
    // libllama's own move is 0, so the limit is that of the other Q8_0 files
    // whose answer does not move (`hy_v4_flash_engram_int_dot.rs`).
    assert_engine_matches_golden(&engine, "gemma3n_q8", &prompt, &[6], 2e-4);
}
