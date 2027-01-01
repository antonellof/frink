//! Gemma 3n on Gemma 4's engine, held to libllama's 32-step greedy decode of
//! `gemma3n_tiny.gguf` (`scripts/make_gemma3n_fixture.py`), for a prompt past
//! the sliding window and one many windows long, with the goldens' usual
//! cache and with the one `frink` runs by default.
//!
//! Its 22 layers hold what no key states: K and V of their own in the first
//! 20, a sliding and a full layer that read another's, and the sparse
//! feed-forward gate in the first 10. The parts Gemma 4 has not are held to
//! ggml's bits one by one in `frink_models::models::gemma3n`'s own tests.

mod common;
use common::engine_golden::{aperiodic_prompt, assert_engine_matches_golden};
use common::{graph_fixture_path, GRAPH_PROMPT};
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_gguf::GgufFile;
use frink_models::{gemma4_gguf_loader::load_gemma4_engine, Gemma4Engine};

/// `gemma4_graphs.rs`' reason: a last bit can move a GELU by one step of
/// ggml's f16 table.
const TOL: f32 = 5e-3;

fn load(kv: KvDtype) -> Gemma4Engine {
    common::backend();
    let file = GgufFile::open(graph_fixture_path("gemma3n")).expect("fixture opens");
    let mut engine = load_gemma4_engine(&file).expect("fixture loads");
    engine.kv_dtype = kv;
    engine.flash_attn = match kv {
        KvDtype::F32 => FlashAttn::Off,
        _ => FlashAttn::Auto,
    };
    engine
}

#[test]
fn gemma3n_matches_llama_cpp() {
    let engine = load(KvDtype::F32);
    let long = aperiodic_prompt();
    assert_engine_matches_golden(&engine, "gemma3n", &GRAPH_PROMPT, &[6], TOL);
    assert_engine_matches_golden(&engine, "gemma3n_long", &long, &[long.len()], TOL);
}

#[test]
fn gemma3n_matches_llama_cpp_over_an_f16_cache() {
    let engine = load(KvDtype::F16);
    let long = aperiodic_prompt();
    assert_engine_matches_golden(&engine, "gemma3n_f16", &GRAPH_PROMPT, &[6], TOL);
    assert_engine_matches_golden(&engine, "gemma3n_f16_long", &long, &[long.len()], TOL);
}
