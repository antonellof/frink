//! Gemma 4 on its own engine, held to libllama's 32-step greedy decode on
//! the three `scripts/make_gemma4_fixture.py` files that libllama loads:
//!
//! | fixture | what it adds |
//! |---|---|
//! | `gemma4` | the sliding window, shared KV layers, per-layer embeddings |
//! | `gemma4_kv_as_v` | a full layer with no `attn_v`: V is K's projection |
//! | `gemma4_partial_rope` | RoPE over the first 4 channels of a head |
//!
//! Both GELUs are ggml's f16 table (`frink_core::ggml_gelu`, #969): the
//! gated FFN's and the per-layer gate's. With the formula in the per-layer
//! gate alone every test here is red, which no other suite was.
//!
//! The weights are f32 and the goldens' configuration is the suite's, an
//! f32 cache with flash attention off (`tools/oracle/goldens.tsv`).

mod common;
use common::engine_golden::assert_engine_matches_golden;
use common::{graph_fixture_path, GRAPH_PROMPT};
use frink_core::kv_store::KvDtype;
use frink_gguf::GgufFile;
use frink_models::{gemma4_gguf_loader::load_gemma4_engine, Gemma4Engine};

/// Most tokens are within 1e-5 of libllama. A few stand alone at 1e-4 to
/// 7.4e-4 (arm64), with the next token back at 1e-6: the size of one step
/// of the f16 table, which an input's last bit can move
/// (`common::GELU_STEP_TOL`). The formula in the per-layer gate reads
/// 2.9e-3, 4.0e-3 and 9.8e-3 on the three files, which this line refuses.
/// What moves the last bit is open; #970 is one candidate.
const TOL: f32 = 2e-3;

fn load(name: &str) -> Gemma4Engine {
    common::backend();
    let file = GgufFile::open(graph_fixture_path(name)).expect("fixture opens");
    let mut engine = load_gemma4_engine(&file).expect("fixture loads");
    engine.kv_dtype = KvDtype::F32;
    engine.flash_attn = common::golden_flash_attn();
    engine
}

fn check(name: &str) {
    assert_engine_matches_golden(&load(name), name, &GRAPH_PROMPT, &[6], TOL);
}

#[test]
fn gemma4_matches_llama_cpp() {
    check("gemma4");
}

#[test]
fn a_full_layer_without_attn_v_matches_llama_cpp() {
    check("gemma4_kv_as_v");
}

#[test]
fn a_partial_rope_matches_llama_cpp() {
    check("gemma4_partial_rope");
}
