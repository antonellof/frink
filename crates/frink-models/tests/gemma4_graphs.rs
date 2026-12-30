//! Gemma 4 on its own engine, held to libllama's 32-step greedy decode on
//! the four `scripts/make_gemma4_fixture.py` files that libllama loads:
//!
//! | fixture | what it adds |
//! |---|---|
//! | `gemma4` | the sliding window, shared KV layers, per-layer embeddings |
//! | `gemma4_kv_as_v` | a full layer with no `attn_v`: V is K's projection |
//! | `gemma4_partial_rope` | RoPE over the first 4 channels of a head |
//! | `gemma4_kv_heads` | 2 K/V heads on the full layers and 1 on the others |
//!
//! The weights are f32 and the goldens' configuration is the suite's, an
//! f32 cache with flash attention off (`tools/oracle/goldens.tsv`).

mod common;
use common::engine_golden::assert_engine_matches_golden;
use common::{graph_fixture_path, GRAPH_PROMPT};
use frink_core::kv_store::KvDtype;
use frink_gguf::GgufFile;
use frink_models::{gemma4_gguf_loader::load_gemma4_engine, Gemma4Engine};

/// libllama's own answers on these files part by up to 1.8e-3 between x86
/// and arm64: an input's last bit can move a GELU by one step of ggml's f16
/// table (`common::GELU_STEP_TOL`). So the line holds the graph and not the
/// form of the GELU, which `gemma4_engine`'s and `frink_core::ggml_gelu`'s
/// tests hold exactly.
const TOL: f32 = 5e-3;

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

/// `attention.head_count_kv` as an array. It was read as absent, so every
/// layer had as many K/V heads as query heads.
#[test]
fn a_number_of_kv_heads_for_each_layer_matches_llama_cpp() {
    check("gemma4_kv_heads");
}
