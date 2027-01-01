//! MiniMax-M3 on the engine of `frink_models::mla_dsa`, held to libllama's
//! 32-step greedy decode of `minimax_m3_tiny.gguf`
//! (`scripts/make_minimax_m3_fixture.py`), for a prompt too short for its
//! indexer to choose and one of many blocks.
//!
//! `minimax_m3*.txt` are without flash attention, where every layer reads
//! the whole history, `_flash` with it over an F32 cache, which the layers
//! with an indexer read as it is, and `_f16` over what a run without a flag
//! has. The Q8_0 file is `minimax_m3_int_dot.rs`.

mod common;
use common::engine_golden::{aperiodic_prompt, assert_engine_matches_golden};
use common::GRAPH_PROMPT;
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::MlaDsaEngine;

/// A golden's suffix, its cache and graph, and the limits of the short and
/// the long prompt: twice what libllama's own answer moves over 64 copies of
/// the file, each with every F32 tensor moved by one last bit. Set before
/// frink read the file, which libllama alone chose.
type Run = (&'static str, KvDtype, FlashAttn, [f32; 2]);
const RUNS: [Run; 3] = [
    ("", KvDtype::F32, FlashAttn::Off, [4.0e-5, 3.2e-5]),
    ("_flash", KvDtype::F32, FlashAttn::On, [1.0e-3, 4.2e-4]),
    ("_f16", KvDtype::F16, FlashAttn::Auto, [3.4e-3, 6.0e-3]),
];

fn load((_, kv, flash_attn, _): Run) -> MlaDsaEngine {
    let mut engine = common::mla_dsa::load("minimax_m3").expect("loads");
    (engine.kv_dtype, engine.flash_attn) = (kv, flash_attn);
    engine
}

#[test]
fn minimax_m3_matches_llama_cpp() {
    for run in RUNS {
        let (engine, (name, .., [short, long])) = (load(run), run);
        let (golden, prompt) = (format!("minimax_m3{name}"), aperiodic_prompt());
        assert_engine_matches_golden(&engine, &golden, &GRAPH_PROMPT, &[6], short);
        let golden = format!("{golden}_long");
        assert_engine_matches_golden(&engine, &golden, &prompt, &[prompt.len()], long);
    }
}
