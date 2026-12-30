//! `NVFP4` models against llama.cpp (#1093): a llama whose projections
//! and head are all in the kind, each with a `.scale` of its own; the
//! same with the head tied to an F16 embedding; and one with routed
//! experts, a scale an expert, resident and streamed
//! (`scripts/make_kquant_fixture.py`).
//! libllama's greedy decode of 32 steps, on the int-dot kernels `frink`
//! ships.
//!
//! The int8 kernels are a process-wide switch read once, so this file
//! holds exactly ONE test.

mod common;
use common::engine_golden::assert_engine_matches_golden;
use common::{load_graph_fixture, GRAPH_PROMPT, GRAPH_TOL};
use frink_models::decoder::ExpertBacking;

#[test]
fn an_nvfp4_model_decodes_as_llama_cpp_does() {
    frink_core::weight_matrix::default_cpu_int_dot_on();
    assert!(frink_core::weight_matrix::cpu_int_dot_enabled());
    for name in ["llama_nvfp4", "llama_nvfp4_tied", "llama_nvfp4_moe"] {
        let decoder = load_graph_fixture(name);
        assert_engine_matches_golden(
            &decoder,
            name,
            &GRAPH_PROMPT,
            &[GRAPH_PROMPT.len()],
            GRAPH_TOL,
        );
    }

    let name = "llama_nvfp4_moe";
    let path = common::graph_fixture_path(name);
    let file = frink_gguf::GgufFile::open(&path).unwrap();
    let config = common::golden_config(&file).unwrap();
    let streamed = frink_models::Decoder::from_gguf_with_expert_cache(&path, config, Some(1 << 20));
    let streamed = streamed.expect("streamed");
    let stored = |b: &ExpertBacking| matches!(b, ExpertBacking::Stored { .. });
    assert!(streamed.layers.iter().all(|l| stored(&l.moe.experts)));
    assert_engine_matches_golden(
        &streamed,
        name,
        &GRAPH_PROMPT,
        &[GRAPH_PROMPT.len()],
        GRAPH_TOL,
    );
}
