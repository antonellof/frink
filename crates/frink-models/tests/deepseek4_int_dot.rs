//! DeepSeek-V4 with MXFP4 experts, the dtype its converter writes, on the
//! int-dot kernels `frink` ships: libllama's greedy decode from a
//! 230-token prompt, resident and with experts streamed through a store
//! smaller than one layer's.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).

mod common;
use common::graph_fixture_path;
use frink_models::engine_factory::load_deepseek4_engine_from_path;

use common::deepseek4::{assert_matches_llama, long_prompt};

#[test]
fn mxfp4_experts_match_llama_cpp_resident_and_streamed() {
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    assert!(
        frink_core::weight_matrix::cpu_int_dot_enabled(),
        "the switch was read before this test set it"
    );
    for budget in [None, Some(8 * 1024)] {
        assert_matches_llama(
            "deepseek4_mxfp4_long",
            "deepseek4_mxfp4",
            &long_prompt(),
            budget,
            2e-4,
        );
    }

    // A setting this engine does not honour stops the load, and only
    // where there is a store to read ahead for.
    std::env::set_var("FRINK_EXPERT_GATE_AHEAD", "1");
    let path = graph_fixture_path("deepseek4_mxfp4");
    let load = |budget| load_deepseek4_engine_from_path(std::path::Path::new(&path), budget);
    let refused = load(Some(8 * 1024))
        .err()
        .expect("read-ahead is refused")
        .to_string();
    assert!(
        refused.contains("FRINK_EXPERT_GATE_AHEAD") && refused.contains("DeepSeek-V4"),
        "{refused}"
    );
    assert!(load(None).is_ok());
}
