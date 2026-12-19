//! DeepSeek-V4 with MXFP4 experts, the dtype its converter writes, on the
//! int-dot kernels `frink` ships: libllama's greedy decode, resident and
//! with experts streamed through a store smaller than one layer's.
//!
//! The prompt is chosen. Activations are rounded to int8 in front of the
//! quantized weights, so a last-bit difference between two ISAs can flip
//! one and move this small model's logits by 0.1: from 230 tokens,
//! libllama's own arm64 and x86 answers are 0.19 apart. This prompt's
//! answer does not move when every matmul input is perturbed by an ulp
//! (64 seeds); the long path is held by the F32 fixture
//! (`deepseek4_graphs.rs`).
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).

mod common;
use common::graph_fixture_path;
use frink_models::engine_factory::load_deepseek4_engine_from_path;

use common::deepseek4::assert_matches_llama;

#[test]
fn mxfp4_experts_match_llama_cpp_resident_and_streamed() {
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    assert!(
        frink_core::weight_matrix::cpu_int_dot_enabled(),
        "the switch was read before this test set it"
    );
    for budget in [None, Some(8 * 1024)] {
        assert_matches_llama(
            "deepseek4_mxfp4",
            "deepseek4_mxfp4",
            &[20, 19, 18, 17, 16, 15],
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
