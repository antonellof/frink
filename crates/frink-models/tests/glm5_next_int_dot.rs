//! GLM-5.3-Flash with Q8_0 experts and projections, on the int-dot
//! kernels `frink` ships: libllama's greedy decode, resident and with
//! experts streamed through a store smaller than one layer's.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).
//!
//! The prompt is chosen (ADR 0009, "One golden for every host").
//! Activations are rounded to int8 in front of the quantized weights, so a
//! last-bit difference between two ISAs can flip one: on other prompts
//! libllama's own x86 and arm64 answers are 0.17 and 22 apart. This one's
//! answer does not move when every matmul input is perturbed by up to 2
//! ulps (256 seeds), the steadiest of 1502 prompts tried.

mod common;
use common::engine_golden::assert_engine_matches_golden;
use common::glm5_next::load;
use common::graph_fixture_path;

#[test]
fn q8_0_experts_match_llama_cpp_resident_and_streamed() {
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    assert!(
        frink_core::weight_matrix::cpu_int_dot_enabled(),
        "the switch was read before this test set it"
    );
    for budget in [None, Some(16 * 1024)] {
        assert_engine_matches_golden(
            &load("glm5_next_q8", budget),
            "glm5_next_q8",
            &[45, 36, 14, 13, 40, 15],
            &[6],
            2e-4,
        );
    }
    // A gate computed ahead of the read is another engine's.
    std::env::set_var("FRINK_EXPERT_GATE_AHEAD", "1");
    let path = graph_fixture_path("glm5_next_q8");
    let path = std::path::Path::new(&path);
    let refused = frink_models::load_glm5_next_engine_from_path(path, Some(16 * 1024));
    let refused = refused.err().expect("refused").to_string();
    assert!(refused.contains("the GLM-5.3-Flash engine"), "{refused}");
}
