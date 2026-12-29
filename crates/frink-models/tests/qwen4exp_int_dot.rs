//! Qwen4 with Q8_0 experts, projections and n-gram table, the table's
//! `.scale` beside it, on the int-dot kernels `frink` ships: libllama's
//! greedy decode, resident and with experts streamed through a store
//! smaller than one layer's.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).
//!
//! The prompt is one whose 32 greedy choices libllama makes by a wide
//! margin (ADR 0009, "One golden for every host").

mod common;
use common::engine_golden::assert_engine_matches_golden;
use common::graph_fixture_path;
use common::qwen4exp::load;

#[test]
fn q8_0_experts_match_llama_cpp_resident_and_streamed() {
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    assert!(
        frink_core::weight_matrix::cpu_int_dot_enabled(),
        "the switch was read before this test set it"
    );
    for budget in [None, Some(16 * 1024)] {
        assert_engine_matches_golden(
            &load("qwen4exp_q8", budget),
            "qwen4exp_q8",
            &[30, 18, 17, 34, 36, 24],
            &[6],
            2e-4,
        );
    }
    // A gate computed ahead of the read is another engine's.
    std::env::set_var("FRINK_EXPERT_GATE_AHEAD", "1");
    let path = graph_fixture_path("qwen4exp_q8");
    let path = std::path::Path::new(&path);
    let refused = frink_models::load_qwen4exp_engine_from_path(path, Some(16 * 1024));
    let refused = refused.err().expect("refused").to_string();
    assert!(refused.contains("the Qwen4 engine"), "{refused}");
}
