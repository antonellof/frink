//! Mistral 5 with MXFP4 experts and Q8_0 projections, the types its
//! converter writes, on the int-dot kernels `frink` ships: libllama's
//! greedy decode, resident and with experts streamed through a store
//! smaller than one layer's.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).
//!
//! The prompt is one whose 32 steps libllama's x86 and arm64 kernels
//! answer alike; on the usual six tokens they part at step 3 (ADR 0009),
//! and `tools/oracle/parity.py` holds frink to each host's own there.

mod common;
use common::engine_golden::assert_engine_matches_golden;
use common::nemochonk::load;

#[test]
fn mxfp4_experts_match_llama_cpp_resident_and_streamed() {
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    assert!(
        frink_core::weight_matrix::cpu_int_dot_enabled(),
        "the switch was read before this test set it"
    );
    for budget in [None, Some(8 * 1024)] {
        assert_engine_matches_golden(
            &load("nemochonk_mxfp4", budget),
            "nemochonk_mxfp4",
            &[36, 39, 28, 16, 12, 11],
            &[6],
            2e-4,
        );
    }
}
