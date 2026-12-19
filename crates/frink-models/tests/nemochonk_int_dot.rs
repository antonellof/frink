//! Mistral 5 with MXFP4 experts and Q8_0 projections, the types its
//! converter writes, on the int-dot kernels `frink` ships: libllama's
//! greedy decode, resident and with experts streamed through a store
//! smaller than one layer's.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).

mod common;
use common::engine_golden::assert_engine_matches_golden;
use common::nemochonk::load;

/// A prompt on which the ulp between ggml's two Q8_0 products of a
/// six-row weight reaches a quantizer's rounding on ARM;
/// [`common::GRAPH_PROMPT`] hides it (#885). The other ulps fixed with it
/// stay hidden here too, and are held by unit tests beside their code.
const ULP_PROMPT: [usize; 30] = [
    28, 24, 42, 40, 47, 7, 34, 18, 43, 44, 21, 43, 4, 29, 43, 12, 43, 28, 20, 14, 7, 41, 3, 25, 19,
    29, 46, 37, 22, 12,
];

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
            &common::GRAPH_PROMPT,
            &[6],
            2e-4,
        );
        assert_engine_matches_golden(
            &load("nemochonk_mxfp4", budget),
            "nemochonk_mxfp4_30",
            &ULP_PROMPT,
            &[30],
            2e-4,
        );
    }
}
