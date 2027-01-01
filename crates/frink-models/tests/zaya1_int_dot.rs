//! ZAYA1 with Q8_0 projections and experts, on the int-dot kernels `frink`
//! ships, against libllama's greedy decode over a run's default cache. The
//! convolutions and the router stay F32, as `llama-quantize` leaves them.
//!
//! A binary of its own, holding one test, because `FRINK_CPU_INT_DOT` is
//! read once per process (`streaming_int_dot.rs`).
//!
//! The file is chosen by libllama alone (`scripts/make_zaya1_fixture.py`).
//! None of the 64 copies with every F32 tensor moved by one last bit moves a
//! logit, so the limit written down before the engine was 0. That was one
//! machine's: libllama's own answers on arm64 and on x86 are 2.0e-6 apart
//! here, and CI's first run showed it. The limit is now what the oracle calls
//! the same golden (`tools/oracle/goldens.py --tol`), on either.

mod common;
use common::engine_golden::{greedy_of, read_golden, STEPS};
use common::{argmax, worst_vs};

/// `goldens.py`'s default tolerance.
const SAME_GOLDEN: f32 = 3e-6;

#[test]
fn a_quantized_decode_is_llama_cpps() {
    std::env::set_var("FRINK_CPU_INT_DOT", "1");
    common::backend();
    assert!(
        frink_core::weight_matrix::cpu_int_dot_enabled(),
        "the switch was read before this test set it"
    );
    let (engine, g) = (
        common::zaya1::load("zaya1_q8", true),
        read_golden("zaya1_q8"),
    );
    for batches in [vec![g.prompt.len()], vec![1; g.prompt.len()]] {
        let rows = greedy_of("zaya1_q8", &engine, &g.prompt, &batches, STEPS);
        let worst = rows
            .iter()
            .zip(&g.logits)
            .map(|(a, b)| worst_vs(a, b))
            .fold(0f32, common::nan_max);
        eprintln!("zaya1_q8 in {}: worst {worst:e}", batches.len());
        assert!(
            worst <= SAME_GOLDEN,
            "in {} batches: {worst:e}",
            batches.len()
        );
        let tokens: Vec<usize> = rows.iter().map(|r| argmax(r)).collect();
        assert_eq!(tokens, g.tokens, "greedy tokens");
    }
}
