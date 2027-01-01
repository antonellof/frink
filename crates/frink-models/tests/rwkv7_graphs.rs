//! `rwkv7` and `arwkv7` (`src/models/rwkv7.cpp`, `arwkv7.cpp`) against
//! libllama. `scripts/make_rwkv7_fixture.py` says what each file shows, and
//! `common/rwkv7.rs` where the limits come from.

mod common;

/// Sabotage: keep the first row of a batch in `shifted`; start the recurrence
/// from zeros in `RwkvEngine::prefill`.
#[test]
fn every_cut_of_the_prompt_is_llama_cpps_answer() {
    common::rwkv7::every_cut_is_llama_cpps_answer(common::rwkv7::CASES);
}
