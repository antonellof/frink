//! `rwkv6` and `rwkv6qwen2` (`src/models/rwkv6.cpp`, `rwkv6qwen2.cpp`) against
//! libllama. `scripts/make_rwkv6_fixture.py` says what each file shows, and
//! `common/rwkv6.rs` where the limits come from.

mod common;

/// Sabotage: leave out the halving of the stream; mix by the separate weights
/// in another order; repeat the heads of keys and values as `ABAB`; leave out
/// the scale of the gated linear attention; load the last norm without its
/// bias.
#[test]
fn every_cut_of_the_prompt_is_llama_cpps_answer() {
    common::rwkv7::every_cut_is_llama_cpps_answer(common::rwkv6::CASES);
}
