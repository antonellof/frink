//! `chatglm` (ChatGLM): `src/models/chatglm.cpp` at the pinned commit.
//!
//! No table row: every fact is the generic path's, read from the file.
//! The three that made it look like more are file-driven:
//!
//! - **The fused `attn_qkv` and its bias** (`:42`, `create_tensor_qkv`),
//!   sliced by one decision in `crate::qkv_fused`.
//! - **The fused gate+up SwiGLU** (`:48,119-124`): `ffn_up` is
//!   `{n_embd, n_ff * 2}`, phi3's call shape.
//! - **Partial RoPE**, from `rope.dimension_count`
//!   (`conversion/chatglm.py:151` writes `head_dim * 0.5`).
//!
//! Evidence: `tests/one_match_arm_graphs.rs`, against libllama.
//!
//! # Evidence notes: `chatglm`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/one_match_arm_graphs.rs: the FUSED-`attn_qkv.bias` pair.
//! `create_tensor_qkv` (llama-model.cpp:2886-2900) creates the bias
//! beside a fused `wqkv`, and `build_qkv` (llama-graph.cpp:1605-1609)
//! adds it to the fused projection before splitting. frink split the
//! fused WEIGHT and then looked for the bias only under the split
//! `attn_q.bias` names, so it was dropped and all three projections
//! ran unbiased. Both halves now come out of one decision in
//! `qkv_fused`, sliced by the same spans.
//!
//! `chatglm` (chatglm.cpp:25-52,58-161) was the LAST ONE MATCH ARM
//! row anywhere in this file. It also pins the two things that made
//! it look fixture-away and are not: PARTIAL RoPE
//! (conversion/chatglm.py:151 writes `rope_dimension_count` as
//! `head_dim * 0.5`) and the fused gate+up SwiGLU
//! (chatglm.cpp:48,128-133), which is phi3's call shape.

use super::facts::ArchFacts;
use super::ModelDef;
use crate::arch::ArchProfile;

pub const DEF: ModelDef = ModelDef {
    names: &["chatglm"],
    source: "src/models/chatglm.cpp",
    // `chatglm` was the last ONE MATCH ARM row in the catalog. Its arm --
    // the fused `attn_qkv.bias` -- landed in `crate::qkv_fused` and has a
    // libllama-golden fixture (`tests/one_match_arm_graphs.rs`), so the
    // class is empty now.
    profile: ArchProfile::gqa_norm("chatglm"),
    facts: ArchFacts::DEFAULT,
    evidence: Some(
        "tests/one_match_arm_graphs.rs: fused-QKV-bias fixture against libllama's logits",
    ),
};
