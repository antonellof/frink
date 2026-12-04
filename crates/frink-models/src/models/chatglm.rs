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

use super::facts::ArchFacts;
use super::ModelDef;

pub const DEF: ModelDef = ModelDef {
    names: &["chatglm"],
    source: "src/models/chatglm.cpp",
    facts: ArchFacts::DEFAULT,
    evidence: Some(
        "tests/one_match_arm_graphs.rs: fused-QKV-bias fixture against libllama's logits",
    ),
};
