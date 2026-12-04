//! `qwen35moe` (Qwen3.5-35B-A3B and up): `src/models/qwen35moe.cpp` at
//! the pinned commit.
//!
//! [`crate::models::qwen35`]'s facts: the pre-FFN norm under
//! `post_attention_norm`, the gate interleaved inside `attn_q`, and the
//! NextN blocks. The MoE FFN is read from the file.
//!
//! Evidence: `tests/qwen35_graphs.rs`, against libllama.

use super::ModelDef;

pub const DEF: ModelDef = ModelDef {
    names: &["qwen35moe"],
    source: "src/models/qwen35moe.cpp",
    facts: super::qwen35::FACTS,
    evidence: Some("tests/qwen35_graphs.rs: MoE fixtures against libllama's logits"),
};
