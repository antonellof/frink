//! `qwen3next` (Qwen3-Next-80B-A3B): `src/models/qwen3next.cpp` at the
//! pinned commit.
//!
//! [`crate::models::qwen35`]'s facts: the pre-FFN norm under
//! `post_attention_norm`, the gate interleaved inside `attn_q`, and the
//! NextN blocks. Its gated delta-net (`crate::gdn`) is keyed on the name
//! there.
//!
//! Evidence: `tests/qwen35_graphs.rs`, against libllama.

use super::ModelDef;

pub const DEF: ModelDef = ModelDef {
    names: &["qwen3next"],
    source: "src/models/qwen3next.cpp",
    facts: super::qwen35::FACTS,
    evidence: Some("tests/qwen35_graphs.rs: fixture against libllama's logits"),
};
