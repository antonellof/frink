//! `qwen3next` (Qwen3-Next-80B-A3B): `src/models/qwen3next.cpp` at the
//! pinned commit.
//!
//! [`crate::models::qwen35`]'s facts: the pre-FFN norm under
//! `post_attention_norm`, the gate interleaved inside `attn_q`, and the
//! NextN blocks. Its gated delta-net (`crate::gdn`) is keyed on the name
//! there.
//!
//! Evidence: `tests/qwen35_graphs.rs`, against libllama.
//!
//! # Evidence notes: `qwen3next`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/qwen35_graphs.rs: `qwen3next` (Qwen3-Next-80B-A3B), the
//! same layers with the V heads GROUPED over the K heads
//! (`qwen3next.cpp:521-539`, `HeadMap::Grouped`), beta and alpha in
//! one `ssm_ba` projection (`:96,422-436`, split by row into
//! `gdn::BetaAlpha` at load) and
//! plain NEOX RoPE (`:282-291`). The legacy fused `ssm_in` is refused
//! by name.

use super::ModelDef;

pub const DEF: ModelDef = ModelDef {
    names: &["qwen3next"],
    source: "src/models/qwen3next.cpp",
    facts: super::qwen35::FACTS,
    evidence: Some("tests/qwen35_graphs.rs: fixture against libllama's logits"),
};
