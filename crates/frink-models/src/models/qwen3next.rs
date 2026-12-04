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
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind, QkNormStyle};

pub const DEF: ModelDef = ModelDef {
    names: &["qwen3next"],
    source: "src/models/qwen3next.cpp",
    // Qwen3.5 dense (`qwen35`: 0.8B / 2B / 4B / 9B / 27B) left the
    // hybrid group on 2026-09-14: the gated delta net is a block
    // where attention would be (`crate::gdn`, `AttnShape::Gdn`,
    // decided by `gdn::recurrent_layers`), its full-attention layers
    // gate through a double-width `wq` (`attn_gate::
    // q_gate_interleaved`), per-head QK norm, partial IMROPE
    // (NEOX on text positions, `crate::mrope`), the pre-FFN norm
    // under `post_attention_norm` (`norm_sites`). Audited on
    // tests/qwen35_graphs.rs.
    // `qwen35moe` (Qwen3.5-35B-A3B, 122B-A10B, 397B-A17B) is the same
    // layers with `qwen2moe`'s FFN (`qwen35moe.cpp:496-538`: softmax,
    // `norm_w = true`, the shared expert scaled by its own sigmoid
    // gate), which the generic path has served since OLMoE.
    // `qwen3next` (Qwen3-Next-80B-A3B) is `qwen35moe`'s layers with
    // the V heads GROUPED over the K heads and beta / alpha in one
    // `ssm_ba` projection (`gdn::GROUPED_HEAD_ARCHITECTURES`,
    // `gdn::split_ba_rows`), plain NEOX RoPE with no sections
    // (llama-model.cpp:2678).
    profile: ArchProfile::gqa_neox("qwen3next")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: super::qwen35::FACTS,
    evidence: Some("tests/qwen35_graphs.rs: fixture against libllama's logits"),
};
