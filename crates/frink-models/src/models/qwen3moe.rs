//! `qwen3moe`: `src/models/qwen3moe.cpp` at the pinned commit.
//!
//! `qwen3`'s attention with a routed FFN: SOFTMAX gating with
//! renormalised top-k (`norm_w = true`, `:137-146`), which is the
//! default, and `n_ff != n_ff_exp`. No legacy table has a row for it.
//!
//! Evidence: `tests/qwen3moe_graph.rs`, a two-layer fixture against
//! libllama on all three forward paths.
//!
//! # Evidence notes: `qwen3moe`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/qwen3moe_graph.rs: a synthetic 2-layer fixture
//! (scripts/make_qwen3moe_fixture.py) compared against llama.cpp's
//! own qwen3moe graph via libllama, on all three forward paths.
//! Carries per-head QK norm before RoPE, head_dim * n_head != n_embd,
//! GQA, NEOX RoPE, softmax gating with renormalised top-k, and
//! n_ff != n_ff_exp.

use super::facts::ArchFacts;
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, QkNormStyle};

pub const DEF: ModelDef = ModelDef {
    names: &["qwen3moe"],
    source: "src/models/qwen3moe.cpp",
    profile: ArchProfile::gqa_neox("qwen3moe")
        .with_family(DecoderFamily::Qwen3Family)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: ArchFacts::DEFAULT,
    evidence: Some("tests/qwen3moe_graph.rs: a fixture against libllama's logits"),
};
