//! `qwen3`: `src/models/qwen3.cpp` at the pinned commit.
//!
//! The generic body with per-head Q/K RMSNorm before RoPE and an
//! explicit head width (`head_dim * n_head != n_embd`), both of which
//! the catalog row's `QkNormStyle` and the file's
//! `attention.key_length` carry. No legacy table has a row for it, so
//! every fact is the default. `cls_out` (`:29`) is the reranker head,
//! `crate::rank_head`'s.
//!
//! Evidence: the Qwen3-0.6B row in `benchmarks/suite.json`.
//!
//! # Evidence notes: `qwen3`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! Qwen3-0.6B.
//!
//! Listed with `llama` under the same evidence (`crate::models::llama`).

use super::facts::ArchFacts;
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, QkNormStyle};

pub const DEF: ModelDef = ModelDef {
    names: &["qwen3"],
    source: "src/models/qwen3.cpp",
    profile: ArchProfile::gqa_neox("qwen3")
        .with_family(DecoderFamily::Qwen3Family)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: ArchFacts::DEFAULT,
    evidence: Some("benchmarks/suite.json: Qwen3-0.6B against llama.cpp"),
};
