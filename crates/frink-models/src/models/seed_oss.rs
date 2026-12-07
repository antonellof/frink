//! `seed_oss` (ByteDance Seed-OSS): `src/models/seed-oss.cpp` at the
//! pinned commit.
//!
//! - **The pre-FFN norm is stored as `post_attention_norm`** (`:36-37`
//!   create `attn_norm` and `attn_post_norm` and no `ffn_norm`, and
//!   `:113-116` norm the post-attention residual `ffn_inp` with
//!   `attn_post_norm` before SwiGLU). Same norm slot as
//!   [`super::gpt_oss`], without its attention sinks or biases.
//!
//! Evidence: `tests/one_match_arm_graphs.rs`, against libllama.
//!
//! # Evidence notes: `seed_oss`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `seed_oss`: the pre-FFN norm is stored as post_attention_norm and
//! there is no ffn_norm (seed-oss.cpp:36-37,113-115) -- gpt-oss's
//! slot, now a named list rather than an `arch == "gpt-oss"` flag.

use super::facts::{ArchFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::norm_sites::{NormSites, StoredNorm};

pub const FACTS: ArchFacts = ArchFacts {
    tensors: TensorFacts {
        norm_sites: NormSites {
            ffn: Some(StoredNorm::required(&["post_attention_norm"])),
            post_attn: None,
            ..NormSites::GENERIC
        },
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["seed_oss"],
    source: "src/models/seed-oss.cpp",
    profile: ArchProfile::gqa_neox("seed_oss"),
    facts: FACTS,
    evidence: Some(
        "tests/one_match_arm_graphs.rs: pre-FFN norm under post_attention_norm, a fixture \
         against libllama's logits",
    ),
};
