//! `ernie4_5` (ERNIE-4.5 dense): `src/models/ernie4-5.cpp` at the
//! pinned commit.
//!
//! - Plain pre-norm GQA with NORM RoPE and SwiGLU (`:95-149`), Q and
//!   `wo` sized from `n_embd_head_k * n_head` rather than `n_embd`.
//!   No legacy table has a row for it, so every fact is the default.
//! - **`attn_output.bias` is loaded and never added**: `:45` creates
//!   `wo_b` as `TENSOR_NOT_REQUIRED` and `:118-119` pass `NULL` as the
//!   bias to `build_attn`. A file carrying it is served with it unread
//!   (`crate::unread_tensors`), so `attn_out_bias` is `None` here
//!   (#650; frink used to add it).
//!
//! Evidence: `tests/fixture_away_graphs.rs`, against libllama, including
//! a fixture carrying a nonzero `attn_output.bias`.
//!
//! # Evidence notes: `ernie4_5`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `ernie4_5` DENSE (ernie4-5.cpp:36-69,95-149): NORM RoPE, head_dim
//! decoupled from n_embd/n_head. `ernie4_5-moe` is a different row
//! with its own fixture, above.

use super::facts::{ArchFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;

pub const FACTS: ArchFacts = ArchFacts {
    tensors: TensorFacts {
        unread_layer_tensors: &["attn_output.bias"],
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["ernie4_5"],
    source: "src/models/ernie4-5.cpp",
    // Was FIXTURE-AWAY in `NORM_ROPE_TRIAGED` and now has the fixture:
    // `tests/fixture_away_graphs.rs`, same evidence standard.
    profile: ArchProfile::gqa_norm("ernie4_5"),
    facts: FACTS,
    evidence: Some(
        "tests/fixture_away_graphs.rs: dense ERNIE-4.5 fixture, with and without an unread \
         attn_output.bias, against libllama's logits",
    ),
};
