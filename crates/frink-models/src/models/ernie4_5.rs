//! `ernie4_5` (ERNIE-4.5 dense): `src/models/ernie4-5.cpp` at the
//! pinned commit.
//!
//! - **Optional `attn_output.bias`** (`:45`, `TENSOR_NOT_REQUIRED`):
//!   the rest of the dense graph (`:95-149`) is plain pre-norm GQA with
//!   NORM RoPE and SwiGLU.
//! - Note (not changed by this refactor): `:45` creates `wo_b` as
//!   `TENSOR_NOT_REQUIRED` while `:119` passes `NULL` to `build_attn`;
//!   frink loads and applies `attn_output.bias` when present, matching
//!   what `ATTN_OUT_BIAS_CREATORS` stated before this move.
//!
//! Evidence: `tests/fixture_away_graphs.rs`, against libllama.

use super::facts::{ArchFacts, TensorFacts};
use super::ModelDef;
use crate::proj_bias::Presence;

pub const FACTS: ArchFacts = ArchFacts {
    tensors: TensorFacts {
        attn_out_bias: Some(Presence::Optional),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["ernie4_5"],
    source: "src/models/ernie4-5.cpp",
    facts: FACTS,
    evidence: Some(
        "tests/fixture_away_graphs.rs: dense ERNIE-4.5 fixture against libllama's logits",
    ),
};
