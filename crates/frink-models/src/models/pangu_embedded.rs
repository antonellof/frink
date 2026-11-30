//! `pangu-embedded` (openPangu-Embedded): `src/models/pangu-embed.cpp`
//! at the pinned commit.
//!
//! - **REQUIRED `attn_output.bias`** (`:37`, flag `0`, passed to
//!   `build_attn` at `:107`). Everything else (`:79-159`) is plain
//!   pre-norm RMSNorm GQA with NEOX RoPE, SwiGLU, and optional tied
//!   `output.weight`.
//! - Note (not changed by this refactor): `:41-46` creates optional
//!   `rope_long`/`rope_short` or `rope_freqs` tensors, while `:91-100`
//!   pass `nullptr` for `rope_factors` into `ggml_rope_ext`.
//!
//! Evidence: `tests/pangu_embedded_graphs.rs`, against libllama.

use super::facts::{ArchFacts, TensorFacts};
use super::ModelDef;
use crate::proj_bias::Presence;

pub const FACTS: ArchFacts = ArchFacts {
    tensors: TensorFacts {
        attn_out_bias: Some(Presence::Required),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["pangu-embedded"],
    source: "src/models/pangu-embed.cpp",
    facts: FACTS,
    evidence: Some(
        "tests/pangu_embedded_graphs.rs: required attn_output.bias fixture against libllama's \
         logits",
    ),
};
