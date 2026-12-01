//! `pangu-embedded` (openPangu-Embedded): `src/models/pangu-embed.cpp`
//! at the pinned commit.
//!
//! - **REQUIRED `attn_output.bias`** (`:37`, flag `0`, passed to
//!   `build_attn` at `:107`).
//! - **Unread RoPE factor tensors** (`:41-46` create `rope_long`/
//!   `rope_short` or `rope_freqs` by scaling type, while `:91-100` pass
//!   `nullptr` for `rope_factors` into `ggml_rope_ext`): loaded and
//!   ignored as upstream ignores them (`RopeFactors::Unread`).
//! - Everything else (`:79-159`) is plain pre-norm RMSNorm GQA with
//!   NEOX RoPE, SwiGLU, and optional tied `output.weight`.
//!
//! Evidence: `tests/pangu_embedded_graphs.rs`, against libllama,
//! including `pangu_embedded_rope_tiny`.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts};
use super::ModelDef;
use crate::proj_bias::Presence;
use crate::rope_factors::{FactorTensors, RopeFactors};

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        rope_factors: RopeFactors::Unread(
            FactorTensors::ByScalingType,
            "pangu-embed.cpp:41-46 create, :91-100 pass nullptr",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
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
        "tests/pangu_embedded_graphs.rs: required attn_output.bias and unread RoPE factor \
         fixtures against libllama's logits",
    ),
};
