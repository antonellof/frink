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
//!
//! # Evidence notes: `pangu-embedded`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/pangu_embedded_graphs.rs: `pangu-embedded` (openPangu-
//! Embedded-1B / 7B), a decoder LLM that had been filed as an
//! embedding model from its name. `pangu-embed.cpp` is `llama.cpp`'s
//! graph with a REQUIRED `attn_output.bias` (`:37`), NEOX RoPE,
//! `n_rot == n_embd_head` (`:59`), fused or split QKV, `output` tied
//! when absent. Three fixtures: split, fused, separate `output`.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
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
    // `pangu-embedded` is openPangu-Embedded-1B / 7B (Huawei), a DECODER
    // LLM: `PanguEmbeddedForCausalLM`, `conversion/pangu.py` is a
    // `TextModel` with an `lm_head`, and "Embedded" means edge devices. It
    // was filed in the catalog as "embedding variant; deferred" and in
    // `embedding_model::NOT_YET` from the name alone. `pangu-embed.cpp` is
    // `llama.cpp`'s graph with one REQUIRED `attn_output.bias` (`:37`;
    // `crate::models::pangu_embedded`), NEOX RoPE (llama-model.cpp:2675).
    // Audited on tests/pangu_embedded_graphs.rs.
    profile: ArchProfile::gqa_neox("pangu-embedded"),
    facts: FACTS,
    evidence: Some(
        "tests/pangu_embedded_graphs.rs: required attn_output.bias and unread RoPE factor \
         fixtures against libllama's logits",
    ),
};
