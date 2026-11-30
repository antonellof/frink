//! `apertus` (Apertus): `src/models/apertus.cpp` at the pinned commit.
//!
//! - **Per-layer xIELU activation, ungated** (`:6-9,45-46,128-143`):
//!   reads the four REQUIRED `xielu.*` arrays (`alpha_n`, `alpha_p`,
//!   `beta`, `eps`) and runs `down(ggml_xielu(up(cur), ...))`.
//! - **Optional `attn_output.bias`** (`:42`, `TENSOR_NOT_REQUIRED`,
//!   passed to `build_attn` at `:110`).
//! - **Unread QK-norm biases** (`:50,52` create `attn_q_norm.bias` and
//!   `attn_k_norm.bias` as `TENSOR_NOT_REQUIRED`, while `:93,96` pass
//!   `NULL` into `build_norm(..., LLM_NORM_RMS, il)`): ignored here as
//!   upstream ignores them (`unread_layer_tensors`).
//! - Note (not changed by this refactor): `:24,49,51` create `output`,
//!   `attn_q_norm.weight`, and `attn_k_norm.weight` with flag `0`
//!   (REQUIRED upstream), whereas the generic loader falls back to tied
//!   embeddings for `output` and treats Q/K norm weights as optional.
//!
//! Evidence: `tests/per_layer_activation_graphs.rs`, against libllama,
//! including a fixture carrying nonzero `attn_{q,k}_norm.bias`.

use super::facts::{ArchFacts, FfnFacts, TensorFacts};
use super::ModelDef;
use crate::proj_bias::Presence;

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        xielu: true,
        ..ArchFacts::DEFAULT.ffn
    },
    tensors: TensorFacts {
        attn_out_bias: Some(Presence::Optional),
        unread_layer_tensors: &["attn_q_norm.bias", "attn_k_norm.bias"],
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["apertus"],
    source: "src/models/apertus.cpp",
    facts: FACTS,
    evidence: Some(
        "tests/per_layer_activation_graphs.rs: per-layer xIELU and unread QK-norm bias fixtures \
         against libllama's logits",
    ),
};
