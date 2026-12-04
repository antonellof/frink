//! `gemma` (Gemma-1): `src/models/gemma.cpp` at the pinned commit.
//!
//! - **The head is `token_embd` DUPLICATED** (`:20`): the graph never
//!   creates `output.weight`, and a file carrying one is refused (#670).
//! - **Embeddings scaled by `sqrt(n_embd)`** (`:49`), the Gemma family's
//!   rule. GeGLU and the `1/sqrt(head_dim)` attention scale (Q scaled at
//!   `:79`, `kq_scale = 1.0f` at `:84`) come from the family in the
//!   catalog row. No softcap and no sliding window, and unlike `gemma2`
//!   and `gemma3` no 27B branch (`:6-10`).
//!
//! Evidence: `tests/fixture_away_graphs.rs`, against libllama.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts};
use super::ModelDef;
use crate::required_tensors::OutputHead;

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        // The Gemma family scales the embeddings by `sqrt(n_embd)`.
        embeddings_scaled_by_sqrt_n_embd: true,
        ..ArchFacts::DEFAULT.scaling
    },
    tensors: TensorFacts {
        output_head: OutputHead::TiedOnly("gemma.cpp:20"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["gemma"],
    source: "src/models/gemma.cpp",
    facts: FACTS,
    evidence: Some("tests/fixture_away_graphs.rs: fixture against libllama's logits"),
};
