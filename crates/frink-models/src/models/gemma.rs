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
//!
//! # Evidence notes: `gemma`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `gemma` (gemma.cpp:3-11,13-34,41-138): Gemma-1, the oldest row of
//! the family and the last one that was not evidenced. Its three
//! Gemma-specific pieces were already implemented for `GemmaFamily`
//! and the fixture is what proves each of them: the sqrt(n_embd)
//! embedding scale (:49), GeGLU rather than SwiGLU (:112,
//! LLM_FFN_GELU) and a `1/sqrt(head_dim)` attention scale that
//! llama.cpp reaches by scaling Q at :86 and passing kq_scale = 1.0f
//! at :91, which is what leaving `attention_scale` as None already
//! produces. Its lm_head is TIED with no fallback (:20), so the
//! fixture ships no `output.weight` and the embedding scale is not
//! cancelled downstream. Gemma-1 declares no softcap and no sliding
//! window, so the Gemma-2/3 machinery must resolve to inert, and
//! `tests/fixture_away_graphs.rs` asserts that rather than assuming
//! it.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, QkNormStyle};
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
    // `gemma` was FIXTURE-AWAY in the catalog until it got its fixture
    // (`tests/fixture_away_graphs.rs`); it is audited now and carries no
    // verdict at all.
    profile: ArchProfile::gqa_neox("gemma")
        .with_family(DecoderFamily::GemmaFamily)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some("tests/fixture_away_graphs.rs: fixture against libllama's logits"),
};
