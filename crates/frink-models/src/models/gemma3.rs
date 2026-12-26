//! `gemma3` (Gemma-3): `src/models/gemma3.cpp` at the pinned commit.
//!
//! - **Optional standard SWA, period 6**, the full layer last (`:4-7`).
//!   The sliding layers' RoPE base is the key or llama.cpp's 10000
//!   default, NOT the model's, and their scale stays 1.
//! - **The 27B's attention scale** is `1 / sqrt(n_embd / n_head)`
//!   (`case 62`, [`attention_scale_override`]).
//! - The softcap, GeGLU and the embedding scale come from the Gemma
//!   family in the catalog row.
//! - **Image rows** (docs/plans/multimodal.md, step 7): a Gemma 3
//!   mmproj's rows are decoded at text positions, unscaled (the
//!   `sqrt(n_embd)` scale is the token lookup's), and libmtmd decodes
//!   them with causal attention off (`crate::decoder` `embd_rows`).
//!
//! Evidence: the Gemma-3-1B row in `benchmarks/suite.json`.
//!
//! # Evidence notes: `gemma3`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! Gemma-3-1B.
//!
//! Listed with `llama` under the same evidence (`crate::models::llama`).

use super::facts::{ArchFacts, HparamRules, ScalingFacts, SwaFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind, QkNormStyle};
use crate::capability::SwaPattern;
use crate::swa_layers::PatternKeyRead;

/// `gemma3.cpp`'s `case 62: LLM_TYPE_27B`.
pub fn attention_scale_override(
    _arch: &str,
    n_layers: usize,
    hidden_dim: usize,
    n_heads: usize,
    head_dim: usize,
) -> Option<f32> {
    crate::capability::gemma_27b_attention_scale(62, n_layers, hidden_dim, n_heads, head_dim)
}

pub const FACTS: ArchFacts = ArchFacts {
    swa: SwaFacts {
        default_layout: Some(SwaPattern {
            period: 6,
            dense_first: false,
        }),
        pattern_key_read: PatternKeyRead::ArrayThenScalar,
        ..ArchFacts::DEFAULT.swa
    },
    scaling: ScalingFacts {
        // The Gemma family scales the embeddings by `sqrt(n_embd)`.
        embeddings_scaled_by_sqrt_n_embd: true,
        scales_query: Some("gemma3.cpp:133"),
        ..ArchFacts::DEFAULT.scaling
    },
    rules: HparamRules {
        attention_scale_override,
        ..HparamRules::LEGACY
    },
    topology: TopologyFacts {
        // A Gemma 3 image (`mtmd.cpp:917-933`: a NEOX rope is
        // `MTMD_POS_TYPE_NORMAL`). `build_inp_embd(tok_embd,
        // sqrtf(n_embd))` (`gemma3.cpp:88`) scales token rows only
        // (`llama-graph.cpp:3021-3045`); an embedding row enters as it is.
        text_position_embedding_rows: Some(
            "src/models/gemma3.cpp:88; llama-graph.cpp:3021-3045; tools/mtmd/mtmd.cpp:917-933",
        ),
        ..ArchFacts::DEFAULT.topology
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["gemma3"],
    source: "src/models/gemma3.cpp",
    profile: ArchProfile::gqa_neox("gemma3")
        .with_family(DecoderFamily::GemmaFamily)
        .with_memory(MemoryKind::KvIswa)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some("benchmarks/suite.json: Gemma-3-1B against llama.cpp"),
};
