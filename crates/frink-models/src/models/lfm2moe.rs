//! `lfm2moe` (LFM2-8B-A1B, LFM2-24B-A2B): `src/models/lfm2moe.cpp` at
//! the pinned commit.
//!
//! [`crate::models::lfm2`]'s facts, with the MoE graph's reach note
//! ([`crate::layer_shapes::LFM2MOE_SHAPES`]): the same short-convolution
//! layers and the same `token_embd_norm` output norm (`:28`). The MoE
//! FFN is read from the file.
//!
//! Evidence: `tests/lfm2_graphs.rs`, against libllama.

use super::facts::{ArchFacts, TopologyFacts};
use super::ModelDef;

pub const FACTS: ArchFacts = ArchFacts {
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::LFM2MOE_SHAPES),
        ..super::lfm2::FACTS.topology
    },
    ..super::lfm2::FACTS
};

pub const DEF: ModelDef = ModelDef {
    names: &["lfm2moe"],
    source: "src/models/lfm2moe.cpp",
    facts: FACTS,
    evidence: Some("tests/lfm2_graphs.rs: MoE fixture against libllama's logits"),
};
