//! `mamba2` (Mamba-Codestral-7B): `src/models/mamba2.cpp` at the pinned
//! commit.
//!
//! - **Every layer is the Mamba-2 block and nothing else**: no
//!   attention, no FFN, head_dim 0 ([`ZeroKvLayer::Mamba2`],
//!   `crate::mamba2`).
//! - **No RoPE**: there is no attention to rotate
//!   ([`crate::rope_layers::never`]).
//!
//! Evidence: `tests/mamba_graphs.rs`, against libllama.
//!
//! # Evidence notes: `mamba2`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! Listed with `jamba` under the same evidence (`crate::models::jamba`).

use super::facts::{ArchFacts, HparamRules, TopologyFacts};
use super::ModelDef;
use crate::layer_shapes::ZeroKvLayer;

pub const FACTS: ArchFacts = ArchFacts {
    topology: TopologyFacts {
        pure_recurrent_block: Some(ZeroKvLayer::Mamba2),
        ..ArchFacts::DEFAULT.topology
    },
    rules: HparamRules {
        rope_layers: crate::rope_layers::never,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["mamba2"],
    source: "src/models/mamba2.cpp",
    facts: FACTS,
    evidence: Some("tests/mamba_graphs.rs: fixtures against libllama's logits"),
};
