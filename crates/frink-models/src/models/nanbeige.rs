//! `nanbeige` (Nanbeige): `src/models/nanbeige.cpp` at the pinned
//! commit.
//!
//! - **Per-layer arrays replicated to every logical slot** (`:24-26`,
//!   [`crate::layer_shapes::NANBEIGE_SHAPES`]).
//! - **RoPE `rope_freqs.weight` applied** (`:57,113-124`).
//! - The layer loop (`num_loops`, `:6-31,167-175`) is
//!   `crate::layer_loops`, keyed on the name there.
//!
//! Evidence: `tests/layer_loop_graphs.rs`, against libllama.

use super::facts::{ArchFacts, ScalingFacts, TopologyFacts};
use super::ModelDef;
use crate::rope_factors::{FactorTensors, RopeFactors};

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        rope_factors: RopeFactors::Applied(FactorTensors::Freqs, "nanbeige.cpp:57,113-124"),
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::NANBEIGE_SHAPES),
        ..ArchFacts::DEFAULT.topology
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["nanbeige"],
    source: "src/models/nanbeige.cpp",
    facts: FACTS,
    evidence: Some("tests/layer_loop_graphs.rs: fixtures against libllama's logits"),
};
