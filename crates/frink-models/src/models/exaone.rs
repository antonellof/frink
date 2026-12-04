//! `exaone` (EXAONE 3.x): `src/models/exaone.cpp` at the pinned commit.
//! Not `exaone4` (post-norm only) and not `exaone-moe`.
//!
//! - **RoPE `rope_freqs.weight` applied** (`:35,75,81,84`), created
//!   OPTIONAL.
//! - Everything else (`:3-10,12-40,46-128`) is plain pre-norm RMSNorm
//!   GQA with NEOX RoPE, SwiGLU and an optional tied `output.weight`
//!   (`:19-24`).
//!
//! Evidence: `tests/fixture_away_graphs.rs`, against libllama.

use super::facts::{ArchFacts, ScalingFacts};
use super::ModelDef;
use crate::rope_factors::{FactorTensors, RopeFactors};

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        rope_factors: RopeFactors::Applied(FactorTensors::Freqs, "exaone.cpp:35,75,81,84"),
        ..ArchFacts::DEFAULT.scaling
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["exaone"],
    source: "src/models/exaone.cpp",
    facts: FACTS,
    evidence: Some("tests/fixture_away_graphs.rs: fixture against libllama's logits"),
};
