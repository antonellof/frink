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
//!
//! # Evidence notes: `exaone`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `exaone` (exaone.cpp:3-10,12-40,65-121): EXAONE 3.x, NEOX RoPE,
//! tied lm_head. NOT `exaone4` (no pre-norms) and NOT `exaone-moe`
//! (no RoPE on the full-attention layers); both stay refusing.

use super::facts::{ArchFacts, ScalingFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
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
    // Was FIXTURE-AWAY and now has the fixture
    // (`tests/fixture_away_graphs.rs`). EXAONE 3.x only: `exaone4` and
    // `exaone-moe` are different graphs with their own definitions.
    profile: ArchProfile::gqa_neox("exaone"),
    facts: FACTS,
    evidence: Some("tests/fixture_away_graphs.rs: fixture against libllama's logits"),
};
