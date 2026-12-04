//! `minimax-01` (MiniMax-Text-01): `src/models/minimax-01.cpp` at the
//! pinned commit.
//!
//! - **A REQUIRED residual scale** (`:6`) applied to the normed input
//!   that each branch's residual carries (`:249,416-420`,
//!   [`MultiplierSupport::MINIMAX_01`], `crate::normed_residual`).
//! - The lightning-attention layers (`crate::lightning`) and the rest
//!   of the graph are read from the file and the catalog row.
//!
//! Evidence: `tests/minimax_01_graphs.rs`, against libllama.

use super::facts::{ArchFacts, ScalingFacts};
use super::ModelDef;
use crate::scalar_multipliers::MultiplierSupport;

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::MINIMAX_01,
        ..ArchFacts::DEFAULT.scaling
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["minimax-01"],
    source: "src/models/minimax-01.cpp",
    facts: FACTS,
    evidence: Some("tests/minimax_01_graphs.rs: fixtures against libllama's logits"),
};
