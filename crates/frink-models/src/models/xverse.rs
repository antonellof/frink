//! `xverse` (XVERSE): `src/models/xverse.cpp` at the pinned commit.
//!
//! - **REQUIRED `output.weight`** (`:20`, flag `0`).
//! - Everything else (`:3-12,22-34,41-125`) is the plain pre-norm llama
//!   graph: RMSNorm, NORM RoPE, `1/sqrt(head_dim)`, SwiGLU, no biases,
//!   no post-norms, no QK-norm, no window.
//!
//! Evidence: `tests/fixture_away_graphs.rs`, against libllama.
//!
//! # Evidence notes: `xverse`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `xverse` (xverse.cpp:3-12,14-35,59-121): the same, with no biases.

use super::facts::{ArchFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::required_tensors::OutputHead;

pub const FACTS: ArchFacts = ArchFacts {
    tensors: TensorFacts {
        output_head: OutputHead::Required("xverse.cpp:20"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["xverse"],
    source: "src/models/xverse.cpp",
    // Was FIXTURE-AWAY in `NORM_ROPE_TRIAGED` and now has the fixture:
    // `tests/fixture_away_graphs.rs`, same evidence standard.
    profile: ArchProfile::gqa_norm("xverse"),
    facts: FACTS,
    evidence: Some("tests/fixture_away_graphs.rs: fixture against libllama's logits"),
};
