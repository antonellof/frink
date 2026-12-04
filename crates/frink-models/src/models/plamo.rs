//! `plamo` (PLaMo-13B): `src/models/plamo.cpp` at the pinned commit.
//!
//! Llama's body with a parallel residual on every layer
//! (`:59-64,97-98,111-112`): attention and FFN read the same
//! `attn_norm(x)` ([`crate::parallel_residual::PLAMO`]). No other row.
//!
//! Evidence: `tests/parallel_residual_graphs.rs`, against libllama.
//!
//! # Evidence notes: `plamo`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! Listed with `gptneox` under the same evidence (`crate::models::gptneox`).

use super::facts::{ArchFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;

pub const FACTS: ArchFacts = ArchFacts {
    topology: TopologyFacts {
        parallel_residual: Some(&crate::parallel_residual::PLAMO),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: super::facts::TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("plamo.cpp:19"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["plamo"],
    source: "src/models/plamo.cpp",
    profile: ArchProfile::gqa_neox("plamo"),
    facts: FACTS,
    evidence: Some("tests/parallel_residual_graphs.rs: a fixture against libllama's logits"),
};
