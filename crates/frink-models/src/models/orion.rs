//! `orion` (Orion-14B): `src/models/orion.cpp` at the pinned commit.
//!
//! - **Biased LayerNorm at every norm site** (`:17-18,24-25,30-31`,
//!   applied at `:65-67,104-106,127-129`): weight and bias REQUIRED
//!   ([`NormFunction::LayerNormBias`]).
//! - **REQUIRED `output.weight`** (`:19`, flag `0`).
//! - Everything else (`:73-138`) is plain pre-norm GQA with NEOX RoPE,
//!   SwiGLU, and no projection biases (`:93` passes `NULL` for `wo_b`).
//!
//! Evidence: `tests/biased_layer_norm_graphs.rs`, against libllama.

use super::facts::{ArchFacts, TensorFacts};
use super::ModelDef;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::required_tensors::OutputHead;

pub const FACTS: ArchFacts = ArchFacts {
    tensors: TensorFacts {
        norm_sites: NormSites {
            function: NormFunction::LayerNormBias,
            ..NormSites::GENERIC
        },
        output_head: OutputHead::Required("orion.cpp:19"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["orion"],
    source: "src/models/orion.cpp",
    facts: FACTS,
    evidence: Some(
        "tests/biased_layer_norm_graphs.rs: biased LayerNorm and SwiGLU fixture against \
         libllama's logits",
    ),
};
