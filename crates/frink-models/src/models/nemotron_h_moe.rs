//! `nemotron_h_moe` (Nemotron-3 Nano 30B-A3B): `src/models/nemotron-h-moe.cpp`
//! at the pinned commit, which holds only its MTP head; the hparams,
//! tensors and graph are `nemotron_h`'s (`models.h:1890-1894`).
//!
//! [`crate::models::nemotron_h`]'s facts, with:
//!
//! - **A SIGMOID gating literal** and `expert_weights_norm` /
//!   `expert_weights_scale` read from the file.
//! - **NextN blocks inside `block_count`**, skipped as llama.cpp skips
//!   them (`crate::mtp_blocks`).
//! - **No dense FFN biases**, and its own reach note
//!   ([`crate::layer_shapes::NEMOTRON_H_MOE_SHAPES`]).
//!
//! Evidence: `tests/nemotron_h_graphs.rs`, against libllama.

use super::facts::{ArchFacts, MoeFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use frink_moe::GatingFunction;

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        gating_literal: Some(GatingFunction::Sigmoid),
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        ..ArchFacts::DEFAULT.moe
    },
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::NEMOTRON_H_MOE_SHAPES),
        reads_nextn: true,
        ..super::nemotron_h::FACTS.topology
    },
    tensors: TensorFacts {
        ffn_bias: None,
        ..super::nemotron_h::FACTS.tensors
    },
    ..super::nemotron_h::FACTS
};

pub const DEF: ModelDef = ModelDef {
    names: &["nemotron_h_moe"],
    source: "src/models/nemotron-h-moe.cpp",
    facts: FACTS,
    evidence: Some("tests/nemotron_h_graphs.rs: MoE fixtures against libllama's logits"),
};
