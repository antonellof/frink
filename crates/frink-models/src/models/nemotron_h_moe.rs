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
//!
//! # Evidence notes: `nemotron_h_moe`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/nemotron_h_graphs.rs: `nemotron_h_moe` (Nemotron-3 Nano
//! 30B-A3B). The same layers with the FFN layer a sigmoid MoE
//! (`nemotron-h.cpp:206-231`: the gating function a LITERAL, the
//! router bias REQUIRED, `expert_weights_norm` / `_scale` from the
//! file) of UNGATED ReLU-squared experts, plus an ungated
//! ReLU-squared shared expert; the gate is aliased to `up` on both
//! as the dense ungated FFN's is. `moe_latent_size` (Nemotron-3
//! Super) is refused by name.

use super::facts::{ArchFacts, MoeFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind};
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
    // Nemotron-H (`nemotron_h`: Nemotron-H 8B / 47B / 56B, Nemotron-3
    // Nano dense). One block per layer -- Mamba-2, attention or an
    // ungated ReLU-squared FFN -- under ONE `attn_norm` and one
    // residual add (`nemotron-h.cpp:143-158`; `layer_shapes::
    // BLOCK_WITHOUT_FFN_KEEPS_ITS_OUTPUT`, `ZeroKvLayer::
    // Mamba2UnlessFfn`, `crate::models::nemotron_h`). Its
    // attention never calls `ggml_rope_ext` (`:181-193`): the NEOX
    // group entry (llama-model.cpp:2671) is a filler and
    // `rope_layers` answers `Never`. Audited on
    // tests/nemotron_h_graphs.rs. `nemotron_h_moe` (Nemotron-3 Nano
    // 30B-A3B) is the same graph with a sigmoid MoE of UNGATED
    // ReLU-squared experts and an ungated shared expert on the FFN
    // layers (`:206-231`); its latent variant (`moe_latent_size`,
    // Nemotron-3 Super) is refused by name
    // (`unsupported_feature_keys`).
    profile: ArchProfile::gqa_neox("nemotron_h_moe")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid),
    facts: FACTS,
    evidence: Some("tests/nemotron_h_graphs.rs: MoE fixtures against libllama's logits"),
};
