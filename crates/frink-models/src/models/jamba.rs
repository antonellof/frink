//! `jamba` (AI21 Jamba-v0.1 / 1.5): `src/models/jamba.cpp` at the pinned
//! commit.
//!
//! - **Per-layer shapes**: `head_count_kv == 0` marks a Mamba-1 layer,
//!   attention elsewhere ([`crate::layer_shapes::JAMBA_SHAPES`],
//!   `crate::mamba1`).
//! - **No RoPE** on the attention layers ([`crate::rope_layers::never`]).
//! - **Top-k weights are not renormalised**: `build_moe_ffn` gets
//!   `norm_w = false` (`:170`) and the converter writes no
//!   `expert_weights_norm`.
//! - Dense or MoE per layer by the router's presence
//!   (`crate::moe_interleave`, keyed on the name there).
//!
//! Evidence: `tests/mamba_graphs.rs`, against libllama.

use super::facts::{ArchFacts, HparamRules, MoeFacts, TopologyFacts};
use super::ModelDef;

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        no_topk_renormalize: true,
        ..ArchFacts::DEFAULT.moe
    },
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::JAMBA_SHAPES),
        ..ArchFacts::DEFAULT.topology
    },
    rules: HparamRules {
        rope_layers: crate::rope_layers::never,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["jamba"],
    source: "src/models/jamba.cpp",
    facts: FACTS,
    evidence: Some("tests/mamba_graphs.rs: fixtures against libllama's logits"),
};
