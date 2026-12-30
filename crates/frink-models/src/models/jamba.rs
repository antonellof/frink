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
//!   (`MoeFacts::dense_by_router_absence`, `crate::moe_interleave`).
//!
//! Evidence: `tests/mamba_graphs.rs`, against libllama.
//!
//! # Evidence notes: `jamba`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/mamba_graphs.rs: `jamba` (AI21 Jamba-v0.1 / 1.5): the
//! Mamba-1 block (`crate::mamba1`, `mamba-base.cpp:4-148`, with the
//! REQUIRED dt / B / C norms, `jamba.cpp:49,52-53`) where
//! `head_count_kv` is 0, attention with no RoPE elsewhere (`:98`),
//! dense or MoE per layer by the router's presence (`:89-101,152`;
//! softmax, `norm_w = false`, `:164`). `mamba` (Mamba-130M to 2.8B,
//! FalconMamba-7B: `ssm.dt_b_c_rms`, the weightless dt / B / C
//! norms) and `mamba2` (Mamba-Codestral-7B): every layer the block,
//! no attention, no FFN, head_dim 0 (`layer_shapes::pure_recurrent_block`).

use super::facts::{ArchFacts, HparamRules, MoeFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind};

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        no_topk_renormalize: true,
        dense_by_router_absence: Some("src/models/jamba.cpp:89-101,152"),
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
    // `jamba` (AI21 Jamba) left the hybrid group with `mamba` and `mamba2`
    // on 2026-09-14: Mamba-1 where `head_count_kv` is 0
    // (`ZeroKvLayer::Mamba1`), attention with NO RoPE elsewhere
    // (`jamba.cpp:98`; `rope_layers` answers `Never`, the NEOX layout is a
    // filler as `gpt2`'s), dense or MoE per layer by the router's presence
    // (`MoeFacts::dense_by_router_absence`). Audited on
    // tests/mamba_graphs.rs.
    profile: ArchProfile::gqa_neox("jamba")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid),
    facts: FACTS,
    evidence: Some("tests/mamba_graphs.rs: fixtures against libllama's logits"),
};
