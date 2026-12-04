//! `granitehybrid` (Granite-4.0-H Micro / Tiny / Small):
//! `src/models/granite-hybrid.cpp` at the pinned commit, and
//! `granite-hybrid`, frink's alias for the same graph.
//!
//! - **Granite's four multipliers**, all OPTIONAL (`:5-8`)
//!   ([`MultiplierSupport::GRANITE`]).
//! - **RoPE gated on `rope.scaling.finetuned`** (`:16-20`): a file
//!   declaring `false`, as every real export does, rotates nothing.
//! - **Per-layer shapes**: `head_count_kv == 0` marks a Mamba-2 layer,
//!   attention elsewhere ([`crate::layer_shapes::GRANITEHYBRID_SHAPES`]).
//! - **Optional projection biases**: `attn_output.bias` (`:99`) and the
//!   three dense FFN biases (`:124-126`).
//! - **`rope_freqs.weight` applied** (`:106,120`).
//!
//! The alias differs only in its reach note, so it is [`ALIAS_DEF`],
//! built from [`FACTS`] with that one field replaced.
//!
//! Evidence: `tests/granite_hybrid_graphs.rs`, against libllama.
//!
//! # Evidence notes: `granitehybrid`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/granite_hybrid_graphs.rs: `granitehybrid` (Granite-4.0-H
//! Micro / Tiny / Small) and its frink alias. `granite.cpp`'s four
//! multipliers and optional biases with a MAMBA-2 block on the
//! zero-KV layers (`granite-hybrid.cpp:17-19,163`; `crate::mamba2`,
//! `AttnShape::Mamba2`, the state as `RecurrentState` beside the
//! layer's cache), dense or MoE with the shared expert, and
//! `rope.scaling.finetuned = false` (every real export) rotating
//! nothing. Three fixtures: NoPE dense, rotated dense (Bamba's
//! shape), NoPE MoE with the shared expert.
//!
//! # Evidence notes: `granite-hybrid`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! Listed with `granitehybrid` under the same evidence (`crate::models::granite_hybrid`).

use super::facts::{ArchFacts, ScalingFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind};
use crate::proj_bias::Presence;
use crate::rope_factors::{FactorTensors, RopeFactors};
use crate::scalar_multipliers::MultiplierSupport;

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::GRANITE,
        rope_factors: RopeFactors::Applied(
            FactorTensors::Freqs,
            "granite-hybrid.cpp:106,120,211-215",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::GRANITEHYBRID_SHAPES),
        rope_gated_on_finetuned: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        attn_out_bias: Some(Presence::Optional),
        ffn_bias: Some((Presence::Optional, true)),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

const EVIDENCE: Option<&str> = Some(
    "tests/granite_hybrid_graphs.rs: NoPE dense, rotated dense and NoPE MoE fixtures against \
     libllama's logits",
);

pub const DEF: ModelDef = ModelDef {
    names: &["granitehybrid"],
    source: "src/models/granite-hybrid.cpp",
    // Granite 4.0 (`granitehybrid`; `granite-hybrid` is the frink
    // alias every Granite row carries). `granite-hybrid.cpp` is the
    // Granite graph with a Mamba-2 block where `head_count_kv` is 0
    // (`crate::mamba2`, `AttnShape::Mamba2`), and its converter
    // writes `rope.scaling.finetuned = false` for every export with
    // a Mamba layer, so the attention layers rotate NOTHING
    // (`crate::rope_finetuned`, `RopeLayers::Never`). Audited on
    // tests/granite_hybrid_graphs.rs.
    profile: ArchProfile::gqa_norm("granitehybrid")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid),
    facts: FACTS,
    evidence: EVIDENCE,
};

/// `granite-hybrid`: [`FACTS`] with the alias's reach note.
pub const ALIAS_DEF: ModelDef = ModelDef {
    names: &["granite-hybrid"],
    // Granite 4.0 (`granitehybrid`; `granite-hybrid` is the frink
    // alias every Granite row carries). `granite-hybrid.cpp` is the
    // Granite graph with a Mamba-2 block where `head_count_kv` is 0
    // (`crate::mamba2`, `AttnShape::Mamba2`), and its converter
    // writes `rope.scaling.finetuned = false` for every export with
    // a Mamba layer, so the attention layers rotate NOTHING
    // (`crate::rope_finetuned`, `RopeLayers::Never`). Audited on
    // tests/granite_hybrid_graphs.rs.
    profile: ArchProfile::gqa_norm("granite-hybrid")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid),
    facts: ArchFacts {
        topology: TopologyFacts {
            per_layer_shapes: Some(crate::layer_shapes::GRANITE_HYBRID_ALIAS_SHAPES),
            ..FACTS.topology
        },
        ..FACTS
    },
    ..DEF
};
