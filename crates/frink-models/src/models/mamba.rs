//! `mamba` (Mamba-130M to 2.8B, FalconMamba-7B): `src/models/mamba.cpp`
//! at the pinned commit.
//!
//! - **Every layer is the Mamba-1 block and nothing else** (`:98-117`,
//!   `build_mamba_layer` under `attn_norm`): no attention, no FFN, the
//!   converter writes `head_count 0` and `feed_forward_length 0`
//!   ([`ZeroKvLayer::Mamba1`], `crate::mamba1`).
//! - **No RoPE**: there is no attention to rotate
//!   ([`crate::rope_layers::never`]).
//! - The weightless dt / B / C norms (`ssm.dt_b_c_rms`, FalconMamba) are
//!   read from the file.
//!
//! Evidence: `tests/mamba_graphs.rs`, against libllama.
//!
//! # Evidence notes: `mamba`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! Listed with `jamba` under the same evidence (`crate::models::jamba`).

use super::facts::{ArchFacts, HparamRules, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind};
use crate::layer_shapes::ZeroKvLayer;

pub const FACTS: ArchFacts = ArchFacts {
    topology: TopologyFacts {
        pure_recurrent_block: Some(ZeroKvLayer::Mamba1),
        ..ArchFacts::DEFAULT.topology
    },
    rules: HparamRules {
        rope_layers: crate::rope_layers::never,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["mamba"],
    source: "src/models/mamba.cpp",
    // `mamba` and `mamba2` (Mamba-130M to 2.8B, FalconMamba-7B;
    // Mamba-Codestral-7B) left the recurrent group on 2026-09-14: every
    // layer is the one block and no FFN
    // (`layer_shapes::pure_recurrent_block`), served by `crate::mamba1` /
    // `crate::mamba2` on the generic path with head_dim 0 and no attention
    // anywhere. Audited on tests/mamba_graphs.rs.
    profile: ArchProfile::gqa_neox("mamba")
        .with_family(DecoderFamily::Recurrent)
        .with_memory(MemoryKind::Recurrent),
    facts: FACTS,
    evidence: Some("tests/mamba_graphs.rs: fixtures against libllama's logits"),
};
