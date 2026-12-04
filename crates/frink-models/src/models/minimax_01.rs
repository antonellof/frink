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
//!
//! # Evidence notes: `minimax-01`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/minimax_01_graphs.rs: `minimax-01` (MiniMax-Text-01). The
//! lightning-attention block (`crate::lightning`) on the layers
//! `attention.recurrent_layers` / `full_attention_interval` name
//! (`minimax-01.cpp:11-17`), plain GQA with partial NEOX RoPE
//! elsewhere, a softmax MoE on every layer, and the pre-norm
//! residual topology (`crate::normed_residual`) its REQUIRED
//! `residual_scale` multiplies.

use super::facts::{ArchFacts, ScalingFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind};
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
    // `minimax-01` (MiniMax-Text-01, 456B-A45B) was NEW CODE in
    // `NEOX_ROPE_TRIAGED` and is audited now. Its recurrent mask is
    // the Qwen3.5 one -- the same two keys, read by
    // `crate::gdn::recurrent_layers`, with the interval defaulting
    // to 8 instead of 4 -- and the BLOCK those layers run is
    // lightning attention (`crate::lightning`, `AttnShape::
    // Lightning`), whose state is one `head_dim x head_dim` KV per
    // head. Two things the tensor shapes do not show, both from
    // `minimax-01.cpp:303-309`: the fused `attn_qkv` runs through
    // SiLU BEFORE it is split, and it is HEAD-major (`[q|k|v]` per
    // head) rather than three blocks. And the residual topology is
    // its own (`crate::normed_residual`): each sublayer's pre-norm
    // output, times a REQUIRED `residual_scale`, REPLACES the
    // stream its branch joins, so the layer input is discarded.
    // `tests/minimax_01_graphs.rs`.
    profile: ArchProfile::gqa_neox("minimax-01")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid),
    facts: FACTS,
    evidence: Some("tests/minimax_01_graphs.rs: fixtures against libllama's logits"),
};
