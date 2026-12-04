//! `lfm2moe` (LFM2-8B-A1B, LFM2-24B-A2B): `src/models/lfm2moe.cpp` at
//! the pinned commit.
//!
//! [`crate::models::lfm2`]'s facts, with the MoE graph's reach note
//! ([`crate::layer_shapes::LFM2MOE_SHAPES`]): the same short-convolution
//! layers and the same `token_embd_norm` output norm (`:28`). The MoE
//! FFN is read from the file.
//!
//! Evidence: `tests/lfm2_graphs.rs`, against libllama.
//!
//! # Evidence notes: `lfm2moe`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/lfm2_graphs.rs: `lfm2moe` (LFM2-8B-A1B, LFM2-24B-A2B) is
//! `lfm2`'s graph (`models.h:1899`) with `leading_dense_block_count`
//! dense layers and a sigmoid MoE on the rest, `exp_probs_b` REQUIRED
//! (`lfm2moe.cpp:8,38-47`), `norm_w = true` (lfm2.cpp:118); the
//! gating function comes from the key, which the converter writes
//! as SIGMOID (`conversion/lfm2.py:109`). `expert_weights_scale` is
//! read by nothing in its hparams (the fixture declares 2.5 and the
//! golden is unscaled).

use super::facts::{ArchFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind, QkNormStyle};

pub const FACTS: ArchFacts = ArchFacts {
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::LFM2MOE_SHAPES),
        ..super::lfm2::FACTS.topology
    },
    ..super::lfm2::FACTS
};

pub const DEF: ModelDef = ModelDef {
    names: &["lfm2moe"],
    source: "src/models/lfm2moe.cpp",
    // `lfm2` left the hybrid group on 2026-09-14: its recurrent
    // block is a short convolution at the attention site
    // (`crate::shortconv`), served on the generic path with a
    // per-head QK norm (`lfm2.cpp:74-75`) and NEOX RoPE
    // (llama-model.cpp:2666). `lfm2moe` shares its graph
    // (`models.h:1899`) and followed on the same seam.
    // `lfm3` (2026-10-28) is the same layer stack (`llm_build_lfm_
    // base`) with a per-head QK RMS norm (`lfm3.cpp:70-71`) and NEOX
    // RoPE (`llama_model_rope_type` puts LLM_ARCH_LFM3 in the NEOX
    // group, `tests/rope_layout.rs`).
    profile: ArchProfile::gqa_neox("lfm2moe")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some("tests/lfm2_graphs.rs: MoE fixture against libllama's logits"),
};
