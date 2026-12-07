//! `lfm2` (LFM2-350M / 700M / 1.2B / 2.6B): `src/models/lfm2.cpp` at the
//! pinned commit.
//!
//! - **Short-convolution layers where `head_count_kv == 0`** (`:15`,
//!   `is_recr`), attention elsewhere (`crate::shortconv`,
//!   [`crate::layer_shapes::LFM2_SHAPES`]).
//! - **The output norm is stored as `token_embd_norm`**
//!   (`LLM_TENSOR_OUTPUT_NORM_LFM2`, created at `:51`, applied after the
//!   last layer at `:246`); nothing norms the embeddings.
//! - Per-head QK-norm and NEOX RoPE come from the catalog row.
//!
//! Evidence: `tests/lfm2_graphs.rs`, against libllama.
//!
//! # Evidence notes: `lfm2`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/lfm2_graphs.rs: `lfm2` (LFM2-350M / 700M / 1.2B / 2.6B), the
//! first HYBRID row on the generic path. `lfm2.cpp:9-11` marks a
//! layer recurrent when `n_head_kv(il) == 0`, and `:192-208` is ONE
//! residual topology for both kinds: `attn_norm`, the short
//! convolution (`crate::shortconv`, `AttnShape::ShortConv`) or GQA,
//! the residual add, `ffn_norm`, SwiGLU. The attention layers have a
//! PER-HEAD RMS QK norm (`{n_embd_head_k}`, :74-75), NEOX RoPE
//! (llama-model.cpp:2666), a fused or split QKV; the final norm is
//! stored as `token_embd_norm` (`crate::models::lfm2`); `output`
//! tied when absent.
//! Four fixtures: split, the converter's fused `attn_qkv`, a separate
//! `output.weight`; the fourth declares a window and is REFUSED by
//! name (lfm2.cpp:24-29 windows the attention layers alone).

use super::facts::{ArchFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind, QkNormStyle};
use crate::norm_sites::{NormSites, StoredNorm};

pub const FACTS: ArchFacts = ArchFacts {
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::LFM2_SHAPES),
        shortconv: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        norm_sites: NormSites {
            output: Some(StoredNorm::required(&["token_embd_norm"])),
            ..NormSites::GENERIC
        },
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["lfm2"],
    source: "src/models/lfm2.cpp",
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
    profile: ArchProfile::gqa_neox("lfm2")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some("tests/lfm2_graphs.rs: fixtures against libllama's logits"),
};
