//! `stablelm` (StableLM-2, StableLM-Zephyr): `src/models/stablelm.cpp`
//! at the pinned commit.
//!
//! - **A LayerNorm with weight and bias** at every site
//!   ([`NormFunction::LayerNormBias`]).
//! - **A parallel residual where `ffn_norm` is absent** (`:38-39`
//!   optional, `:129-138,147`): attention and FFN read the same
//!   `attn_norm(x)` ([`crate::parallel_residual::STABLELM`]).
//! - **The per-head Q/K LayerNorm** (`:34-35,84-97`, OPTIONAL), which
//!   frink refuses by name when present (`crate::qk_layer_norm`).
//!
//! Evidence: `tests/stablelm_graphs.rs` and
//! `tests/parallel_residual_graphs.rs`, against libllama.
//!
//! # Evidence notes: `stablelm`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/stablelm_graphs.rs: `stablelm` (StableLM-2-1.6B, StableLM-3B-
//! 4E1T), the sixth row of the old group, on the same
//! `NormOp::LayerNormBias` with the OPTIONAL `ffn_norm.bias`
//! (`stablelm.cpp:39`) required beside its weight, Q/K/V biases
//! through `create_tensor_qkv`, partial NEOX RoPE, SwiGLU. Two shapes
//! behind the same string are refused by name: a layer with no
//! `ffn_norm` is the PARALLEL residual (`:129-138`,
//! `crate::parallel_residual`) and a layer with `attn_q_norm` applies
//! a per-head LAYERNORM (`:34-35,84-97`, `crate::qk_layer_norm`);
//! StableLM-2-12B has both. `use_parallel_residual` is read by
//! nothing in the graph and ignored here as there (measured).

use super::facts::{ArchFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;

pub const FACTS: ArchFacts = ArchFacts {
    topology: TopologyFacts {
        parallel_residual: Some(&crate::parallel_residual::STABLELM),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("stablelm.cpp:22"),
        norm_sites: NormSites {
            function: NormFunction::LayerNormBias,
            ..NormSites::GENERIC
        },
        per_head_layer_norm_qk: Some("src/models/stablelm.cpp:34-35,84-97"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["stablelm"],
    source: "src/models/stablelm.cpp",
    // `stablelm` was DedicatedOnly on its REQUIRED LayerNorm biases;
    // audited now for the sequential shape, its parallel residual
    // (`crate::parallel_residual`) and per-head LayerNorm QK norm
    // (`crate::qk_layer_norm`) refused by name from fixtures libllama
    // runs (tests/stablelm_graphs.rs). NEOX RoPE: llama-model.cpp:2624.
    profile: ArchProfile::gqa_neox("stablelm"),
    facts: FACTS,
    evidence: Some("tests/stablelm_graphs.rs: fixtures against libllama's logits"),
};
