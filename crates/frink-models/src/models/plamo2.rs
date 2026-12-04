//! `plamo2` (PLaMo-2 1B / 2B / 8B): `src/models/plamo2.cpp` at the
//! pinned commit.
//!
//! - **PLaMo-2's SSM block where `head_count_kv == 0`**, attention
//!   elsewhere ([`crate::layer_shapes::PLAMO2_SHAPES`],
//!   `crate::plamo2_ssm`).
//! - **One unbiased fused `attn_qkv`** (`:91`, `crate::qkv_fused`).
//! - **Per-head Q/K RMSNorm with one weight row per head**
//!   (`attn_q_norm` created `{n_embd_head_k, n_head}`,
//!   `capability::uses_per_head_distinct_qk_norm`).
//!
//! Evidence: `tests/plamo2_graphs.rs`, against libllama.
//!
//! # Evidence notes: `plamo2`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/plamo2_graphs.rs: `plamo2` (PLaMo-2 1B / 2B / 8B). PLaMo-2's
//! own SSM block (`crate::plamo2_ssm`: Mamba-1's dt / B / C path,
//! B-C-dt order, REQUIRED norms, feeding Mamba-2's per-head scan;
//! z / x interleaved per head) where the KV count is zero, attention
//! with the per-head QK RMSNorm with a distinct row per head
//! (`QkNormStyle::PerHeadDistinct`) elsewhere.

use super::facts::{ArchFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::qkv_fused::QkvTensors;

pub const FACTS: ArchFacts = ArchFacts {
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::PLAMO2_SHAPES),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        per_head_distinct_qk_norm: true,
        qkv_tensors: QkvTensors::Fused(None),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["plamo2"],
    source: "src/models/plamo2.cpp",
    facts: FACTS,
    evidence: Some("tests/plamo2_graphs.rs: fixtures against libllama's logits"),
};
