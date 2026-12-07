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
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind, QkNormStyle};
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
    // PLaMo-2 (`plamo2`: PLaMo-2 1B / 2B / 8B). Its own SSM block
    // where the KV count is zero (`crate::plamo2_ssm`, `ZeroKvLayer::
    // Plamo2`), attention elsewhere with a fused `attn_qkv`, the
    // per-head QK RMSNorm with a DISTINCT row per head
    // (`QkNormStyle::PerHeadDistinct`, `plamo2.cpp:92-93,163,166`),
    // NEOX RoPE (llama-model.cpp:2640), post-attention and post-FFN
    // norms, the Phi-3 fused `ffn_up`. `kq_scale` is `1/sqrt(v_dim)`
    // (`:171`), which is `1/sqrt(head_dim)` on every export
    // (`conversion/plamo.py:99-100` write one width for both); a file
    // whose two widths differ is refused (`crate::kv_head_dims`).
    // Audited on tests/plamo2_graphs.rs.
    profile: ArchProfile::gqa_neox("plamo2")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid)
        .with_qk_norm(QkNormStyle::PerHeadDistinct),
    facts: FACTS,
    evidence: Some("tests/plamo2_graphs.rs: fixtures against libllama's logits"),
};
