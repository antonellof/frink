//! `openelm` (OpenELM): `src/models/openelm.cpp` at the pinned commit.
//!
//! - **Per-layer shapes** (`:26-28` loader, `:67-69` graph): heads, KV
//!   heads and FFN width per layer
//!   ([`crate::layer_shapes::OPENELM_SHAPES`]).
//! - **One unbiased fused `attn_qkv` per layer** (`:34`), sized by that
//!   layer's heads (`crate::qkv_fused`).
//! - **The head is `token_embd` DUPLICATED** (`:22-23`), with no
//!   `output.weight` to fall back from.
//! - Per-head QK-norm before RoPE (`:35-36,97,102`) and NEOX RoPE come
//!   from the catalog row.
//!
//! Evidence: `tests/per_layer_shape_graphs.rs`, against libllama.
//!
//! # Evidence notes: `openelm`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `openelm` (openelm.cpp:26-28 loader, :67-69 graph): all three per
//! layer, one fused `wqkv` per layer sized `(2*n_head_kv(i) +
//! n_head(i)) * n_embd_head_k` (:34) -- `qkv_fused::FusedQkvRows::of`
//! takes the layer now -- per-head QK-norm before RoPE (:82-102),
//! NEOX RoPE (llama-model.cpp:2650), a tied lm_head with no fallback
//! (:22). The fixture's three layers share no KV width and no FFN
//! width. Its converter writes the arrays (conversion/openelm.py:
//! 57-59), which `layer_shapes::read_u64_per_layer` reads where
//! `GgufValue::as_u64` used to die on them.

use super::facts::{ArchFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::qkv_fused::QkvTensors;
use crate::required_tensors::OutputHead;

pub const FACTS: ArchFacts = ArchFacts {
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::OPENELM_SHAPES),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        qkv_tensors: QkvTensors::Fused(None),
        output_head: OutputHead::TiedOnly("openelm.cpp:23"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["openelm"],
    source: "src/models/openelm.cpp",
    // Was NEW CODE in `NEOX_ROPE_TRIAGED` on per-layer shapes,
    // audited now with `deci` on `crate::layer_shapes`
    // (`tests/per_layer_shape_graphs.rs`). NEOX RoPE:
    // llama-model.cpp:2650.
    profile: ArchProfile::gqa_neox("openelm"),
    facts: FACTS,
    evidence: Some("tests/per_layer_shape_graphs.rs: fixture against libllama's logits"),
};
