//! `deci` (DeciLM, Llama-3.x-Nemotron NAS): `src/models/deci.cpp` at
//! the pinned commit.
//!
//! - **Per-layer shapes** (`:30-34` loader, `:103-105` graph), with
//!   `n_head == 0` an attention-free layer, `n_head_kv == 0` a wo-only
//!   layer and `n_ff == 0` an FFN-free layer
//!   ([`crate::layer_shapes::DECI_SHAPES`]).
//! - **Optional projection biases**: `attn_output.bias` (`:49`) and the
//!   three dense FFN biases (`:70-72`), all `TENSOR_NOT_REQUIRED`.
//! - **RoPE factors by scaling type** (`:55-61,122,128,131`): the
//!   LongRoPE pair under `longrope`, else `rope_freqs.weight`.
//!
//! Evidence: `tests/per_layer_shape_graphs.rs`, against libllama.
//!
//! # Evidence notes: `deci`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/per_layer_shape_graphs.rs: the PER-LAYER-SHAPE pair, two
//! rows on one seam (`crate::layer_shapes`). llama.cpp reads
//! `head_count`, `head_count_kv` and `feed_forward_length` as
//! scalar-or-array for every architecture and hands most graphs
//! layer 0; these two index the arrays in both their tensor loader
//! and their graph, and frink carried all three as scalars. The
//! scan that sized the seam is recorded in
//! `layer_shapes::PER_LAYER_SHAPE_ARCHS`.
//!
//! `deci` (deci.cpp:30-34 loader, :103-105 graph): all three per
//! layer AND a three-way branch on them -- `n_head == 0` passes the
//! residual through with no norm (:107-109), `n_head_kv == 0` runs
//! `attn_norm` then `wo` alone (:115-118), `n_ff == 0` skips the FFN
//! (:147-149). `AttnShape::{Gqa, Linear, Absent}` and
//! `LayerShape::ffn_dim` are those, and the fixture has one layer of
//! each kind. A second fixture is the DeciLM-7B shape
//! (conversion/deci.py:114-118: `head_count_kv` alone as an array).
//! The FFN-free layer WITH attention is refused: `:147-149`
//! `continue`s before the residual add, and scaling that layer's
//! attention weights by 3 leaves libllama's logits byte-identical
//! (measured), so the branch is dead in the reference graph and
//! frink will not pin it. NORM RoPE (llama-model.cpp:2576).

use super::facts::{ArchFacts, ScalingFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::proj_bias::Presence;
use crate::rope_factors::{FactorTensors, RopeFactors};

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        rope_factors: RopeFactors::Applied(
            FactorTensors::ByScalingType,
            "deci.cpp:55-61,122,128,131",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::DECI_SHAPES),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        attn_out_bias: Some(Presence::Optional),
        ffn_bias: Some((Presence::Optional, true)),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["deci"],
    source: "src/models/deci.cpp",
    // `deci` was NEW CODE in `NORM_ROPE_TRIAGED` on per-layer
    // shapes, which `crate::layer_shapes` implements
    // (`tests/per_layer_shape_graphs.rs`). NORM RoPE: LLM_ARCH_DECI
    // is in the consecutive-pairs group (llama-model.cpp:2576).
    profile: ArchProfile::gqa_norm("deci"),
    facts: FACTS,
    evidence: Some("tests/per_layer_shape_graphs.rs: fixtures against libllama's logits"),
};
