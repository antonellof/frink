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

use super::facts::{ArchFacts, ScalingFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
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
    facts: FACTS,
    evidence: Some("tests/per_layer_shape_graphs.rs: fixtures against libllama's logits"),
};
