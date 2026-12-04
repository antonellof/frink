//! `mistral3` (Ministral 3, Mistral Small 3.x text): `src/models/mistral3.cpp`
//! at the pinned commit.
//!
//! - **RoPE factors by scaling type** (`:64-71`, applied at `:179-192`):
//!   the LongRoPE pair under `longrope`, else `rope_freqs.weight`.
//! - **Optional projection biases**: `attn_output.bias` and the three
//!   dense FFN biases, all `TENSOR_NOT_REQUIRED`.
//! - The per-position attention temperature (`crate::attn_temperature`)
//!   and the YaRN magnitude (`crate::yarn_magnitude`) read hparams
//!   beside the name and are keyed on it there.
//!
//! Evidence: `tests/attn_temperature_graphs.rs`, against libllama.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts};
use super::ModelDef;
use crate::proj_bias::Presence;
use crate::rope_factors::{FactorTensors, RopeFactors};

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        rope_factors: RopeFactors::Applied(
            FactorTensors::ByScalingType,
            "mistral3.cpp:65-71,179-192",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    tensors: TensorFacts {
        attn_out_bias: Some(Presence::Optional),
        ffn_bias: Some((Presence::Optional, true)),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["mistral3"],
    source: "src/models/mistral3.cpp",
    facts: FACTS,
    evidence: Some("tests/attn_temperature_graphs.rs: fixtures against libllama's logits"),
};
