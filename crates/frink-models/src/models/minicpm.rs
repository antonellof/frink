//! `minicpm` (MiniCPM): `src/models/minicpm.cpp` at the pinned commit.
//! The graph object is Granite's verbatim (`models.h`, `using graph =
//! llama_model_granite::graph`).
//!
//! - **Multiplier DEFAULTS** (`:5-7`): embedding 12.0, residual
//!   `1.4/sqrt(n_layer)` and logit `256/n_embd`, before the file's
//!   OPTIONAL keys override them (`:12-14`); `attention.scale` is never
//!   read ([`MultiplierSupport::MINICPM`]).
//! - **Optional projection biases**: `attn_output.bias` (`:49`) and the
//!   three dense FFN biases (`:67-69`).
//! - **RoPE factors by scaling type** (`:53-59`, applied at
//!   `granite.cpp:217-225`).
//! - `rope_finetuned` is pinned true (`:17`), so Granite's RoPE switch
//!   is unreachable here.
//!
//! Evidence: `tests/minicpm_graphs.rs`, against libllama.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts};
use super::ModelDef;
use crate::proj_bias::Presence;
use crate::rope_factors::{FactorTensors, RopeFactors};
use crate::scalar_multipliers::MultiplierSupport;

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::MINICPM,
        rope_factors: RopeFactors::Applied(
            FactorTensors::ByScalingType,
            "minicpm.cpp:53-59; granite.cpp:217-225",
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
    names: &["minicpm"],
    source: "src/models/minicpm.cpp",
    facts: FACTS,
    evidence: Some(
        "tests/minicpm_graphs.rs: default and declared multiplier fixtures against libllama's \
         logits",
    ),
};
