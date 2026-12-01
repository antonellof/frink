//! `starcoder2` (StarCoder2 / Granite-Code): `src/models/starcoder2.cpp`
//! at the pinned commit.
//!
//! - **Biased LayerNorm at every norm site** (`:22-23,34-35,43-44`,
//!   applied at `:81-83,121-123,144-146`): weight and bias REQUIRED
//!   ([`NormFunction::LayerNormBias`]).
//! - **Ungated GELU FFN** (`:46-51,126-131`): `LLM_FFN_GELU` under
//!   `LLM_FFN_SEQ` with no gate projection.
//! - **REQUIRED projection biases**: `attn_output.bias` (`:41`),
//!   `ffn_down.bias` (`:50`), and `ffn_up.bias` (`:51`), all created
//!   with flag `0`.
//!
//! Evidence: `tests/proj_bias_graphs.rs`, against libllama.

use super::facts::{ArchFacts, FfnFacts, TensorFacts};
use super::ModelDef;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::proj_bias::Presence;

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        gelu_ungated: true,
        ..ArchFacts::DEFAULT.ffn
    },
    tensors: TensorFacts {
        norm_sites: NormSites {
            function: NormFunction::LayerNormBias,
            ..NormSites::GENERIC
        },
        attn_out_bias: Some(Presence::Required),
        ffn_bias: Some((Presence::Required, false)),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["starcoder2"],
    source: "src/models/starcoder2.cpp",
    facts: FACTS,
    evidence: Some(
        "tests/proj_bias_graphs.rs: biased LayerNorm, ungated GELU and required projection bias \
         fixture against libllama's logits",
    ),
};
