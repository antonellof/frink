//! `jais2` (Jais-2): `src/models/jais2.cpp` at the pinned commit.
//!
//! - **Biased LayerNorm at every norm site** (`:19-20,29-30,37-38`,
//!   applied at `:75-78,117-120,140-143`): weight and bias REQUIRED
//!   ([`NormFunction::LayerNormBias`]).
//! - **Ungated ReLU-squared FFN** (`:41-44,125-130`): `LLM_FFN_RELU_SQR`
//!   under `LLM_FFN_SEQ` with no gate projection.
//! - **REQUIRED projection biases**: `attn_output.bias` (`:35`),
//!   `ffn_up.bias` (`:42`), and `ffn_down.bias` (`:44`), all created
//!   with flag `0`.
//!
//! Evidence: `tests/proj_bias_graphs.rs`, against libllama.
//!
//! # Evidence notes: `jais2`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! Listed with `starcoder2` under the same evidence (`crate::models::starcoder2`).

use super::facts::{ArchFacts, FfnFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::proj_bias::Presence;

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        relu_sqr: true,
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
    names: &["jais2"],
    source: "src/models/jais2.cpp",
    profile: ArchProfile::gqa_neox("jais2"),
    facts: FACTS,
    evidence: Some(
        "tests/proj_bias_graphs.rs: biased LayerNorm, ungated ReLU^2 and required projection bias \
         fixture against libllama's logits",
    ),
};
