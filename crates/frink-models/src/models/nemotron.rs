//! `nemotron` (Nemotron-4): `src/models/nemotron.cpp` at the pinned
//! commit.
//!
//! - **Biased LayerNorm at every norm site** (`:18-19,25-26,37-38`,
//!   applied at `:75-78,115-118,139-141`): weight and bias REQUIRED
//!   ([`NormFunction::LayerNormBias`]).
//! - **Ungated ReLU-squared FFN** (`:40-41,121-126`): `LLM_FFN_RELU_SQR`
//!   under `LLM_FFN_SEQ` with no gate projection.
//! - **Optional projection biases**: `attn_output.bias` (`:35`),
//!   `ffn_down.bias` (`:44`), and `ffn_up.bias` (`:45`), all created
//!   with `TENSOR_NOT_REQUIRED`.
//! - **REQUIRED `output.weight`** (`:20`, flag `0`).
//!
//! Evidence: `tests/biased_layer_norm_graphs.rs`, against libllama.
//!
//! # Evidence notes: `nemotron`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! Listed with `orion` under the same evidence (`crate::models::orion`).

use super::facts::{ArchFacts, FfnFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::proj_bias::Presence;
use crate::required_tensors::OutputHead;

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
        attn_out_bias: Some(Presence::Optional),
        ffn_bias: Some((Presence::Optional, false)),
        output_head: OutputHead::Required("nemotron.cpp:20"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["nemotron"],
    source: "src/models/nemotron.cpp",
    profile: ArchProfile::gqa_neox("nemotron"),
    facts: FACTS,
    evidence: Some(
        "tests/biased_layer_norm_graphs.rs: biased LayerNorm and ungated ReLU^2 fixture against \
         libllama's logits",
    ),
};
