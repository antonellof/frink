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
//!
//! # Evidence notes: `starcoder2`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/proj_bias_graphs.rs: the three rows of the old
//! "LayerNorm-with-bias group" whose other blocker was the projection
//! biases (`crate::proj_bias`: `attn_output.bias`, `ffn_up.bias`,
//! `ffn_down.bias`, all REQUIRED). `starcoder2` (StarCoder2-3B/7B/15B):
//! the biased LayerNorm, Q/K/V biases, an ungated GELU FFN
//! (`FfnActivation::GeluUngated`, `starcoder2.cpp:125-131`), NEOX RoPE.
//! `codeshell` (CodeShell-7B): the same shape with a partial rotary
//! (`codeshell.cpp:26,81-95`). `jais2` (Jais-2): the biased LayerNorm,
//! Q/K/V biases, the ungated ReLU-squared FFN (`jais2.cpp:130-136`),
//! NEOX RoPE, a tied lm_head when `output` is absent (`:16-19`).

use super::facts::{ArchFacts, FfnFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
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
    // The three whose LAST blocker was the projection biases
    // (`crate::proj_bias`, tests/proj_bias_graphs.rs). NEOX RoPE:
    // llama-model.cpp:2649 (starcoder2), :2652 (codeshell), :2662
    // (jais2).
    profile: ArchProfile::gqa_neox("starcoder2"),
    facts: FACTS,
    evidence: Some(
        "tests/proj_bias_graphs.rs: biased LayerNorm, ungated GELU and required projection bias \
         fixture against libllama's logits",
    ),
};
