//! `codeshell` (CodeShell): `src/models/codeshell.cpp` at the pinned
//! commit.
//!
//! - **Biased LayerNorm at every norm site** (`:23-24,30-31,38-39`,
//!   applied at `:72-75,115-118,139-142`): weight and bias REQUIRED
//!   ([`NormFunction::LayerNormBias`]).
//! - **Ungated GELU FFN** (`:41-45,121-126`): `LLM_FFN_GELU` under
//!   `LLM_FFN_SEQ` with no gate projection.
//! - **REQUIRED projection biases**: `attn_output.bias` (`:36`),
//!   `ffn_down.bias` (`:42`), and `ffn_up.bias` (`:45`), all created
//!   with flag `0`.
//! - **Reverse-tied LM head** (`OutputHead::ReverseTied`): `:25`
//!   requires `output.weight` and `:15-20` tie `token_embd.weight` from
//!   `output.weight` when `token_embd.weight` is absent.
//!
//! Evidence: `tests/proj_bias_graphs.rs`, against libllama, including
//! `codeshell_notokenembd_tiny` and `codeshell_nooutput_tiny`.
//!
//! # Evidence notes: `codeshell`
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
use crate::required_tensors::OutputHead;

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
        output_head: OutputHead::ReverseTied {
            head: "codeshell.cpp:25",
            embedding: "codeshell.cpp:15-20",
        },
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["codeshell"],
    source: "src/models/codeshell.cpp",
    profile: ArchProfile::gqa_neox("codeshell"),
    facts: FACTS,
    evidence: Some(
        "tests/proj_bias_graphs.rs: biased LayerNorm, ungated GELU and required projection bias \
         fixture against libllama's logits",
    ),
};
