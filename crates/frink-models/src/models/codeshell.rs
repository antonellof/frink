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
//! - Note (not changed by this refactor): `:15-20` ties `token_embd`
//!   from `output.weight` when `token_embd.weight` is absent (reverse
//!   tying) while `:25` requires `output.weight`; frink requires
//!   `token_embd.weight` and allows tied `output.weight`.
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
    names: &["codeshell"],
    source: "src/models/codeshell.cpp",
    facts: FACTS,
    evidence: Some(
        "tests/proj_bias_graphs.rs: biased LayerNorm, ungated GELU and required projection bias \
         fixture against libllama's logits",
    ),
};
