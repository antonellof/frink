//! `orion` (Orion-14B): `src/models/orion.cpp` at the pinned commit.
//!
//! - **Biased LayerNorm at every norm site** (`:17-18,24-25,30-31`,
//!   applied at `:65-67,104-106,127-129`): weight and bias REQUIRED
//!   ([`NormFunction::LayerNormBias`]).
//! - **REQUIRED `output.weight`** (`:19`, flag `0`).
//! - Everything else (`:73-138`) is plain pre-norm GQA with NEOX RoPE,
//!   SwiGLU, and no projection biases (`:93` passes `NULL` for `wo_b`).
//!
//! Evidence: `tests/biased_layer_norm_graphs.rs`, against libllama.
//!
//! # Evidence notes: `orion`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/biased_layer_norm_graphs.rs: the two rows of the old
//! "LayerNorm-with-bias group" that needed only the norm
//! (`uses_biased_layer_norm`, `NormOp::LayerNormBias`). `orion`
//! (Orion-14B): a Llama whose every norm is `build_norm(x, w, b,
//! LLM_NORM)` (`orion.cpp:63-66,104-107,127-130`), NEOX RoPE with no
//! `rope.dimension_count` and no `rope.freq_base` in the file. `nemotron`
//! (Nemotron-4, Minitron): the same norm (`nemotron.cpp:71-74,111-114,
//! 136-139`), the ungated ReLU-squared FFN (`:118-123`), partial NEOX
//! RoPE, `rope.scaling.type` `none` or `linear`; its OPTIONAL
//! `attn_output.bias` / `ffn_up.bias` / `ffn_down.bias` (`:31,40-41`)
//! are refused as unread when a file carries them.

use super::facts::{ArchFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::required_tensors::OutputHead;

pub const FACTS: ArchFacts = ArchFacts {
    tensors: TensorFacts {
        norm_sites: NormSites {
            function: NormFunction::LayerNormBias,
            ..NormSites::GENERIC
        },
        output_head: OutputHead::Required("orion.cpp:19"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["orion"],
    source: "src/models/orion.cpp",
    // `orion` and `nemotron` were DedicatedOnly on their REQUIRED
    // LayerNorm biases; audited now on `NormOp::LayerNormBias`
    // (tests/biased_layer_norm_graphs.rs). NEOX RoPE:
    // llama-model.cpp:2653-2654.
    profile: ArchProfile::gqa_neox("orion"),
    facts: FACTS,
    evidence: Some(
        "tests/biased_layer_norm_graphs.rs: biased LayerNorm and SwiGLU fixture against \
         libllama's logits",
    ),
};
