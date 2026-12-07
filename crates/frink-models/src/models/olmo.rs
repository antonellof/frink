//! `olmo` (OLMo-1): `src/models/olmo.cpp` at the pinned commit.
//!
//! Llama's pre-norm body with two differences, both stated below:
//!
//! - **A non-parametric LayerNorm at every site**: subtract the mean,
//!   divide by the standard deviation, no learned weight and no bias.
//!   The tensor loader creates Q/K/V, `attn_output` and gate/up/down and
//!   NOT ONE norm tensor, and the graph is `build_norm(x, NULL, NULL,
//!   LLM_NORM, il)` at `:65` (pre-attention), `:104` (pre-FFN) and
//!   `:128` (final). It is pre-norm like `llama`, so this is the norm
//!   FUNCTION and not the residual wiring (`olmo2`'s post-norm-only
//!   topology is the other one). Every `build_norm` call in llama.cpp's
//!   graphs was scanned for a null weight: three pass one to `LLM_NORM`,
//!   and all three are here; `talkie.cpp`'s five go to `LLM_NORM_RMS`,
//!   a different function.
//! - **`attention.clamp_kqv`**, read OPTIONAL at `:5` and applied to Q,
//!   K and V inside the shared `build_qkv` (`crate::clamp_kqv`).
//!
//! Evidence: `tests/olmo_graphs.rs`, against libllama.
//!
//! # Evidence notes: `olmo`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/olmo_graphs.rs: OLMo-1, the THIRD norm shape and the reason
//! `crate::norm::NormOp` has three variants rather than two. It is
//! pre-norm like `llama` -- `olmo.cpp:65-67` before attention,
//! :104-106 before the FFN -- so it is NOT the post-norm-only
//! topology `olmo2` and `exaone4` share. What differs is the norm
//! FUNCTION: all three sites are
//! `build_norm(x, NULL, NULL, LLM_NORM, il)`, a non-parametric
//! LayerNorm, and `olmo.cpp:15-36` creates no norm tensor at all --
//! no `attn_norm`, no `ffn_norm`, no `output_norm`.
//!
//! Its lm_head is TIED with a fallback (:21-25) and its RoPE is NORM
//! (llama-model.cpp:2585). Its CLAMP -- `olmo.cpp:5` reads
//! `{arch}.attention.clamp_kqv`, `llama-graph.cpp:1611-1652` applies
//! it to Q, K and V inside `build_qkv`, and `conversion/olmo.py:23-25`
//! really writes it for OLMo-7B-Twin-2T and OLMo-1.7-7B -- was a
//! refusal by name and is implemented now (`crate::clamp_kqv`), with
//! the clamped fixture matched against libllama rather than refused:
//! `dbrx` below needed the same clamp as a REQUIRED key.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        clamp_kqv: Some(false),
        ..ArchFacts::DEFAULT.scaling
    },
    tensors: TensorFacts {
        norm_sites: NormSites {
            function: NormFunction::LayerNormNoParams,
            ..NormSites::GENERIC
        },
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["olmo"],
    source: "src/models/olmo.cpp",
    // OLMo-1 was NEW CODE in `NORM_ROPE_TRIAGED` on its
    // non-parametric LayerNorm, which `crate::norm::NormOp` now
    // implements (`tests/olmo_graphs.rs`). NORM RoPE:
    // `llama_model_rope_type` puts LLM_ARCH_OLMO in the
    // consecutive-pairs group (llama-model.cpp:2585), which is also
    // why `conversion/olmo.py:33-36` permutes q_proj and k_proj the
    // way `LlamaModel` does. Its `olmo.attention.clamp_kqv` was
    // refused by name and is applied now (`crate::clamp_kqv`),
    // since `dbrx` needed the same clamp.
    profile: ArchProfile::gqa_norm("olmo"),
    facts: FACTS,
    evidence: Some(
        "tests/olmo_graphs.rs: the non-parametric LayerNorm and the clamp, each against \
         libllama's logits",
    ),
};
