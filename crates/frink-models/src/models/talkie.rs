//! `talkie`: `src/models/talkie.cpp` at the pinned commit.
//!
//! Llama's body with four things no other graph has together:
//!
//! - **Weightless norms** (`:50,68,90,110,137`): every `build_norm` is
//!   `(x, nullptr, nullptr, LLM_NORM_RMS)`, so no site loads a norm
//!   tensor ([`NormFunction::RmsNoParams`]).
//! - **A per-head scalar Q gain** (`:26`, `attn_q_norm` is `{1, n_head}`)
//!   applied after RoPE, with a weightless per-head K norm beside it
//!   (`:82-91`, no `attn_k_norm` tensor). Decided by architecture
//!   because the weight's length is ambiguous with `head_dim`.
//! - **The embedding skip stream** (`:50-52,123-126`): the embeddings
//!   are normed before layer 0 and added into every layer's output
//!   times `blk.N.layer_output_scale.weight` (`crate::skip_stream`).
//! - **A REQUIRED `logit_scale`, multiplied onto the logits**
//!   (`:5,141`, [`MultiplierSupport::TALKIE`], the `grok` use).
//!
//! The converter also writes two `{1}` projection gains
//! (`conversion/talkie.py:26-31`), served by `crate::weight_scales`.
//!
//! Evidence: `tests/skip_stream_graphs.rs`, two fixtures against
//! libllama.
//!
//! # Evidence notes: `talkie`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/skip_stream_graphs.rs: `talkie`, NEW CODE on FOUR things,
//! each one graph of 155 (measured). No norm weights: every
//! `build_norm` is `(x, nullptr, nullptr, LLM_NORM_RMS)` (`talkie.cpp:
//! 50,68,90,110,137`) -- `NormOp::RmsNoParams`, the RMS twin of
//! OLMo-1's `LayerNormNoParams`, through the same `NormFunction`
//! table, so no site loads a tensor the file does not have. A
//! per-head SCALAR Q gain (`attn_q_norm` is `{1, n_head}`, `:26`)
//! applied AFTER RoPE with a weightless per-head K norm beside it
//! (`:82-91`) -- `QkNormStyle::PerHeadScalar`, decided by
//! architecture because the weight's length is ambiguous with
//! `head_dim`. The embedding skip stream: the embeddings normed
//! before layer 0 (`:50`) and added into every layer's output times
//! `layer_output_scale` (`:123-126`) -- `crate::skip_stream`, one
//! `bool` for both halves, the norm at the ONE embedding site and the
//! add at the end of BOTH FFN bodies. And the two `{1}` companions
//! its converter writes (`conversion/talkie.py:26-31`),
//! `attn_output.scale` / `ffn_down.scale`, multiplied onto `wo` and
//! `down` as `build_lora_mm` multiplies them -- `AttnWeights::o_scale`
//! / `MoeWeights::down_scale`, the two `crate::weight_scales` serves
//! for any architecture, the rest still refused. `logit_scale`
//! REQUIRED and multiplied (`:5,141`; `MultiplierSupport::TALKIE`, the
//! `grok` use). Every fused Metal launch refuses the model. Two
//! fixtures: the converter's shape with the gains, and the same file
//! without them, whose golden differs.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::scalar_multipliers::MultiplierSupport;

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::TALKIE,
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        skip_stream: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("talkie.cpp:17"),
        norm_sites: NormSites {
            function: NormFunction::RmsNoParams,
            ..NormSites::GENERIC
        },
        per_head_scalar_qk_gain: true,
        qk_norm_after_rope: true,
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["talkie"],
    source: "src/models/talkie.cpp",
    // Was NEW CODE in `NEOX_ROPE_TRIAGED` on its weightless norms,
    // per-head scalar Q gain, skip stream and projection gains,
    // audited now (`crate::skip_stream`,
    // `tests/skip_stream_graphs.rs`). NEOX RoPE:
    // llama-model.cpp:2681.
    profile: ArchProfile::gqa_neox("talkie"),
    facts: FACTS,
    evidence: Some(
        "tests/skip_stream_graphs.rs: two fixtures (with and without the converter's gains) \
         against libllama's logits",
    ),
};
