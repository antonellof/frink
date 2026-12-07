//! `dbrx` (DBRX): `src/models/dbrx.cpp` at the pinned commit.
//!
//! - **A weighted LayerNorm** (`LLM_NORM` with a weight and no bias) at
//!   every site (`:71,112,142`).
//! - **The pre-FFN norm is stored as `attn_output_norm`.** `:34` creates
//!   `attn_out_norm` and no `ffn_norm`, and `:110-113` norm `ffn_inp`
//!   (the post-attention residual) with it: the slot `gpt-oss` keeps
//!   under the other name.
//! - **`attention.clamp_kqv` is REQUIRED** (`:5`, no default) and clamps
//!   Q, K and V inside the shared `build_qkv` (`crate::clamp_kqv`).
//! - Routed FFN with the SOFTMAX literal and `norm_w = true`
//!   (`:115-124`), the defaults.
//! - **A fused `attn_qkv` with no bias** (`:31`): a file carrying
//!   `attn_qkv.bias` does not load upstream, and stays unread here
//!   (`crate::qkv_fused::QkvTensors::Fused(None)`, #447); split weights
//!   are refused, as upstream refuses them (#461).
//!
//! Evidence: `tests/dbrx_graphs.rs`, against libllama.
//!
//! # Evidence notes: `dbrx`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/dbrx_graphs.rs: DBRX, NEW CODE on three blockers that each
//! extended a seam landed the day before. `dbrx.cpp:69-71`, `:110-112`
//! and `:140-142` norm with `LLM_NORM` and a weight but no bias, which
//! is `crate::norm::NormOp::LayerNorm` -- the variant the OLMo-1 work
//! deliberately left unwritten until a row called it; `dbrx.cpp:5`
//! reads `attention.clamp_kqv` as REQUIRED, which `crate::clamp_kqv`
//! applies after the bias through the ONE helper every host body
//! shares (`decoder/qkv_bias.rs`); and `dbrx.cpp:34,110-113` keep the
//! pre-FFN norm under `blk.N.attn_output_norm`, which
//! `crate::norm_sites` reads into the same slot `gpt-oss` keeps under
//! `post_attention_norm`. Fused `attn_qkv` (:31), NEOX RoPE
//! (llama-model.cpp:2617), SiLU MoE with softmax gating and top-k
//! renormalisation (:115-125), untied lm_head (:24).

use super::facts::{ArchFacts, ScalingFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::norm::NormFunction;
use crate::norm_sites::{NormSites, StoredNorm};
use crate::qkv_fused::QkvTensors;

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        clamp_kqv: Some(true),
        ..ArchFacts::DEFAULT.scaling
    },
    tensors: TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("dbrx.cpp:24"),
        norm_sites: NormSites {
            function: NormFunction::LayerNorm,
            ffn: Some(StoredNorm::required(&["attn_output_norm"])),
            ..NormSites::GENERIC
        },
        qkv_tensors: QkvTensors::Fused(None),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["dbrx"],
    source: "src/models/dbrx.cpp",
    // Were NEW CODE in `NEOX_ROPE_TRIAGED` and are audited now,
    // each on seams that landed the day before: `dbrx` on the
    // weighted LayerNorm (`crate::norm`), the QKV clamp
    // (`crate::clamp_kqv`) and the `attn_output_norm` slot
    // (`crate::norm_sites`); `grok` on the defaults hook
    // (`scalar_multipliers::MultiplierDefaults::Grok`), the
    // scale-inside-softcap attention and the same `norm_sites`
    // table. NEOX RoPE: llama-model.cpp:2616-2617 put both in
    // the `n_rot/2`-offset group. `tests/dbrx_graphs.rs`,
    // `tests/grok_graphs.rs`.
    profile: ArchProfile::gqa_neox("dbrx"),
    facts: FACTS,
    evidence: Some("tests/dbrx_graphs.rs: a fixture against libllama's logits"),
};
