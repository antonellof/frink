//! `grok` (Grok-1, Grok-2): `src/models/grok.cpp` at the pinned commit.
//!
//! - **Multipliers and softcaps with literal defaults.** `:5-12` seed
//!   `attn_logit_softcapping = 30`, `yarn_beta_fast = 8` and the rest,
//!   then `:14-27` read the keys optionally over them: `logit_scale`,
//!   `embedding_scale`, `attention.output_scale` (applied inside the
//!   tanh softcap, `llama-graph.cpp:2572-2582`), the attention and final
//!   softcaps (`:214-218`), and YaRN's `beta_fast` over its own seed of 8
//!   (the generic loader reads both betas for every architecture since
//!   `ee467158`, `crate::loader::rope_scaling`).
//!   [`MultiplierSupport::GROK`]. `router_logit_softcapping` (`:20`) is
//!   read and never applied upstream.
//! - **GeGLU**: `LLM_FFN_GELU` gated, where the family rule would give
//!   SwiGLU.
//! - **Post norms under Grok's names**, both REQUIRED: `:62` creates
//!   `attn_out_norm` and `:143-146` apply it to the attention output
//!   before the residual add (the post-attention slot, not `dbrx`'s
//!   pre-FFN one; grok keeps its own `ffn_norm`, `:64`); `:75-78` create
//!   the post-FFN norm from `LAYER_OUT_NORM` (Grok-1's `rms_norm_3`) or
//!   `FFN_POST_NORM` (Grok-2), applied at `:185-188`.
//! - **A dense FFN summed with the experts** on Grok-2's routed layers,
//!   OPTIONAL, scaled by `1/sqrt(2)` (`:66-68,171-184`).
//!
//! Evidence: `tests/grok_graphs.rs` and
//! `tests/parallel_dense_ffn_graphs.rs`, against libllama.
//!
//! # Evidence notes: `grok`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/grok_graphs.rs: Grok-1, NEW CODE on the MiniCPM shape --
//! `grok.cpp:5-12` seeds SEVEN hyper-parameters before `:14-27` let
//! the file override them, so a file declaring none is still scaled
//! by all of them and a key-presence gate sees nothing.
//! `scalar_multipliers::MultiplierDefaults::Grok` is that hook:
//! `embedding_scale` (78.38), `logit_scale` as a MULTIPLY (:211, the
//! `LogitScaleUse::AsIs` variant the module had named as absent),
//! `attention.output_scale` (0.0884, a fifth key that resolves into
//! the `attention_scale` slot) and the attention softcap default of
//! 30. The attention itself is `kq_scale = 1.0f` (:137) with the
//! real scale inside the tanh (llama-graph.cpp:2572-2582), which is
//! exactly "pre-scale Q, then softcap"; `router_logit_softcapping`
//! and `attention.temperature_length` are read at :20,:23 and applied
//! NOWHERE in the graph (measured: no other reference in `src/`), so
//! frink ignores them the same way. `blk.N.attn_output_norm` is the
//! POST-attention norm here (:143-146, before the residual add at
//! :148) and `layer_output_norm` / `post_ffw_norm` the post-FFN one
//! (:75-78, :185-188): a `crate::norm_sites` row. GELU MoE with
//! softmax gating (:158-168), NEOX RoPE (llama-model.cpp:2616),
//! tied-with-fallback lm_head (:46-51). Grok-2's parallel dense FFN
//! (`:171-184`, `sqrt(2)/2` on the sum) is refused BY NAME in
//! `loader.rs`, so this row is admitted for Grok-1.

use super::facts::{ArchFacts, FfnFacts, ScalingFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::norm_sites::{NormSites, StoredNorm};
use crate::scalar_multipliers::MultiplierSupport;

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        geglu: true,
        ..ArchFacts::DEFAULT.ffn
    },
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::GROK,
        logit_softcap: true,
        no_flash_attn: true,
        ..ArchFacts::DEFAULT.scaling
    },
    tensors: TensorFacts {
        norm_sites: NormSites {
            post_attn: Some(StoredNorm::required(&["attn_output_norm"])),
            post_ffn: Some(StoredNorm::required(&[
                "layer_output_norm",
                "post_ffw_norm",
            ])),
            ..NormSites::GENERIC
        },
        parallel_dense: Some(&crate::parallel_dense_ffn::GROK),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["grok"],
    source: "src/models/grok.cpp",
    profile: ArchProfile::gqa_neox("grok"),
    facts: FACTS,
    evidence: Some(
        "tests/grok_graphs.rs and tests/parallel_dense_ffn_graphs.rs: fixtures against \
         libllama's logits",
    ),
};
