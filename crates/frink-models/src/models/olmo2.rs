//! `olmo2` (OLMo-2, Olmo-3): `src/models/olmo2.cpp` at the pinned commit.
//!
//! - **Post-norm only.** The tensor loader creates only `attn_q_norm`,
//!   `attn_k_norm`, `attn_post_norm` and `ffn_post_norm` per layer, and
//!   the graph reads the raw residual at both sublayers, norming each
//!   branch's OUTPUT before its residual add (`:157`, `:174`):
//!
//!   ```text
//!   ffn_inp = x       + post_attn_norm(attn(x))
//!   out     = ffn_inp + post_ffn_norm(ffn(ffn_inp))
//!   ```
//!
//!   The same statement for statement as `exaone4.cpp`, so both state
//!   [`NormSites::POST_NORM_ONLY`].
//! - **The optional window (Olmo-3).** `:6-13`: a nonzero
//!   `attention.sliding_window` turns on STANDARD SWA with a period-4
//!   seed, seeds the sliding layers' RoPE base from the model's and pins
//!   their scale to `1.0`.
//! - **Unscaled RoPE on the sliding layers** (`:115-142`): freq_scale 1,
//!   ext_factor 0, attn_factor 1. The loader refuses a file with both a
//!   window and a RoPE scaling (`crate::swa_geometry`).
//!
//! Evidence: `tests/post_norm_only_graphs.rs`, against libllama.
//!
//! # Evidence notes: `olmo2`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/post_norm_only_graphs.rs: the POST-NORM-ONLY family, two
//! architectures and ONE implementation (`crate::norm::NormOp`).
//! Neither has an `attn_norm` or an `ffn_norm` tensor; both read the
//! raw residual at both sublayers and norm each branch's output
//! before its residual add. Same evidence standard as the rows
//! above: a synthetic fixture per row whose golden logits come from
//! llama.cpp's own graph via libllama, on all three forward paths.
//!
//! `olmo2` (olmo2.cpp:45-52,92,160-165,169,177-182): WHOLE-VECTOR
//! QK-norm -- :45-46 sizes the norms `{n_embd}` and
//! `{n_head_kv * n_embd_head}` and :106-112 applies them to the 2-D
//! projections before `ggml_reshape_3d`. An `olmo2` file carrying
//! BOTH a sliding window and a rope scaling is Olmo-3, ropes its two
//! kinds of layer differently (:120-146), and is refused by name in
//! loader.rs.

use super::facts::{ArchFacts, SwaFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::capability::SwaPattern;
use crate::norm_sites::NormSites;

pub const FACTS: ArchFacts = ArchFacts {
    swa: SwaFacts {
        pattern_key_read: crate::swa_layers::PatternKeyRead::ArrayThenScalar,
        default_layout: Some(SwaPattern {
            period: 4,
            dense_first: false,
        }),
        layers_unscaled_rope: Some("olmo2.cpp:120-134"),
        rope_base_follows_model: true,
        ..ArchFacts::DEFAULT.swa
    },
    tensors: TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("olmo2.cpp:36"),
        norm_sites: NormSites::POST_NORM_ONLY,
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["olmo2"],
    source: "src/models/olmo2.cpp",
    // Were NEW CODE in `NEOX_ROPE_TRIAGED` and are audited now.
    // One residual topology, `crate::norm`, shared by both:
    // no pre-attention norm and no pre-FFN norm, each branch's
    // OUTPUT normed before its residual add. The evidence is
    // `tests/post_norm_only_graphs.rs`, one libllama-golden
    // fixture each. `olmo2` with a sliding window AND a RoPE
    // scaling (Olmo-3) and `exaone4` with 64 layers (the 32B)
    // are refused by name in `loader.rs` and are NOT covered by
    // these two rows.
    profile: ArchProfile::gqa_neox("olmo2"),
    facts: FACTS,
    evidence: Some("tests/post_norm_only_graphs.rs: a fixture against libllama's logits"),
};
