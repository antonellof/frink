//! `muse-glimmer`: `src/models/muse-glimmer.cpp` at the pinned commit.
//!
//! - **Standard SWA, period 4** (`:12-13`), the window REQUIRED (`:5`)
//!   and refused when absent (#620), the sliding layers' RoPE base
//!   seeded from the model's before `rope.freq_base_swa` is read as
//!   optional (`:9-10`; the scale is not seeded).
//! - **RoPE on the sliding layers only, NoPE on the full ones** (`:88`,
//!   [`rope_layers`]).
//! - **A weightless RMS on the token embeddings** (`:69`) and a LITERAL
//!   `1e-8` epsilon at the post-norm sites (`:63`).
//! - **A per-element sigmoid gate on the attention output** (`:46,
//!   100-135`, [`crate::attn_gate::MUSE_GLIMMER`]).
//! - **`logit_scale` REQUIRED and multiplied** (`:7,186`) and the two
//!   logit softcaps.
//!
//! Evidence: `tests/muse_glimmer_graphs.rs`, against libllama.
//!
//! # Evidence notes: `muse-glimmer`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/muse_glimmer_graphs.rs: `muse-glimmer`, the fourth row
//! closed against the moved pin. Two norm facts no other
//! architecture has -- a weightless RMS on the EMBEDDINGS and a
//! post-norm epsilon that is a literal in the graph rather than the
//! model's key -- on top of four tables that each gained one name.

use super::facts::{
    ArchFacts, HparamRules, NormFacts, ScalingFacts, SwaFacts, TensorFacts, TopologyFacts,
};
use super::ModelDef;
use crate::arch::{ArchProfile, MemoryKind, QkNormStyle};
use crate::capability::SwaPattern;
use crate::rope_layers::RopeLayers;
use crate::scalar_multipliers::MultiplierSupport;
use crate::swa_layers::PatternKeyRead;

/// `muse-glimmer.cpp:88`: `use_rope = hparams.is_swa(il)`.
pub fn rope_layers(_arch: &str, _n_layers: usize, _window: bool, _dense: usize) -> RopeLayers {
    RopeLayers::SlidingOnly
}

pub const FACTS: ArchFacts = ArchFacts {
    swa: SwaFacts {
        default_layout: Some(SwaPattern {
            period: 4,
            dense_first: false,
        }),
        window_required: Some("muse-glimmer.cpp:5"),
        rope_base_follows_model: true,
        pattern_key_read: PatternKeyRead::ArrayThenScalar,
        ..ArchFacts::DEFAULT.swa
    },
    norm: NormFacts {
        post_norm_eps_literal: Some(1e-8),
        ..ArchFacts::DEFAULT.norm
    },
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::COHERE2,
        logit_softcap: true,
        ..ArchFacts::DEFAULT.scaling
    },
    tensors: TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("muse-glimmer.cpp:26"),
        attn_gate: Some(crate::attn_gate::MUSE_GLIMMER),
        weightless_embedding_norm: true,
        ..ArchFacts::DEFAULT.tensors
    },
    topology: TopologyFacts {
        // An image's rows (`muse-glimmer`, `muse-glimmer-1.5`) come out of
        // `build_inp_embd` as the tokens do, and the weightless RMS at
        // `:69` norms both (`Decoder::normed_rows`).
        text_position_embedding_rows: Some(
            "src/models/muse-glimmer.cpp:68-69; llama-graph.cpp:3021-3045; tools/mtmd/mtmd.cpp:917-933",
        ),
        ..ArchFacts::DEFAULT.topology
    },
    rules: HparamRules {
        rope_layers,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["muse-glimmer"],
    source: "src/models/muse-glimmer.cpp",
    // `muse-glimmer` was NEW CODE in `NORM_ROPE_TRIAGED` for one
    // PR on its two norm facts and is audited now
    // (`tests/muse_glimmer_graphs.rs`). NORM RoPE:
    // `llama_model_rope_type` puts LLM_ARCH_MUSE_GLIMMER in the
    // NORM group, which `tests/rope_layout.rs` pins. Per-head QK
    // norm: `muse-glimmer.cpp:40-41` stores `{n_embd_head_k}`
    // weights and `:106-107` apply them per head.
    profile: ArchProfile::gqa_norm("muse-glimmer")
        .with_memory(MemoryKind::KvIswa)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some("tests/muse_glimmer_graphs.rs: a fixture against libllama's logits"),
};
