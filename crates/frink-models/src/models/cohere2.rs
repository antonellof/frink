//! `cohere2` (Command-R7B): `src/models/cohere2.cpp` at the pinned
//! commit. `command-r`'s graph with a window:
//!
//! - **Standard SWA, period 4**, the full layer last (`:4-5`), the
//!   sliding layers' RoPE base and scale seeded from the model's
//!   (`:7-10`), and `attention.sliding_window` REQUIRED (`:13`).
//! - **RoPE on the sliding layers only** (`:72,91`, `if (is_swa)`): the
//!   full-attention layer of each period rotates nothing
//!   ([`rope_layers`]).
//! - **A weighted LayerNorm** and the shared-norm parallel residual
//!   (`:120-134`, [`crate::parallel_residual::COHERE2`]).
//! - **`logit_scale` REQUIRED and multiplied** (`:14`),
//!   [`MultiplierSupport::COHERE2`].
//!
//! Evidence: `tests/cohere2_graphs.rs`, against libllama.
//!
//! # Evidence notes: `cohere2`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/cohere2_graphs.rs: `cohere2` (Command-R7B, Command-A).
//! `command-r.cpp` with a window: `cohere2.cpp:78` the weighted
//! LayerNorm without a bias, `:120-134` the shared-norm parallel
//! residual, `:14,153-154` `logit_scale` REQUIRED and multiplied,
//! `:4-7,13` `swa_type = STANDARD`, period 4 seeded and overridable by
//! the scalar key, the window REQUIRED (refused when absent,
//! `swa_geometry::window_required`), `:9-12` the sliding layers' base
//! following the model's, `:72,91` ONLY the sliding layers rotated
//! (`rope_layers::SlidingOnly`, the `exaone-moe` rule the first
//! census missed), a tied lm_head, NORM RoPE, no biases.

use super::facts::{ArchFacts, HparamRules, ScalingFacts, SwaFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::capability::SwaPattern;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::rope_layers::RopeLayers;
use crate::scalar_multipliers::MultiplierSupport;
use crate::swa_layers::PatternKeyRead;

/// `cohere2.cpp:72,91`: the window is REQUIRED, so the rule is
/// unconditional.
pub fn rope_layers(_arch: &str, _n_layers: usize, _has_window: bool, _dense: usize) -> RopeLayers {
    RopeLayers::SlidingOnly
}

pub const FACTS: ArchFacts = ArchFacts {
    swa: SwaFacts {
        default_layout: Some(SwaPattern {
            period: 4,
            dense_first: false,
        }),
        window_required: Some("cohere2.cpp:13"),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        pattern_key_read: PatternKeyRead::ArrayThenScalar,
        ..ArchFacts::DEFAULT.swa
    },
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::COHERE2,
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        parallel_residual: Some(&crate::parallel_residual::COHERE2),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        // Never creates `output.weight`; the head is `token_embd`
        // DUPLICATED, and a file carrying one is refused (#670).
        output_head: crate::required_tensors::OutputHead::TiedOnly("cohere2.cpp:29"),
        norm_sites: NormSites {
            function: NormFunction::LayerNorm,
            ..NormSites::GENERIC
        },
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        rope_layers,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["cohere2"],
    source: "src/models/cohere2.cpp",
    // `cohere2` (Command-R7B, Command-A): `command-r`'s graph with a
    // REQUIRED window whose sliding layers alone are rotated
    // (`crate::rope_layers::RopeLayers::SlidingOnly`), the
    // `logit_scale` REQUIRED (tests/cohere2_graphs.rs). NORM RoPE:
    // llama-model.cpp:2583.
    profile: ArchProfile::gqa_norm("cohere2"),
    facts: FACTS,
    evidence: Some("tests/cohere2_graphs.rs: a fixture against libllama's logits"),
};
