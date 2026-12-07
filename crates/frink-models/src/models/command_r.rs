//! `command-r` (Command-R 35B, Command-R+): `src/models/command-r.cpp`
//! at the pinned commit.
//!
//! - **A weighted LayerNorm** (`LLM_NORM` with a weight and no bias,
//!   `:68,127`).
//! - **A shared-norm parallel residual on every layer** (`:68,106-119`):
//!   attention and FFN read the same `attn_norm(x)`
//!   ([`crate::parallel_residual::COMMAND_R`]).
//! - **`logit_scale` MULTIPLIES** the logits (`:4`, optional),
//!   [`MultiplierSupport::COMMAND_R`].
//! - **The per-head Q/K LayerNorm**, REQUIRED where present
//!   (`:28-31,80,87`, Command-R+), refused by name
//!   (`crate::qk_layer_norm`).
//!
//! Evidence: `tests/command_r_graphs.rs`, against libllama.
//!
//! # Evidence notes: `command-r`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/command_r_graphs.rs: `command-r` (Command-R 35B, Aya-23).
//! `command-r.cpp:68` is `build_norm(inpL, attn_norm, NULL, LLM_NORM)`,
//! the weighted LayerNorm without a bias `dbrx` gave its caller
//! (`WEIGHTED_LAYER_NORM`); `:106-119` the shared-norm parallel
//! residual (`crate::parallel_residual`); `:137-138` a `logit_scale`
//! MULTIPLY on the logits (`crate::scalar_multipliers`, the `grok`
//! use, optional); a tied lm_head (`:21`, `TENSOR_DUPLICATED`), NORM
//! RoPE, `rope.scaling.type = none` written by its converter.
//! Command-R+ (64 layers) carries the per-head LayerNorm QK norm
//! `:28-31` REQUIRE at that depth and is refused by name from a
//! 64-layer fixture libllama runs (`crate::qk_layer_norm`).

use super::facts::{ArchFacts, ScalingFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::scalar_multipliers::MultiplierSupport;

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::COMMAND_R,
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        parallel_residual: Some(&crate::parallel_residual::COMMAND_R),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        // Never creates `output.weight`; the head is `token_embd`
        // DUPLICATED, and a file carrying one is refused (#670).
        output_head: crate::required_tensors::OutputHead::TiedOnly("command-r.cpp:21"),
        norm_sites: NormSites {
            function: NormFunction::LayerNorm,
            ..NormSites::GENERIC
        },
        per_head_layer_norm_qk: Some("src/models/command-r.cpp:28-31,80,87"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["command-r"],
    source: "src/models/command-r.cpp",
    // `command-r` (Command-R 35B, Aya-23): the shared-norm parallel
    // residual over the weighted LayerNorm WITHOUT a bias
    // (`WEIGHTED_LAYER_NORM`'s second caller) and a `logit_scale`
    // multiply (tests/command_r_graphs.rs). NORM RoPE:
    // llama-model.cpp:2582.
    profile: ArchProfile::gqa_norm("command-r"),
    facts: FACTS,
    evidence: Some("tests/command_r_graphs.rs: a fixture against libllama's logits"),
};
