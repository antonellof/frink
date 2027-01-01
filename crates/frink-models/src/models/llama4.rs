//! `llama4` (Llama 4 Scout / Maverick): `src/models/llama4.cpp` at the
//! pinned commit.
//!
//! - **A CHUNKED window with literals** (`:8-24`). Unless the file
//!   declares a window of zero, `swa_type = CHUNKED`, `n_swa = 8192`
//!   whatever the file says, a period-4 pattern (3 chunked, 1 full),
//!   the sliding layers' RoPE base and scale seeded from the model's,
//!   and a LITERAL attention temperature (scale 0.1, floor 8192 and
//!   offset 1) on the unrotated layers (`:15-17,164-168`). A declared zero
//!   takes the other branch (`:8-11`): no window and no temperature.
//! - **Which layers rotate** (`:26-30,153`): the file's
//!   `attention.rope_pattern` when it has one (`get_key_or_arr`,
//!   [`RopePatternRead::KeyOrArray`]). Without it, all but the last
//!   layer of each period of 4 on the chunked branch, and every layer
//!   on the other ([`rope_layers`]). The temperature and the Q/K norm
//!   follow the answer, not the window: a NoPE layer may be a chunked
//!   one, and a full layer may rotate.
//! - **Interleaved MoE**: `interleave_moe_layer_step` is REQUIRED
//!   (`:6`) and the loader creates experts on `(i + 1) % step == 0`
//!   only (`:49-51,64`), which frink honours.
//! - **Routing**: the SIGMOID literal with `norm_w = false`
//!   (`:228-230`), and the routing weight multiplied into the expert's
//!   INPUT (`llama-graph.cpp:1947,2086-2090`).
//! - **Weightless Q/K norm** on every model but the 128-expert one
//!   (`:43`, [`weightless_qk_norm`]).
//!
//! Evidence: `tests/llama4_graphs.rs`, against libllama.
//!
//! # Evidence notes: `llama4`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/llama4_graphs.rs: `llama4` (Llama 4 Scout 17B-16E, Maverick
//! 17B-128E), NEW CODE on the CHUNKED window: `llama4.cpp:13-14`
//! set `LLAMA_SWA_TYPE_CHUNKED` at a literal 8192 on the branch
//! every export takes, and `llama-hparams.h:419-425` mask every key
//! before the query's own chunk, so a query at `p` sees `p % 8192 +
//! 1` positions where a sliding layer sees a constant. One graph of
//! 140 sets the type (`crate::chunked_swa`); the row's other three
//! facts each landed on a seam that existed with a per-layer gate:
//! the literal temperature 0.1 / 8192 / 1.0 on the layers that do
//! NOT rotate (`:15-17,175-176`, `attn_temperature::
//! LITERAL_ATTN_TEMPERATURE`), a weightless per-head RMS on Q and K
//! AFTER RoPE on the layers that do, for every expert count but 128
//! (`:43,182-188`, `crate::weightless_qk_norm`), and the interleave
//! step the TENSOR LOADER honours (`:64`, unlike ERNIE's,
//! `moe_interleave::INTERLEAVE_STEP_HONOURED_BY_LOADER`) with a
//! shared expert at `n_ff_exp` on the MoE layers, SIGMOID from a
//! literal with `norm_w = false` (`:228-230`). A declared window of
//! ZERO (`:8-11`, the converter's spelling for an all-full-attention
//! model) has no window and no temperature. Zero experts are refused by
//! name because `:49-51` throw.
//! Fixtures: 16 experts, 128 experts with a separate `output.weight`
//! (no QK norm), each also with a zero window, and a `rope_pattern` that
//! is not the default on either branch.

use super::facts::{ArchFacts, HparamRules, MoeFacts, ScalingFacts, SwaFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::capability::SwaPattern;
use crate::rope_layers::{NoRopePhase, RopeLayers, RopePatternRead};
use frink_moe::GatingFunction;

/// `llama4.cpp:8-11,26-28`, for a file with no `rope_pattern`: with the
/// chunked window, the default step's last layer of each period rotates
/// nothing; without one (a declared zero), every layer rotates.
pub fn rope_layers(_arch: &str, _n_layers: usize, has_window: bool, _dense: usize) -> RopeLayers {
    if has_window {
        crate::rope_layers::default_no_rope_every(NoRopePhase::LastOfPeriod)
    } else {
        RopeLayers::All
    }
}

/// `llama4.cpp:43`: every Llama 4 but Maverick (128 experts).
pub fn weightless_qk_norm(
    _arch: &str,
    n_experts: usize,
) -> crate::weightless_qk_norm::WeightlessQkNorm {
    if n_experts != 128 {
        crate::weightless_qk_norm::WeightlessQkNorm::AfterRopeOnRotating
    } else {
        crate::weightless_qk_norm::WeightlessQkNorm::Off
    }
}

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        gating_literal: Some(GatingFunction::Sigmoid),
        no_topk_renormalize: true,
        routed_weight_before_ffn: true,
        interleave_step_honoured: Some("src/models/llama4.cpp:6,49-51,64"),
        selection: frink_moe::SelectionRule::Logits,
        ..ArchFacts::DEFAULT.moe
    },
    swa: SwaFacts {
        pattern_key_read: crate::swa_layers::PatternKeyRead::ArrayThenScalar,
        default_layout: Some(SwaPattern {
            period: 4,
            dense_first: false,
        }),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        chunked: Some((8192, "src/models/llama4.cpp:5-21")),
        ..ArchFacts::DEFAULT.swa
    },
    scaling: ScalingFacts {
        attn_temperature_literal: Some(crate::attn_temperature::LLAMA4),
        rope_factors: crate::rope_factors::RopeFactors::Applied(
            crate::rope_factors::FactorTensors::Freqs,
            "llama4.cpp:73,155-169",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        rope_pattern_read: RopePatternRead::KeyOrArray,
        ..ArchFacts::DEFAULT.topology
    },
    rules: HparamRules {
        rope_layers,
        weightless_qk_norm,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["llama4"],
    source: "src/models/llama4.cpp",
    // Llama 4 (Scout, Maverick): was a `DedicatedOnly` refusal on
    // an engine that never existed, audited now on
    // tests/llama4_graphs.rs. The chunked window is
    // `crate::chunked_swa`, the literal temperature on the unrotated
    // layers `attn_temperature::LITERAL_ATTN_TEMPERATURE`, the
    // weightless post-RoPE QK norm `crate::weightless_qk_norm`, the
    // honoured interleave step `moe_interleave::
    // INTERLEAVE_STEP_HONOURED_BY_LOADER`. NORM RoPE:
    // llama-model.cpp's `LLM_ARCH_LLAMA4` sits in the NORM group,
    // pinned by `tests/rope_layout.rs`.
    profile: ArchProfile::gqa_norm("llama4"),
    facts: FACTS,
    evidence: Some("tests/llama4_graphs.rs: fixtures against libllama's logits"),
};
