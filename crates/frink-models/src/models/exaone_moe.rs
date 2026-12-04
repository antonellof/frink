//! `exaone-moe`: `src/models/exaone-moe.cpp` at the pinned commit.
//!
//! - **Standard SWA, period 4, unconditionally** (`:4-6`), the window
//!   REQUIRED (`:13`), the sliding layers' base and scale seeded from
//!   the model's.
//! - **RoPE on the sliding layers only** (`:136,155`): `exaone4`'s rule
//!   (`rope_layers::sliding_layers_rotate`), and since the window is
//!   required, always the sliding branch.
//! - **Routing read from the file**: `expert_weights_scale`,
//!   `expert_weights_norm`; NextN blocks (`:47`).
//!
//! - **`expert_gating_func` REQUIRED** (`:16`): a file without it is
//!   refused by name (#620), not defaulted to softmax.
//!
//! Evidence: `tests/no_rope_layer_graphs.rs`, against libllama.
//!
//! # Evidence notes: `exaone-moe`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/no_rope_layer_graphs.rs: the PER-LAYER-RoPE group, three
//! rows on one rule (`crate::rope_layers`). llama.cpp gates rotation
//! per layer in six architectures and frink had no way to say so,
//! which cost `smollm3` and `exaone-moe` an outright refusal and
//! EXAONE-4 32B a refusal by name.
//!
//! `exaone-moe` (exaone-moe.cpp:136,155-161): `is_swa(il)` around
//! both `ggml_rope_ext` calls, with `swa_type` pinned to STANDARD at
//! :4 -- which is `exaone4.cpp:116` with the second disjunct nailed
//! false, i.e. the same rule and not a similar one. Its MoE half
//! (:72-93) is machinery frink already had and the fixture carries
//! all of it: leading dense, `exp_probs_b`, a shared expert sized by
//! `expert_shared_feed_forward_length`, sigmoid gating from
//! metadata, `expert_weights_scale`/`_norm`.

use super::facts::{ArchFacts, HparamRules, MoeFacts, ScalingFacts, SwaFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::capability::SwaPattern;
use crate::rope_layers::RopeLayers;
use crate::swa_layers::PatternKeyRead;

/// `exaone-moe.cpp:136,155`: the sliding layers rotate, the full ones
/// do not.
pub fn rope_layers(_arch: &str, _n_layers: usize, has_window: bool, _dense: usize) -> RopeLayers {
    crate::rope_layers::sliding_layers_rotate(has_window)
}

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        ..ArchFacts::DEFAULT.moe
    },
    swa: SwaFacts {
        default_layout: Some(SwaPattern {
            period: 4,
            dense_first: false,
        }),
        window_required: Some("exaone-moe.cpp:13"),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        pattern_key_read: PatternKeyRead::ArrayThenScalar,
        ..ArchFacts::DEFAULT.swa
    },
    topology: TopologyFacts {
        reads_nextn: true,
        ..ArchFacts::DEFAULT.topology
    },
    rules: HparamRules {
        rope_layers,
        required_keys: &[("expert_gating_func", "exaone-moe.cpp:16")],
        ..HparamRules::LEGACY
    },
    scaling: ScalingFacts {
        rope_factors: crate::rope_factors::RopeFactors::Applied(
            crate::rope_factors::FactorTensors::Freqs,
            "exaone-moe.cpp:58,139,151,154",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    tensors: super::facts::TensorFacts {
        // `output.weight` flag `0`; the fallback at `:43-45` is dead
        // code, the create throws first (#670).
        output_head: crate::required_tensors::OutputHead::Required("exaone-moe.cpp:41"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["exaone-moe"],
    source: "src/models/exaone-moe.cpp",
    // Was NEW CODE in `NEOX_ROPE_TRIAGED` on ONE blocker: its
    // GLOBAL layers get no RoPE (`exaone-moe.cpp:136,155-161`).
    // That is the SAME RULE as `exaone4`'s -- :4 pins
    // `swa_type` to STANDARD, which makes `exaone4.cpp:116`'s
    // second disjunct false and the two predicates identical --
    // so both rows take one implementation,
    // `crate::rope_layers`, with a libllama-golden fixture each
    // in `tests/no_rope_layer_graphs.rs`. Everything else it
    // needed (leading dense, `exp_probs_b`, shared expert,
    // sigmoid gating from metadata, a per-head QK-norm) frink
    // already had, and its fixture carries all of it rather
    // than asserting so. The two things a REAL export carries
    // on top -- K-EXAONE's one NextN block inside `block_count`
    // (`exaone.py:132,146`) and the window pattern as a bool
    // ARRAY (`:84`) that `exaone-moe.cpp:7` never reads -- are
    // `crate::mtp_blocks` and `crate::swa_layers`, with a
    // fixture carrying both (`tests/window_array_graphs.rs`).
    profile: ArchProfile::gqa_neox("exaone-moe"),
    facts: FACTS,
    evidence: Some("tests/no_rope_layer_graphs.rs: a fixture against libllama's logits"),
};
