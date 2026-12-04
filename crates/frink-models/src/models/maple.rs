//! `maple`: `src/models/maple.cpp` at the pinned commit.
//!
//! - **Standard SWA from a per-layer array** (`:4,10`, `get_arr`), the
//!   window REQUIRED (`:7`), the sliding layers' base and scale seeded
//!   from the model's (`:12-14`).
//! - **RoPE on the sliding layers only** (`:88`, [`rope_layers`]).
//! - **The clamped SwiGLU, clamp BEFORE the SiLU** on the routed
//!   experts (`:17`, `llama-graph.cpp:2228`).
//! - **Per-layer expert widths** read as an array (`:6`).
//!
//! A file without the window is refused, as libllama refuses it (#470).
//!
//! Evidence: `tests/no_rope_layer_graphs.rs`, against libllama.
//!
//! # Evidence notes: `maple`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/no_rope_layer_graphs.rs: `maple` (Maple-20B), the second
//! row closed against the pin moved on 2026-09-19. Its one blocker
//! was the per-layer RoPE gate -- `maple.cpp:88` rotates the
//! sliding layers and not the full ones, `RopeLayers::SlidingOnly`
//! -- and the fixture carries the window array, the per-layer
//! expert widths, the per-head QK norm and the clamp arrays beside
//! it, with layer 2 the unrotated one.

use super::facts::{ArchFacts, FfnFacts, HparamRules, SwaFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, MemoryKind, QkNormStyle};
use crate::rope_layers::RopeLayers;
use crate::swa_layers::PatternKeyRead;

/// `maple.cpp:88`: `if (hparams.is_swa(il))` around both rotations.
pub fn rope_layers(_arch: &str, _n_layers: usize, _window: bool, _dense: usize) -> RopeLayers {
    RopeLayers::SlidingOnly
}

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        reads_swiglu_clamps: true,
        clamp_before_silu: true,
        ..ArchFacts::DEFAULT.ffn
    },
    swa: SwaFacts {
        window_required: Some("maple.cpp:7"),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        pattern_key_read: PatternKeyRead::PerLayerBool,
        ..ArchFacts::DEFAULT.swa
    },
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::MAPLE_SHAPES),
        ..ArchFacts::DEFAULT.topology
    },
    rules: HparamRules {
        rope_layers,
        ..HparamRules::LEGACY
    },
    tensors: super::facts::TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("maple.cpp:33"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["maple"],
    source: "src/models/maple.cpp",
    // `maple` was ONE MATCH ARM in `NEOX_ROPE_TRIAGED` for one PR on the
    // per-layer RoPE gate and is audited now on `crate::rope_layers`
    // (`tests/no_rope_layer_graphs.rs`). It states its QK norm because
    // that norm is PER HEAD (`maple.cpp:49-50,84-88`, a `{head_dim}`
    // weight applied to each head), and `ArchProfile::gqa_neox` alone hands out
    // `WholeVector` -- which loads, runs and normalises over the whole
    // projection, the silent-wrong shape this column exists to prevent.
    profile: ArchProfile::gqa_neox("maple")
        .with_memory(MemoryKind::KvIswa)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some("tests/no_rope_layer_graphs.rs: a fixture against libllama's logits"),
};
