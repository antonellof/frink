//! `mellum`: `src/models/mellum.cpp` at the pinned commit.
//!
//! - **Optional standard SWA, period 4** (`:6-16`), the sliding layers'
//!   base and scale seeded from the model's, the pattern key read
//!   array-then-scalar; the sliding layers rope with the scaling
//!   switched off (`:128-142`, `crate::swa_geometry`).
//! - **`expert_weights_norm` read from the file** (`:8-11`, seeded
//!   `true`) and the SOFTMAX gating hparam.
//! - **NextN blocks** (`:79`), subtracted from the layer count.
//!
//! Evidence: `tests/gated_attention_graphs.rs` and
//! `tests/window_array_graphs.rs`, against libllama.
//!
//! # Evidence notes: `mellum`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `mellum` (mellum.cpp:12-17,45-68,108-197): the per-layer
//! sliding-window ARRAY, honoured -- the scalar overload of
//! `get_key_or_arr` first, the array overload on its `false`, and
//! `conversion/mellum.py:28` always writes the array. The one
//! generic-path graph that honours it, so the fixture's array
//! [T, T, F, T] deliberately disagrees with the seeded period-4
//! [T, T, T, F] on two layers and the golden is the file's layout,
//! not the seed's. Everything else is machinery it already had: NEOX
//! RoPE (llama-model.cpp:2682), per-head QK norm before RoPE
//! (`:50-51,120-124`), softmax top-k renormalised (`:186`), the
//! expert width from its own key (`:5`). A window together with a
//! RoPE scaling -- `:128-142`, the Olmo-3 rule, and what every real
//! Mellum2 export declares -- stays refused by name
//! (`crate::swa_geometry`).

use super::facts::{ArchFacts, MoeFacts, SwaFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::capability::SwaPattern;
use crate::swa_layers::PatternKeyRead;

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        reads_expert_weights_norm: true,
        ..ArchFacts::DEFAULT.moe
    },
    swa: SwaFacts {
        default_layout: Some(SwaPattern {
            period: 4,
            dense_first: false,
        }),
        layers_unscaled_rope: Some("mellum.cpp:128-142"),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        pattern_key_read: PatternKeyRead::ArrayThenScalar,
        ..ArchFacts::DEFAULT.swa
    },
    topology: TopologyFacts {
        reads_nextn: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: super::facts::TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("mellum.cpp:43"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["mellum"],
    source: "src/models/mellum.cpp",
    // Was NEW CODE in `NEOX_ROPE_TRIAGED` on the sliding-window
    // ARRAY (`mellum.cpp:12-17`), audited now on
    // `crate::swa_layers` (`tests/window_array_graphs.rs`); its
    // window-with-YaRN half stays refused by name. NEOX RoPE:
    // llama-model.cpp:2682.
    profile: ArchProfile::gqa_neox("mellum"),
    facts: FACTS,
    evidence: Some("tests/gated_attention_graphs.rs: a fixture against libllama's logits"),
};
