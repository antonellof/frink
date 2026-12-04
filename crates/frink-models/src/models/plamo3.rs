//! `plamo3` (PLaMo-3): `src/models/plamo3.cpp` at the pinned commit.
//!
//! - **Optional standard SWA, period 8**, the full layer last (`:5-9`),
//!   the pattern key read array-then-scalar; the sliding layers' base
//!   is the key or llama.cpp's default.
//! - **Per-layer head and FFN counts** (`:39-44,110-111`).
//! - **A fused `attn_qkv` with no bias** (`:45`).
//!
//! Evidence: `tests/fixture_away_graphs.rs`, against libllama.
//!
//! # Evidence notes: `plamo3`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `plamo3` (plamo3.cpp:3-60,91-193): the sandwich-norm row, and the
//! only one here with a sliding window. Its verdict was FIXTURE-AWAY
//! and was WRONG by one tensor name: plamo3 is the sole architecture
//! upstream that creates ATTN_POST_NORM / FFN_POST_NORM through the
//! two-argument `tn` overload (:52,55), so it asks for
//! `blk.N.post_attention_norm` and `blk.N.post_ffw_norm` with NO
//! `.weight`, and gguf-py emits exactly those names for it. frink
//! read only the suffixed spelling; `load_norm_vec_either_spelling`
//! in loader.rs now reads both, and says why.
//!
//! Its SWA is a real pattern with a real phase -- period from
//! `attention.sliding_window_pattern`, `dense_first = false` from
//! `set_swa_pattern`'s default -- and the fixture sets a window
//! narrower than the prompt so the mask actually bites.

use super::facts::{ArchFacts, SwaFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::capability::SwaPattern;
use crate::qkv_fused::QkvTensors;
use crate::swa_layers::PatternKeyRead;

pub const FACTS: ArchFacts = ArchFacts {
    swa: SwaFacts {
        default_layout: Some(SwaPattern {
            period: 8,
            dense_first: false,
        }),
        pattern_key_read: PatternKeyRead::ArrayThenScalar,
        ..ArchFacts::DEFAULT.swa
    },
    topology: TopologyFacts {
        per_layer_shapes: Some(crate::layer_shapes::PLAMO3_SHAPES),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        qkv_tensors: QkvTensors::Fused(None),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["plamo3"],
    source: "src/models/plamo3.cpp",
    profile: ArchProfile::gqa_neox("plamo3"),
    facts: FACTS,
    evidence: Some("tests/fixture_away_graphs.rs: a fixture against libllama's logits"),
};
