//! `granite_swa` (Granite with interleaved SWA):
//! `src/models/granite-swa.cpp` at the pinned commit.
//!
//! - **Granite's four multipliers** (`:7-10`, logit REQUIRED),
//!   [`MultiplierSupport::GRANITE`].
//! - **Standard SWA from a per-layer array** (`:17-19`, `get_arr`), the
//!   window REQUIRED.
//! - **The per-layer rotate array**, `attention.rope_pattern` (`:43`):
//!   the one graph that reads it back (`crate::rope_layers`).
//! - **OPTIONAL biases** on `attn_output` and the dense FFN's three.
//!
//! A file without the window is refused, as libllama refuses it (#470).
//!
//! Evidence: `tests/granite_swa_graphs.rs`, against libllama.
//!
//! # Evidence notes: `granite_swa`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/granite_swa_graphs.rs: `granite_swa` (Granite 4.1), the
//! third row closed against the moved pin. Its blockers were two
//! per-layer tables: the `expert_used_count` ARRAY, which the
//! loader reads scalar-or-array since the pin moved, and
//! `attention.rope_pattern`, the FIRST upstream graph that lets the
//! file say which layers rotate (`RopeLayers::FileMask`). The
//! fixture's rope pattern and window array disagree about which
//! layer is special, so a loader that read one into the other is
//! caught.

use super::facts::{ArchFacts, ScalingFacts, SwaFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, MemoryKind};
use crate::proj_bias::Presence;
use crate::scalar_multipliers::MultiplierSupport;
use crate::swa_layers::PatternKeyRead;

pub const FACTS: ArchFacts = ArchFacts {
    swa: SwaFacts {
        window_required: Some("granite-swa.cpp:18"),
        pattern_key_read: PatternKeyRead::PerLayerBool,
        ..ArchFacts::DEFAULT.swa
    },
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::GRANITE,
        rope_factors: crate::rope_factors::RopeFactors::Applied(
            crate::rope_factors::FactorTensors::ByScalingType,
            "granite-swa.cpp:86-92,213-221",
        ),
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        rope_pattern_read: crate::rope_layers::RopePatternRead::Array,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        attn_out_bias: Some(Presence::Optional),
        ffn_bias: Some((Presence::Optional, true)),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["granite_swa"],
    source: "src/models/granite-swa.cpp",
    // `granite_swa` was NEW CODE in `NORM_ROPE_TRIAGED` for one PR
    // on its two per-layer tables and is audited now
    // (`tests/granite_swa_graphs.rs`). NORM RoPE:
    // `llama_model_rope_type` puts LLM_ARCH_GRANITE_SWA in the
    // NORM group, which `tests/rope_layout.rs` pins.
    profile: ArchProfile::gqa_norm("granite_swa").with_memory(MemoryKind::KvIswa),
    facts: FACTS,
    evidence: Some("tests/granite_swa_graphs.rs: a fixture against libllama's logits"),
};
