//! `hrm_text` (DFM Mimir 1B): `src/models/hrm-text.cpp` at the pinned
//! commit.
//!
//! - **Weightless RMSNorm at every site** (`:116,151,169`, `build_norm`
//!   with a null weight) and **no `output_norm` tensor** (`:46-55` create
//!   `token_embd`, the optional `output` and `hrm_z_l_init`): the last
//!   stack's own weightless norm is the final one.
//! - **`embedding_scale` read OPTIONAL** (`:10`) and applied by
//!   `build_inp_embd`; the other three multipliers are never read.
//! - **A per-element sigmoid gate on the attention output** (`:86`,
//!   applied at `:119-141`, [`crate::attn_gate::HRM_TEXT`]).
//! - The two-stack cycle schedule (`num_loops`) is `crate::layer_loops`
//!   and the two residual streams are `crate::hrm`; both are keyed on
//!   the name there.
//!
//! Evidence: `tests/hrm_text_graphs.rs`, against libllama.
//!
//! # Evidence notes: `hrm_text`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/hrm_text_graphs.rs: `hrm_text` (DFM Mimir 1B), the fifth
//! row closed against the moved pin and the first decoder here with
//! TWO residual streams. `crate::hrm` holds them and
//! `crate::layer_loops::LayerLoops::Hrm` is the schedule that says
//! which stack a logical layer runs and which stream it writes.

use super::facts::{ArchFacts, ScalingFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::norm::NormFunction;
use crate::norm_sites::NormSites;
use crate::scalar_multipliers::MultiplierSupport;

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::EMBEDDING_ONLY,
        ..ArchFacts::DEFAULT.scaling
    },
    tensors: TensorFacts {
        norm_sites: NormSites {
            function: NormFunction::RmsNoParams,
            output: None,
            ..NormSites::GENERIC
        },
        attn_gate: Some(crate::attn_gate::HRM_TEXT),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["hrm_text"],
    source: "src/models/hrm-text.cpp",
    // `hrm_text` was NEW CODE in `NEOX_ROPE_TRIAGED` for one PR on its
    // two-stack schedule and is audited now (`tests/hrm_text_graphs.rs`).
    // NEOX RoPE: `llama_model_rope_type` puts LLM_ARCH_HRM_TEXT in the
    // NEOX group, which `tests/rope_layout.rs` pins.
    profile: ArchProfile::gqa_neox("hrm_text"),
    facts: FACTS,
    evidence: Some("tests/hrm_text_graphs.rs: fixtures against libllama's logits"),
};
