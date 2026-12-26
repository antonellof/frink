//! `phi3` (Phi-3, Phi-4-mini): `src/models/phi3.cpp` at the pinned
//! commit.
//!
//! - **A declared window is dropped** (`:13-23`): a nonzero
//!   `attention.sliding_window` sets `swa_type = NONE` and `n_swa = 0`,
//!   so no layer slides ([`swa_window_override`]). Phi-4-mini declares
//!   262144 and attends over the whole context.
//! - **The LongRoPE pair** `rope_factors_long` / `rope_factors_short`
//!   (`:54-55`, applied at `:97-114`).
//! - The fused QKV and fused gate+up FFN come from the Phi family in the
//!   catalog row. `phi4` is a frink-only alias with its own unaudited
//!   catalog row and is not named here.
//!
//! Evidence: the Phi-4-mini row in `benchmarks/suite.json`.
//!
//! # Evidence notes: `phi3`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! Phi-4-mini tags phi3.
//!
//! Listed with `llama` under the same evidence (`crate::models::llama`).

use super::facts::{ArchFacts, HparamRules, ScalingFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily};
use crate::capability::SwaWindowOverride;
use crate::rope_factors::{FactorTensors, RopeFactors};

/// `phi3.cpp:13-23`: no window, whatever the file declares.
pub fn swa_window_override(_arch: &str, _n_layers: usize) -> SwaWindowOverride {
    SwaWindowOverride::Drop
}

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        rope_factors: RopeFactors::Applied(FactorTensors::LongRopePair, "phi3.cpp:54-55,97-114"),
        scales_query: Some("phi3.cpp:112"),
        ..ArchFacts::DEFAULT.scaling
    },
    rules: HparamRules {
        swa_window_override,
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["phi3"],
    source: "src/models/phi3.cpp",
    profile: ArchProfile::gqa_neox("phi3").with_family(DecoderFamily::PhiFamily),
    facts: FACTS,
    evidence: Some("benchmarks/suite.json: Phi-4-mini against llama.cpp"),
};
