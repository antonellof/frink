//! `olmoe` (OLMoE): `src/models/olmoe.cpp` at the pinned commit.
//!
//! Llama's attention (with Q/K norm) over a routed FFN called with the
//! SOFTMAX literal and `norm_w = false` (`:136-145`): the selected
//! experts' weights are NOT renormalised, and no converter writes
//! `expert_weights_norm` to say so. Renormalising them made OLMoE emit
//! garbage with every tensor loaded, which is why the row exists.
//!
//! Evidence: the OLMoE-1B-7B row in `benchmarks/suite.json`.
//!
//! # Evidence notes: `olmoe`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! OLMoE-1B-7B.
//!
//! Listed with `llama` under the same evidence (`crate::models::llama`).

use super::facts::{ArchFacts, MoeFacts};
use super::ModelDef;
use crate::arch::ArchProfile;

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        no_topk_renormalize: true,
        ..ArchFacts::DEFAULT.moe
    },
    tensors: super::facts::TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("olmoe.cpp:19"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["olmoe"],
    source: "src/models/olmoe.cpp",
    profile: ArchProfile::gqa_neox("olmoe"),
    facts: FACTS,
    evidence: Some("benchmarks/suite.json: OLMoE-1B-7B against llama.cpp"),
};
