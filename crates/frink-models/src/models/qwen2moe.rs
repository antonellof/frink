//! `qwen2moe` (Qwen1.5-MoE, Qwen2-MoE): `src/models/qwen2moe.cpp` at the
//! pinned commit.
//!
//! - **No top-k renormalisation.** `build_moe_ffn` is called with
//!   `norm_w = false` and the SOFTMAX literal (`:132-141`), and the
//!   converter writes no `expert_weights_norm`, so the file cannot say
//!   otherwise. Renormalising made Qwen1.5-MoE's greedy decode emit
//!   garbage with every tensor loaded.
//! - The shared expert is gated and sized by
//!   `expert_shared_feed_forward_length` (`:5`); frink infers it from
//!   the `_shexp` tensors when an export omits the key.
//!
//! Evidence: the Qwen1.5-MoE-A2.7B row in `benchmarks/suite.json`, and
//! `tests/qwen2moe_paris.rs`.
//!
//! # Evidence notes: `qwen2moe`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! Qwen1.5-MoE-A2.7B.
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
        output_head: crate::required_tensors::OutputHead::Required("qwen2moe.cpp:23"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["qwen2moe"],
    source: "src/models/qwen2moe.cpp",
    profile: ArchProfile::gqa_neox("qwen2moe"),
    facts: FACTS,
    evidence: Some(
        "benchmarks/suite.json: Qwen1.5-MoE-A2.7B against llama.cpp; tests/qwen2moe_paris.rs",
    ),
};
