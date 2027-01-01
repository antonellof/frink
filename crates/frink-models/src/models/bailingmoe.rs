//! `bailingmoe` (Ling 1.x): `src/models/bailingmoe.cpp` at the pinned
//! commit.
//!
//! - **`leading_dense_block_count` is read and ignored** (`:5` reads it
//!   optionally, while `load_arch_tensors` `:39-54` creates router,
//!   routed experts and shared experts unconditionally on every layer
//!   and `graph` `:127-153` has no dense branch). Real Ling checkpoints
//!   write a nonzero count (`conversion/bailingmoe.py:27`), so
//!   `leading_dense_key_is_inert` keeps every layer MoE.
//! - **Reads both `expert_weights_scale` and `expert_weights_norm`**
//!   (`:8-9`, passed to `build_moe_ffn` at `:135-136` with the
//!   `SOFTMAX` literal at `:137`).
//! - **`expert_shared_count` is REQUIRED** (`:7`), and `:41-46` throws
//!   on `n_expert == 0` or `n_expert_used == 0`: a file without the key
//!   or with either count zero (or absent) is refused by name (#650),
//!   not given one shared expert or a default top-k.
//!
//! Evidence: `tests/one_match_arm_graphs.rs`, against libllama.
//!
//! # Evidence notes: `bailingmoe`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `bailingmoe`: llama.cpp reads leading_dense_block_count and never
//! branches on it (bailingmoe.cpp:5 vs :39-54). The fixture sets the
//! key to 1 and ships NO dense FFN on layer 0.

use frink_gguf::TensorSource;

use super::facts::{ArchFacts, HparamRules, MoeFacts};
use super::load_throws::zero_expert_refusal;
use super::ModelDef;
use crate::arch::ArchProfile;

/// `:41-46`, inside the loop over every layer: there is no dense branch,
/// so any file with a layer throws on a zero count.
fn load_checks(file: &dyn TensorSource, arch: &str, _n_layers: usize) -> Option<String> {
    zero_expert_refusal(file, arch, "bailingmoe.cpp:41-46")
}

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        leading_dense_key_is_inert: true,
        ..ArchFacts::DEFAULT.moe
    },
    rules: HparamRules {
        load_checks,
        required_keys: &[("expert_shared_count", "bailingmoe.cpp:7")],
        ..HparamRules::LEGACY
    },
    tensors: super::facts::TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("bailingmoe.cpp:28"),
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["bailingmoe"],
    source: "src/models/bailingmoe.cpp",
    profile: ArchProfile::gqa_norm("bailingmoe"),
    facts: FACTS,
    evidence: Some(
        "tests/one_match_arm_graphs.rs: leading_dense_block_count ignored, a fixture against \
         libllama's logits",
    ),
};
