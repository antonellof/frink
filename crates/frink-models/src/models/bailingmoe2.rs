//! `bailingmoe2` (Ling 2.0): `src/models/bailingmoe2.cpp` at the pinned
//! commit.
//!
//! - **Fused unbiased Q/K/V only** (`:46`): creates `attn_qkv.weight`
//!   with no bias (`QkvTensors::Fused(None)`), followed by per-head
//!   Q/K RMSNorm before RoPE (`:49-50,120-129`).
//! - **Honours `leading_dense_block_count`** (`:5,54,153`), unlike
//!   [`super::bailingmoe`], and reads both `expert_weights_scale` and
//!   `expert_weights_norm` (`:9-10,168-169`) beside `expert_gating_func`
//!   (`:11,170`).
//! - **Skips trailing NextN / MTP blocks** (`:35-40,74-82`), subtracting
//!   `nextn_predict_layers` from `block_count` (`reads_nextn`).
//! - **`expert_shared_count` and `expert_gating_func` are REQUIRED**
//!   (`:8,11`), and `:32-33` assert `n_expert > 0` and
//!   `n_expert_used > 0`: a file without either key or with either count
//!   zero (or absent) is refused by name (#650), not defaulted.
//!
//! Evidence: `tests/fixture_away_graphs.rs`, against libllama.
//!
//! # Evidence notes: `bailingmoe2`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! `bailingmoe2` (bailingmoe2.cpp:23-87,111-198): Ling-2.0. The one
//! MoE row in this batch, so the two MoE facts do arise and both are
//! asserted: SIGMOID gating, read from the file's REQUIRED
//! `expert_gating_func` (:11) against frink's softmax default, and
//! `expert_weights_norm` (:10), also read from the file. Its shared
//! expert is `n_ff_shexp * n_expert_shared` wide (:58), not
//! `n_ff_shexp`. Per-head QK norm BEFORE RoPE (:123-135), fused
//! attn_qkv, leading dense layers that llama.cpp really does branch
//! on (:57) -- unlike `bailingmoe`, which reads the same key and
//! ignores it.

use frink_gguf::TensorSource;

use super::facts::{ArchFacts, HparamRules, MoeFacts, TensorFacts, TopologyFacts};
use super::load_throws::zero_expert_refusal;
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::qkv_fused::QkvTensors;

/// `:32-33`, before the layer loop: unconditional.
fn load_checks(file: &dyn TensorSource, arch: &str, _n_layers: usize) -> Option<String> {
    zero_expert_refusal(file, arch, "bailingmoe2.cpp:32-33")
}

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        ..ArchFacts::DEFAULT.moe
    },
    topology: TopologyFacts {
        reads_nextn: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("bailingmoe2.cpp:30"),
        qkv_tensors: QkvTensors::Fused(None),
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        load_checks,
        required_keys: &[
            ("expert_shared_count", "bailingmoe2.cpp:8"),
            ("expert_gating_func", "bailingmoe2.cpp:11"),
        ],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["bailingmoe2"],
    source: "src/models/bailingmoe2.cpp",
    profile: ArchProfile::gqa_neox("bailingmoe2"),
    facts: FACTS,
    evidence: Some(
        "tests/fixture_away_graphs.rs: fused QKV, sigmoid gating, leading dense and QK norm \
         fixture against libllama's logits",
    ),
};
