//! `glm4moe` (GLM-4.5, GLM-4.5-Air, GLM-4.6): `src/models/glm4-moe.cpp`
//! at the pinned commit.
//!
//! - **Sigmoid gating when the file has no key** (`:15-17`), with
//!   `expert_weights_scale` and `expert_weights_norm` read from the file
//!   (`:11-12`). The FFN is otherwise DeepSeek-V3's: a leading dense
//!   block, `exp_probs_b`, a shared expert summed with the routed output.
//! - **The pre-FFN norm is stored as `blk.N.post_attention_norm`**
//!   (`LLM_TENSOR_ATTN_POST_NORM`, created at `:66`, applied before the
//!   FFN at `:225`), with no `ffn_norm`: gpt-oss's slot, and no
//!   post-attention norm site.
//! - **NextN blocks inside `block_count`** (`:32,107-114`), skipped as
//!   llama.cpp skips them (`crate::mtp_blocks`).
//! - Q/K/V biases, the OPTIONAL per-head Q/K RMSNorm before RoPE (the
//!   355B shape) and NEOX RoPE come from the file and the catalog row.
//!
//! Evidence: `tests/glm4moe_graphs.rs`, against libllama.
//!
//! # Evidence notes: `glm4moe`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/glm4moe_graphs.rs: GLM-4.5 / GLM-4.5-Air / GLM-4.6. Plain
//! GQA with Q/K/V biases (`glm4-moe.cpp:62`), an OPTIONAL per-head
//! Q/K RMSNorm before RoPE (`:68-71,175-182`, the 355B variant),
//! NEOX RoPE (llama-model.cpp:2700), and its pre-FFN norm stored as
//! `blk.N.post_attention_norm` with no `ffn_norm` (`:75,215`;
//! `crate::models::glm4moe`). The FFN is
//! DeepSeek-V3's: a leading dense block, sigmoid routing with
//! `exp_probs_b`, `expert_weights_norm` and `expert_weights_scale`
//! read from the file (`:13-17`), a shared expert `n_ff_exp *
//! n_expert_shared` wide (`:96-104`), summed with the routed output
//! (`:252`). NextN blocks inside `block_count` are skipped
//! (`crate::mtp_blocks`). Two fixtures: the 355B shape with the Q/K
//! norms and the Air shape without. A file whose
//! `rope.dimension_sections` declare M-RoPE (a GLM-4.5V text tower)
//! rotates NEOX here, which is what M-RoPE computes on text
//! positions (measured byte-identical; `crate::mrope`).

use super::facts::{ArchFacts, MoeFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::norm_sites::{NormSites, StoredNorm};

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        sigmoid_by_default: true,
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        ..ArchFacts::DEFAULT.moe
    },
    topology: TopologyFacts {
        reads_nextn: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        norm_sites: NormSites {
            ffn: Some(StoredNorm::required(&["post_attention_norm"])),
            post_attn: None,
            ..NormSites::GENERIC
        },
        ..ArchFacts::DEFAULT.tensors
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["glm4moe"],
    source: "src/models/glm4-moe.cpp",
    // Was a `dedicated` refusal on its pre-FFN norm slot; audited
    // now (`crate::models::glm4moe`,
    // tests/glm4moe_graphs.rs). NEOX RoPE: llama-model.cpp:2700
    // (M-RoPE when `rope.dimension_sections` says so, which on
    // text positions is the same rotation; `crate::mrope`).
    profile: ArchProfile::gqa_neox("glm4moe"),
    facts: FACTS,
    evidence: Some("tests/glm4moe_graphs.rs: 355B and Air fixtures against libllama's logits"),
};
