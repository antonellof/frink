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

use super::facts::{ArchFacts, MoeFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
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
    facts: FACTS,
    evidence: Some("tests/glm4moe_graphs.rs: 355B and Air fixtures against libllama's logits"),
};
