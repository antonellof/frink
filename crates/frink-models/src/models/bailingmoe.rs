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
//! - Note (not changed by this refactor): `:7` reads
//!   `expert_shared_count` as REQUIRED and `:41-46` throws on
//!   `n_expert == 0` or `n_expert_used == 0`; frink does not currently
//!   enforce those checks on `bailingmoe`.
//!
//! Evidence: `tests/one_match_arm_graphs.rs`, against libllama.

use super::facts::{ArchFacts, MoeFacts};
use super::ModelDef;

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        leading_dense_key_is_inert: true,
        ..ArchFacts::DEFAULT.moe
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["bailingmoe"],
    source: "src/models/bailingmoe.cpp",
    facts: FACTS,
    evidence: Some(
        "tests/one_match_arm_graphs.rs: leading_dense_block_count ignored, a fixture against \
         libllama's logits",
    ),
};
