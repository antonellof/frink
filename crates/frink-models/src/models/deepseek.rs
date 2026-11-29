//! `deepseek` (DeepSeek-MoE V1, not the MLA `deepseek2`):
//! `src/models/deepseek.cpp` at the pinned commit.
//!
//! - **Top-k softmax weights are NOT renormalised**: `:152` passes the
//!   literal `norm_w = false` to `build_moe_ffn` (`SOFTMAX` at `:154`),
//!   and `load_arch_hparams` (`:3-15`) never reads `expert_weights_norm`.
//! - **Reads `expert_weights_scale`** (`:8`, passed at `:153`).
//! - Note (not changed by this refactor): `:7` reads
//!   `expert_shared_count` as REQUIRED and `:50-55` throws on
//!   `n_expert == 0` or `n_expert_used == 0`; frink does not currently
//!   enforce those checks on `deepseek`.
//!
//! Evidence: `tests/one_match_arm_graphs.rs`, against libllama.

use super::facts::{ArchFacts, MoeFacts};
use super::ModelDef;

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        reads_expert_weights_scale: true,
        no_topk_renormalize: true,
        ..ArchFacts::DEFAULT.moe
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["deepseek"],
    source: "src/models/deepseek.cpp",
    facts: FACTS,
    evidence: Some(
        "tests/one_match_arm_graphs.rs: no top-k renormalisation, a fixture against libllama's \
         logits",
    ),
};
