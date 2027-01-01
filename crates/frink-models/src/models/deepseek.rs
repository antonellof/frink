//! `deepseek` (DeepSeek-MoE V1, not the MLA `deepseek2`):
//! `src/models/deepseek.cpp` at the pinned commit.
//!
//! - **Top-k softmax weights are NOT renormalised**: `:152` passes the
//!   literal `norm_w = false` to `build_moe_ffn` (`SOFTMAX` at `:154`),
//!   and `load_arch_hparams` (`:3-15`) never reads `expert_weights_norm`.
//! - **Reads `expert_weights_scale`** (`:8`, passed at `:153`).
//! - **`expert_shared_count` is REQUIRED** (`:7`), and `:50-55` throws
//!   on `n_expert == 0` or `n_expert_used == 0` in the MoE branch, which
//!   every layer past `leading_dense_block_count` takes: such a file is
//!   refused by name (#650). A file whose every layer is dense never
//!   reaches the throw upstream and is not refused for it here.
//!
//! Evidence: `tests/one_match_arm_graphs.rs`, against libllama.
//!
//! # Evidence notes: `deepseek`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/one_match_arm_graphs.rs: five architectures that were
//! triaged ONE MATCH ARM, each admitted with the same evidence
//! qwen3moe has -- a synthetic fixture whose golden logits come from
//! llama.cpp's own graph via libllama, checked on all three forward
//! paths. The arm each one needed is named beside it; every fixture
//! is built so that getting that arm wrong moves the logits by orders
//! of magnitude more than the comparison tolerance.
//!
//! `deepseek` (V1, not the MLA deepseek2): top-k weights are NOT
//! renormalised (deepseek.cpp:145-155 passes norm_w=false and no
//! converter writes expert_weights_norm), so the fixture carries no
//! such key and the answer has to come from
//! `MoeFacts::no_topk_renormalize`.

use frink_gguf::TensorSource;

use super::facts::{ArchFacts, HparamRules, MoeFacts};
use super::load_throws::zero_expert_refusal;
use super::ModelDef;
use crate::arch::ArchProfile;

/// `:50-55`, inside the MoE branch (the `else` of `:43`),
/// so it fires only when some layer is past the dense prefix
/// (`leading_dense_block_count`, OPTIONAL, `:5`).
fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let dense_lead = file
        .metadata_u64(&format!("{arch}.leading_dense_block_count"))
        .unwrap_or(0);
    if (n_layers as u64) <= dense_lead {
        return None;
    }
    zero_expert_refusal(file, arch, "deepseek.cpp:50-55")
}

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        reads_expert_weights_scale: true,
        no_topk_renormalize: true,
        ..ArchFacts::DEFAULT.moe
    },
    rules: HparamRules {
        load_checks,
        required_keys: &[("expert_shared_count", "deepseek.cpp:7")],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["deepseek"],
    source: "src/models/deepseek.cpp",
    profile: ArchProfile::gqa_norm("deepseek"),
    facts: FACTS,
    evidence: Some(
        "tests/one_match_arm_graphs.rs: no top-k renormalisation, a fixture against libllama's \
         logits",
    ),
};
