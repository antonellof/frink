//! `grovemoe`: `src/models/grovemoe.cpp` at the pinned commit.
//!
//! GroveMoE: pre-norm GQA over a plain KV cache with NEOX RoPE, then an
//! FFN of two expert banks behind one router.
//!
//! - **Two banks** (`:51-61,133-170`): `expert_count` ordinary experts,
//!   and one chunk expert for every `experts_per_group` of them, of its
//!   own width (`expert_chunk_feed_forward_length`, else a head's). Both
//!   read the same normed input and take the same routing; the chunk sum
//!   is scaled by `expert_group_scale` and added
//!   (`MoeFacts::chunk_experts`, `crate::chunk_experts`).
//! - **Routing** (`:136-167`): softmax and renormalised weights, both
//!   literals. Nothing reads `expert_gating_func`,
//!   `expert_weights_norm`, `expert_weights_scale`, `expert_shared_count`
//!   or `leading_dense_block_count`, and every layer routes. Upstream
//!   ranks the experts by the sigmoid of their logits and weighs them by
//!   the softmax ([`frink_moe::SelectionRule::SecondSigmoid`]). Both rise
//!   with the logit, and differ where two sigmoids round to one number.
//! - **Per-head Q and K norms before RoPE**, both REQUIRED (`:43-44,
//!   102-110`); the key, value and rotary widths are one (`:74-75`
//!   assert it).
//! - **Tensors** (`:23-27,40`): `output.weight` optional, the
//!   embedding standing in for it; `create_tensor_qkv`, so Q, K and V
//!   fused or split with optional biases.
//! - **`expert_bias`** in a checkpoint is dropped by the converter,
//!   which calls it unused (`conversion/grovemoe.py`), and no tensor of
//!   the graph is its. `experts_per_group` 2 and `expert_group_scale`
//!   0.05 are the converter's literals too.
//!
//! Evidence: `tests/grovemoe_graphs.rs`, against libllama.
//!
//! # Evidence notes: `grovemoe`
//!
//! tests/grovemoe_graphs.rs: three experts a group and three chosen, so
//! chosen experts share a chunk, a chunk width that is neither the
//! experts' nor a head's, and a group scale of 0.7; a file with the
//! chunk width left out, no `output.weight` and every key nothing reads;
//! a file with groups of 41, where the graph's float division sends an
//! expert to the chunk before its own; refusal fixtures, a 32-step
//! decode, and the Q8_0 file on Metal against libllama's Metal.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{ArchFacts, HparamRules, MoeFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::required_tensors::{layer, missing_required, Required};

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        gating_literal: Some(frink_moe::GatingFunction::Softmax),
        leading_dense_key_is_inert: true,
        shared_expert_count_literal: Some((0, "src/models/grovemoe.cpp:48-61")),
        chunk_experts: Some("src/models/grovemoe.cpp:51-61,133-170"),
        selection: frink_moe::SelectionRule::SecondSigmoid,
        ..ArchFacts::DEFAULT.moe
    },
    rules: HparamRules {
        load_checks,
        config_checks,
        required_keys: &[
            ("expert_feed_forward_length", "grovemoe.cpp:4"),
            ("expert_group_scale", "grovemoe.cpp:6"),
            ("experts_per_group", "grovemoe.cpp:7"),
            ("attention.layer_norm_rms_epsilon", "grovemoe.cpp:8"),
        ],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["grovemoe"],
    source: "src/models/grovemoe.cpp",
    // NEOX RoPE: `llama_model_rope_type`'s GROVEMOE row.
    profile: ArchProfile::gqa_neox("grovemoe"),
    facts: FACTS,
    evidence: Some(
        "tests/grovemoe_graphs.rs: fixtures whose chosen experts share a chunk expert, with a \
         chunk width and a group scale of their own and a group size the graph's float \
         division rounds down, against libllama's logits and a 32-step greedy decode, on the \
         CPU and on Metal",
    ),
};

/// Created with flag 0 (`:43-44`), where the generic loader treats each
/// as optional.
const REQUIRED: &[Required] = &[
    layer("attn_q_norm.weight", "grovemoe.cpp:44"),
    layer("attn_k_norm.weight", "grovemoe.cpp:43"),
];

/// What `load_arch_hparams` and `load_arch_tensors` decide that no table
/// states, beyond the REQUIRED keys.
fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let int = |s: &str| file.metadata_u64(&format!("{arch}.{s}")).unwrap_or(0);
    let (experts, used) = (int("expert_count"), int("expert_used_count"));
    if experts == 0 || used == 0 {
        return Some(format!(
            "expert_count {experts} and expert_used_count {used}: grovemoe.cpp:29-30 assert \
             both are above 0"
        ));
    }
    let group = int("experts_per_group");
    if group == 0 || !experts.is_multiple_of(group) {
        return Some(format!(
            "experts_per_group {group} does not divide expert_count {experts}: \
             grovemoe.cpp:31-33 throws"
        ));
    }
    let groups = int("expert_group_count");
    if groups > 1 {
        return Some(format!(
            "expert_group_count {groups}: llama.cpp would mask groups of experts out of both \
             banks' choice, which no grovemoe converter asks for and frink does not run"
        ));
    }
    let width = match file.metadata(&format!("{arch}.expert_feed_forward_length")) {
        Some(GgufValue::Array(items)) => items.first().and_then(|v| v.as_u64()),
        v => v.and_then(|v| v.as_u64()),
    };
    if width == Some(0) {
        return Some(format!(
            "`{arch}.expert_feed_forward_length` is 0: grovemoe.cpp:51 then sizes the experts \
             from feed_forward_length / expert_used_count, which no converter relies on and \
             frink does not derive"
        ));
    }
    missing_required(file, arch, n_layers, REQUIRED)
}

/// `:74-75`: the graph asserts `n_embd_head_v == n_embd_head_k == n_rot`.
/// The generic loader refuses a split K and V width itself.
fn config_checks(_: &dyn TensorSource, config: &crate::ModelConfig) -> Option<String> {
    config.rope_dim.map(|rot| {
        format!(
            "rope.dimension_count {rot} is not the head width {}: grovemoe.cpp:75 asserts they \
             are equal",
            config.head_dim
        )
    })
}
