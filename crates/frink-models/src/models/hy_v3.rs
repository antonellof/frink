//! `hy_v3`: `src/models/hy-v3.cpp` at the pinned commit.
//!
//! HY V3, a text model (`conversion/hunyuan.py:365`, a `TextModel`):
//! pre-norm GQA over a plain KV cache with NEOX RoPE, then a SwiGLU FFN
//! that is dense or routed per layer.
//!
//! - **A layer is dense when the FILE has no router for it** (`:55-70`
//!   create both sets optional, `:157` branches on `ffn_gate_inp`). No
//!   key says it: the converter writes no `leading_dense_block_count`,
//!   and the graph would not read one
//!   (`MoeFacts::dense_by_router_absence`, `crate::moe_interleave`).
//! - **The selection bias is `blk.N.exp_probs_b`**, with no `.bias`
//!   suffix (`:59`), as the converter names the checkpoint's bare
//!   `expert_bias` (`MoeFacts::selection_bias_tensor`). A file with the
//!   suffixed name fails libllama's tensor count.
//! - **Routing** (`:7-14,167-180`): an absent or NONE
//!   `expert_gating_func` is SIGMOID; `expert_weights_scale` and
//!   `expert_weights_norm` read as optional, absent meaning no scale and
//!   no renormalisation.
//! - **One ungated shared expert on every routed layer** (`:182-191`),
//!   as wide as `expert_shared_feed_forward_length`. Upstream creates its
//!   tensors optional and always runs the FFN: without them it adds
//!   `silu(x)`, a graph no checkpoint means, so a routed layer without
//!   them is refused here.
//! - **Per-head Q and K norms before RoPE**, both REQUIRED (`:52-53,
//!   133-137`); the key, value and rotary widths are one (`:105-106`
//!   assert it).
//! - **Tensors** (`:33-36`): `output.weight` optional, the embedding
//!   standing in for it; `create_tensor_qkv`, so Q, K and V fused or
//!   split with optional biases.
//! - **NextN / MTP blocks** past the trunk are counted in `block_count`
//!   and skipped (`:74-90,119`). Drafting with them (`graph_mtp`,
//!   `:236`) is not implemented: `crate::mtp` refuses `draft-mtp` for
//!   this family by name.
//!
//! Evidence: `tests/hy_v3_graphs.rs`, against libllama.
//!
//! # Evidence notes: `hy_v3`
//!
//! tests/hy_v3_graphs.rs: dense layers 0 and 2 around routed ones, so no
//! leading prefix gives the same model; a shared expert wider than the
//! routed ones, a selection bias that reorders the top-k under its bare
//! name, sigmoid routing from NO gating key with a scale and renormalised
//! weights; the same file with an MTP block appended; a softmax fixture
//! with neither key, no `output.weight` and a dead leading-dense key;
//! refusal fixtures for the suffixed bias and for a missing Q norm, and a
//! 32-step decode.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{ArchFacts, HparamRules, MoeFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::moe_interleave::dense_by_router_absence;
use crate::required_tensors::{layer, missing_required, Required};

const DENSE_ROW: Option<&str> = Some("src/models/hy-v3.cpp:55-70,157");

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        // `:12-14`: NONE (absent or 0) is SIGMOID.
        sigmoid_by_default: true,
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        // `:9`: optional over `false`, so an absent key does not renormalise.
        no_topk_renormalize: true,
        leading_dense_key_is_inert: true,
        dense_by_router_absence: DENSE_ROW,
        selection_bias_tensor: "exp_probs_b",
        ..ArchFacts::DEFAULT.moe
    },
    topology: TopologyFacts {
        reads_nextn: true,
        ..ArchFacts::DEFAULT.topology
    },
    rules: HparamRules {
        load_checks,
        config_checks,
        required_keys: &[
            ("attention.layer_norm_rms_epsilon", "hy-v3.cpp:4"),
            ("expert_feed_forward_length", "hy-v3.cpp:5"),
        ],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["hy_v3"],
    source: "src/models/hy-v3.cpp",
    // `hy_v3` was filed as a deferred multimodal row; upstream has no
    // projector for it and converts it as a text model. NEOX RoPE:
    // `llama_model_rope_type`'s HY_V3 row.
    profile: ArchProfile::gqa_neox("hy_v3"),
    facts: FACTS,
    evidence: Some(
        "tests/hy_v3_graphs.rs: fixtures with dense and routed layers told apart by the router \
         tensor, a shared expert of its own width, `exp_probs_b` and sigmoid or softmax routing, \
         against libllama's logits and a 32-step greedy decode",
    ),
};

/// Created with the trunk's flag 0 (`:52-53`), where the generic loader
/// treats each as optional.
const REQUIRED: &[Required] = &[
    layer("attn_q_norm.weight", "hy-v3.cpp:52"),
    layer("attn_k_norm.weight", "hy-v3.cpp:53"),
];

/// What `load_arch_hparams` and `load_arch_tensors` decide that no table
/// states, beyond the REQUIRED keys.
fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    let gating = file.metadata_u64(&key("expert_gating_func"));
    if !matches!(gating, None | Some(0..=2)) {
        return Some(format!(
            "expert_gating_func {gating:?}: only softmax (1) and sigmoid (2, or none) are \
             served for hy_v3 (hy-v3.cpp:12-14 seed sigmoid for none)"
        ));
    }
    let width = match file.metadata(&key("expert_feed_forward_length")) {
        Some(GgufValue::Array(items)) => items.first().and_then(|v| v.as_u64()),
        v => v.and_then(|v| v.as_u64()),
    };
    if width == Some(0) {
        return Some(format!(
            "`{arch}.expert_feed_forward_length` is 0: hy-v3.cpp:42 then sizes the experts from \
             feed_forward_length / expert_used_count, which no converter relies on and frink \
             does not derive"
        ));
    }
    missing_required(file, arch, n_layers, REQUIRED).or_else(|| {
        (0..n_layers)
            .filter(|&l| !dense_by_router_absence(DENSE_ROW, file, l))
            .flat_map(|l| ["gate", "up", "down"].map(|m| format!("blk.{l}.ffn_{m}_shexp.weight")))
            .find(|name| file.find_tensor(name).is_none())
            .map(|name| {
                format!(
                    "{name} is absent on a routed layer: hy-v3.cpp:182-191 runs the shared \
                     expert whether or not the file has it, which without its matrices adds \
                     silu(x) to the experts; frink refuses rather than compute that"
                )
            })
    })
}

/// `:105-106`: the graph asserts `n_embd_head_v == n_embd_head_k == n_rot`.
/// The generic loader refuses a split K and V width itself.
fn config_checks(_: &dyn TensorSource, config: &crate::ModelConfig) -> Option<String> {
    config.rope_dim.map(|rot| {
        format!(
            "rope.dimension_count {rot} is not the head width {}: hy-v3.cpp:106 asserts they \
             are equal",
            config.head_dim
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    /// Layer 0 dense, layer 1 routed.
    const TENSORS: [&str; 8] = [
        "blk.0.attn_q_norm.weight",
        "blk.0.attn_k_norm.weight",
        "blk.1.attn_q_norm.weight",
        "blk.1.attn_k_norm.weight",
        "blk.1.ffn_gate_inp.weight",
        "blk.1.ffn_gate_shexp.weight",
        "blk.1.ffn_up_shexp.weight",
        "blk.1.ffn_down_shexp.weight",
    ];

    /// The file with key `set` replaced (`None` drops it) and tensor
    /// `drop` left out.
    fn refusal(set: Option<(&str, Option<GgufValue>)>, drop: &str) -> Option<String> {
        let mut keys = vec![
            ("attention.layer_norm_rms_epsilon", GgufValue::F32(1e-5)),
            ("expert_feed_forward_length", GgufValue::U32(16)),
        ];
        if let Some((k, v)) = set {
            keys.retain(|(have, _)| *have != k);
            keys.extend(v.map(|v| (k, v)));
        }
        let tensors: Vec<&str> = TENSORS.into_iter().filter(|t| *t != drop).collect();
        let src = keys
            .into_iter()
            .fold(StubSource::with_tensors(&tensors), |s, (k, v)| {
                s.with_key(&format!("hy_v3.{k}"), v)
            });
        FACTS.rules.refusal(&src, "hy_v3", 2)
    }

    #[test]
    fn a_complete_file_passes_and_a_dense_layer_needs_no_shared_expert() {
        assert_eq!(refusal(None, ""), None);
        let none = ("expert_gating_func", Some(GgufValue::U32(0)));
        assert_eq!(refusal(Some(none), ""), None);
        // Without its router layer 1 is dense, and asks for no shared
        // expert either.
        assert_eq!(refusal(None, "blk.1.ffn_gate_inp.weight"), None);
    }

    #[test]
    fn what_upstream_requires_is_refused_by_name() {
        for (k, line) in FACTS.rules.required_keys {
            let got = refusal(Some((k, None)), "").expect(k);
            assert!(got.contains(line), "{got}");
        }
        for t in [TENSORS[0], TENSORS[3], TENSORS[5], TENSORS[6], TENSORS[7]] {
            let got = refusal(None, t).expect(t);
            assert!(got.contains(&format!("{t} is absent")), "{got}");
        }
        for (k, v, want) in [
            ("expert_gating_func", 3, "Some(3)"),
            ("expert_feed_forward_length", 0, "is 0"),
        ] {
            let got = refusal(Some((k, Some(GgufValue::U32(v)))), "").expect(k);
            assert!(got.contains(want), "{got}");
        }
    }
}
