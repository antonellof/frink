//! `minicpm5_moe`: `src/models/minicpm5-moe.cpp` at the pinned commit.
//!
//! GQA over a plain KV cache with NEOX RoPE (`llama-model.cpp`'s
//! MINICPM5_MOE row), leading dense layers then routed ones with a
//! shared expert. No piece is new; each is a row on a served seam:
//!
//! - **A per-element sigmoid gate on the attention output**
//!   ([`crate::attn_gate::MINICPM5_MOE`], `:50,119,133-140`): projected
//!   from the attention input by its own REQUIRED `attn_gate` tensor and
//!   multiplied in before `wo`. [`crate::attn_gate::AFMOE`]'s corner.
//! - **Routing** (`:12-18,159-171`): `expert_weights_scale` and
//!   `expert_weights_norm` REQUIRED and read; `expert_gating_func`
//!   optional, an absent or NONE key taken as SIGMOID (`:14-18`), and
//!   the converter writes none (`conversion/minicpm.py:74-83`).
//!   `exp_probs_b` REQUIRED on every routed layer (`:58`).
//! - **Leading dense layers** (`:9,55,72-77`), `leading_dense_block_count`
//!   REQUIRED.
//! - **A shared expert** (`:11,65-71,174-186`), `expert_shared_count`
//!   REQUIRED, the shared FFN `n_ff_exp * n_expert_shared` wide and its
//!   three tensors REQUIRED when the count is positive.
//! - **Widths** (`:4-6,10,37`): `expert_feed_forward_length` REQUIRED;
//!   every layer's experts are created at layer 0's entry
//!   (`hparams.n_ff_exp()`), so a per-layer array whose entries differ
//!   is refused by the loader. Key and value head widths equal (`:4`
//!   throws).
//! - **Tensors** (`:30-34`): `output.weight` optional, the embedding
//!   standing in for it. No QK norm, no post norms, no window.
//!
//! Evidence: `tests/minicpm5_moe_graphs.rs`, against libllama.
//!
//! # Evidence notes: `minicpm5_moe`
//!
//! tests/minicpm5_moe_graphs.rs: a leading dense layer then routed
//! layers with a shared expert, a wide per-element sigmoid gate on every
//! layer, `exp_probs_b` drawn to reorder the top-k, sigmoid routing from
//! NO gating key with a scale and renormalised weights, and a softmax
//! fixture with no scale, no renormalisation and no `output.weight`; a
//! refusal fixture without a routed layer's `exp_probs_b`, and a 32-step
//! decode.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{ArchFacts, HparamRules, MoeFacts, TensorFacts};
use super::ModelDef;
use crate::arch::ArchProfile;

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        // `:14-18`: NONE (absent or 0) is SIGMOID.
        sigmoid_by_default: true,
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        ..ArchFacts::DEFAULT.moe
    },
    tensors: TensorFacts {
        attn_gate: Some(crate::attn_gate::MINICPM5_MOE),
        // `create_tensor_qkv(..., 0)` (`:46`): split Q/K/V, no bias.
        qkv_tensors: crate::qkv_fused::QkvTensors::SplitUnbiased,
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        load_checks,
        required_keys: &[
            ("attention.layer_norm_rms_epsilon", "minicpm5-moe.cpp:8"),
            ("leading_dense_block_count", "minicpm5-moe.cpp:9"),
            ("expert_feed_forward_length", "minicpm5-moe.cpp:10"),
            ("expert_shared_count", "minicpm5-moe.cpp:11"),
            ("expert_weights_scale", "minicpm5-moe.cpp:12"),
            ("expert_weights_norm", "minicpm5-moe.cpp:13"),
        ],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["minicpm5_moe"],
    source: "src/models/minicpm5-moe.cpp",
    // `minicpm5_moe` was ONE MATCH ARM in `NEOX_ROPE_TRIAGED` on the
    // attention gate row and the routing keys, and is audited now
    // (`crate::models::minicpm5_moe`). No QK norm, plain KV, NEOX
    // (`llama-model.cpp`'s MINICPM5_MOE row).
    profile: ArchProfile::gqa_neox("minicpm5_moe"),
    facts: FACTS,
    evidence: Some(
        "tests/minicpm5_moe_graphs.rs: fixtures with a leading dense layer then routed layers \
         with a shared expert, a per-element sigmoid attention gate, `exp_probs_b` and sigmoid \
         or softmax routing, against libllama's logits and a 32-step greedy decode",
    ),
};

/// The throws in `load_arch_hparams` / `load_arch_tensors` that no table
/// states, beyond the REQUIRED keys.
fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    let u = |s: &str| file.metadata_u64(&key(s));
    let count = |s: &str| match file.metadata(&key(s)) {
        Some(GgufValue::Array(items)) => items.first().and_then(|v| v.as_u64()),
        Some(v) => v.as_u64(),
        None => None,
    };
    // `:14-18`: NONE is SIGMOID; the generic loader serves softmax and
    // sigmoid only.
    let gating = u("expert_gating_func");
    if !matches!(gating, None | Some(0..=2)) {
        return Some(format!(
            "expert_gating_func {gating:?}: only softmax (1) and sigmoid (2, or none) are \
             served for minicpm5_moe (minicpm5-moe.cpp:14-18 seed sigmoid for none)"
        ));
    }
    // `:10,37,61-63`: every routed layer's experts are created at layer
    // 0's width, so a zero one does not load.
    if count("expert_feed_forward_length") == Some(0) {
        return Some(format!(
            "`{arch}.expert_feed_forward_length` is 0; minicpm5-moe.cpp:37,61-63 create every \
             expert at that width"
        ));
    }
    // `:4-6`: the full key and value head widths, each defaulting to
    // `n_embd / n_head`, must be equal.
    let n_embd = u("embedding_length");
    let n_head = count("attention.head_count").filter(|&h| h > 0);
    let default_width = n_embd.zip(n_head).map(|(e, h)| e / h);
    let k = u("attention.key_length").or(default_width);
    let v = u("attention.value_length").or(default_width);
    if let (Some(k), Some(v)) = (k, v) {
        if k != v {
            return Some(format!(
                "attention.key_length {k} and attention.value_length {v} differ; \
                 minicpm5-moe.cpp:4-6 throws"
            ));
        }
    }
    // Created with flag 0 on every routed layer (`:58,65-70`), where the
    // generic loader treats each as optional.
    let dense = u("leading_dense_block_count").unwrap_or(0) as usize;
    let shared = u("expert_shared_count").unwrap_or(0) > 0;
    for l in dense..n_layers {
        let mut required = vec!["exp_probs_b.bias"];
        if shared {
            required.extend([
                "ffn_gate_shexp.weight",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ]);
        }
        for t in required {
            let name = format!("blk.{l}.{t}");
            if file.find_tensor(&name).is_none() {
                return Some(format!(
                    "`{name}` is absent; minicpm5-moe.cpp:58,65-70 create it as REQUIRED on a \
                     routed layer"
                ));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    /// Keys to replace, add, or (`None`) drop.
    type Set<'a> = &'a [(&'a str, Option<GgufValue>)];

    const ROUTED_TENSORS: [&str; 4] = [
        "blk.1.exp_probs_b.bias",
        "blk.1.ffn_gate_shexp.weight",
        "blk.1.ffn_up_shexp.weight",
        "blk.1.ffn_down_shexp.weight",
    ];

    /// A two-layer file (one dense, one routed) that passes, with `set`
    /// applied and `drop` left out of its tensors.
    fn file(set: Set, drop: &[&str]) -> StubSource {
        let mut keys = vec![
            (
                "attention.layer_norm_rms_epsilon",
                Some(GgufValue::F32(1e-5)),
            ),
            ("embedding_length", Some(GgufValue::U32(32))),
            ("attention.head_count", Some(GgufValue::U32(4))),
            ("leading_dense_block_count", Some(GgufValue::U32(1))),
            ("expert_feed_forward_length", Some(GgufValue::U32(8))),
            ("expert_shared_count", Some(GgufValue::U32(1))),
            ("expert_weights_scale", Some(GgufValue::F32(2.5))),
            ("expert_weights_norm", Some(GgufValue::Bool(true))),
        ];
        for (k, v) in set {
            match keys.iter_mut().find(|(have, _)| have == k) {
                Some(slot) => slot.1 = v.clone(),
                None => keys.push((k, v.clone())),
            }
        }
        let tensors: Vec<&str> = ROUTED_TENSORS
            .iter()
            .copied()
            .filter(|t| !drop.contains(t))
            .collect();
        let mut src = StubSource::with_tensors(&tensors);
        for (k, v) in keys {
            if let Some(v) = v {
                src = src.with_key(&format!("minicpm5_moe.{k}"), v);
            }
        }
        src
    }

    #[test]
    fn a_complete_file_passes() {
        let rules = FACTS.rules;
        assert_eq!(rules.refusal(&file(&[], &[]), "minicpm5_moe", 2), None);
        // NONE gating is sigmoid; without shared experts their tensors
        // are not created.
        let none: Set = &[("expert_gating_func", Some(GgufValue::U32(0)))];
        assert_eq!(rules.refusal(&file(none, &[]), "minicpm5_moe", 2), None);
        let unshared: Set = &[("expert_shared_count", Some(GgufValue::U32(0)))];
        assert_eq!(
            rules.refusal(&file(unshared, &ROUTED_TENSORS[1..]), "minicpm5_moe", 2),
            None
        );
    }

    #[test]
    fn each_throw_upstream_is_a_refusal_here() {
        let mut cases: Vec<(StubSource, &str)> = Vec::new();
        for (k, line) in FACTS.rules.required_keys {
            cases.push((file(&[(k, None)], &[]), line));
        }
        cases.extend([
            (
                file(&[("expert_gating_func", Some(GgufValue::U32(3)))], &[]),
                "Some(3)",
            ),
            (
                file(
                    &[("expert_feed_forward_length", Some(GgufValue::U32(0)))],
                    &[],
                ),
                "expert_feed_forward_length` is 0",
            ),
            (
                file(&[("attention.value_length", Some(GgufValue::U32(4)))], &[]),
                "minicpm5-moe.cpp:4-6",
            ),
            (
                file(&[], &["blk.1.exp_probs_b.bias"]),
                "`blk.1.exp_probs_b.bias` is absent",
            ),
            (
                file(&[], &["blk.1.ffn_down_shexp.weight"]),
                "`blk.1.ffn_down_shexp.weight` is absent",
            ),
        ]);
        for (i, (src, want)) in cases.into_iter().enumerate() {
            let got = FACTS.rules.refusal(&src, "minicpm5_moe", 2);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "case {i}: {got:?} should name {want:?}"
            );
        }
    }
}
