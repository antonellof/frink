//! `k2-horizon`: `src/models/k2-horizon.cpp` at the pinned commit.
//!
//! GQA with per-head QK RMS over a plain KV cache, NEOX RoPE, leading
//! dense layers then routed ones with optional shared experts. Three
//! pieces no other graph here had, each a parameter of a shared seam
//! rather than a body of its own (ADR 0004):
//!
//! - **A grouped RMS norm** (`:5-8,121-134`, at `:239,300,346`): every
//!   site, the final one too, norms the row in
//!   `attention.group_norm_groups` equal slices, each by its own RMS,
//!   then multiplies one full-width weight. `NormFunction::RmsGrouped`
//!   (`crate::norm`), read where [`NormFacts::rms_groups_key`] says; an
//!   absent, zero or single group is the plain RMSNorm, and a count that
//!   does not divide `n_embd` is refused (`:123` asserts it).
//! - **A base-2 softplus attention gate** (`:85,270-290`):
//!   `attn_gate.weight` OPTIONAL, per element, projected from the
//!   attention input and multiplied in before `wo` as
//!   `log2(1 + 2^x)`. `GateAct::Softplus2` (`crate::attn_gate`).
//! - **Value experts** (MoVA, `:25-33,66,76-81,136-207,248`): on every
//!   routed layer of a file that declares
//!   `attention.value_expert_count`, V is a routed sum of
//!   `silu(attn_v_exps[e] · x)` in place of `wv · x`, routed by
//!   `attn_v_gate` (bias optional, selection only) with the FFN
//!   experts' gating, renormalisation and scale. `crate::value_experts`;
//!   such a layer has no `attn_v`.
//!
//! The rest is rows:
//!
//! - **Routing** (`:10-22,304-315`): `expert_gating_func` read, an
//!   absent or NONE key taken as SIGMOID (`:19-21`), softmax and sigmoid
//!   served (the value router aborts on any other, `:145-149`);
//!   `expert_weights_norm` read, default false; `expert_weights_scale`
//!   read, default off; `exp_probs_b` optional; `leading_dense_block_count`
//!   read, and `moe_every_n_layers` read but dead (`:13`, the graph routes
//!   every layer past the dense prefix, `:65,236`).
//! - **Widths** (`:11,90-93,103`): `expert_feed_forward_length` REQUIRED
//!   on a MoE file and positive; frink takes it as one width, so a
//!   per-layer array whose routed entries differ is refused.
//! - **Attention** (`:73-74,212-213,227,253-262`): the QK norms optional,
//!   one distinct `head_dim` row per head (`QkNormStyle::PerHeadDistinct`),
//!   before RoPE; `kq_scale = 1/sqrt(head_dim)`; key and value widths
//!   equal (`:213` asserts it).
//! - **Tensors** (`:56-59`): `output.weight` optional, the embedding
//!   standing in for it.
//!
//! Evidence: `tests/k2_horizon_graphs.rs`, against libllama.
//!
//! # Evidence notes: `k2-horizon`
//!
//! tests/k2_horizon_graphs.rs: a leading dense layer then routed layers
//! whose V comes from value experts, under a grouped RMS norm at every
//! site, a base-2 softplus gate, per-head distinct QK norms and a shared
//! expert. Two fixtures (sigmoid routing with selection biases and a
//! scale, softmax routing renormalised), refusal fixtures for a group
//! count that does not divide the row and for a value bank whose used
//! count exceeds it, and a 32-step decode.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{ArchFacts, HparamRules, MoeFacts, NormFacts, TensorFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, QkNormStyle};

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        // `:19-21`: NONE (absent or 0) is SIGMOID.
        sigmoid_by_default: true,
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        // `:17`: `expert_weights_norm` is read optionally, default false.
        no_topk_renormalize: true,
        value_experts: Some("src/models/k2-horizon.cpp:25-33,66,76-81,136-207,248"),
        ..ArchFacts::DEFAULT.moe
    },
    norm: NormFacts {
        rms_groups_key: Some("k2-horizon.cpp:5-8,121-134"),
        ..ArchFacts::DEFAULT.norm
    },
    tensors: TensorFacts {
        attn_gate: Some(crate::attn_gate::K2_HORIZON),
        // `:73-74`: `{n_embd_head_k, n_head}` and `{n_embd_head_k,
        // n_head_kv}`, one row per head, normed per head at `:255-260`.
        per_head_distinct_qk_norm: true,
        // `:70-71,76-81`: `create_tensor` for each of Q, K and V, no bias.
        qkv_tensors: crate::qkv_fused::QkvTensors::SplitUnbiased,
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        load_checks,
        required_keys: &[("attention.layer_norm_rms_epsilon", "k2-horizon.cpp:4")],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["k2-horizon"],
    source: "src/models/k2-horizon.cpp",
    // `k2-horizon` was NEW CODE in `NEOX_ROPE_TRIAGED` on a grouped
    // RMS norm, a base-2 softplus gate and value experts, and is audited
    // now (`crate::models::k2_horizon`). Distinct per-head QK norms at
    // `{head_dim, n_head}` (`k2-horizon.cpp:73-74,255-260`), plain KV,
    // NEOX (`llama-model.cpp`'s K2_HORIZON row).
    profile: ArchProfile::gqa_neox("k2-horizon").with_qk_norm(QkNormStyle::PerHeadDistinct),
    facts: FACTS,
    evidence: Some(
        "tests/k2_horizon_graphs.rs: fixtures with a leading dense layer then routed layers \
         whose V comes from value experts, under a grouped RMS norm at every site, a base-2 \
         softplus gate, per-head distinct QK norms and a shared expert, against libllama's \
         logits and a 32-step greedy decode",
    ),
};

/// The throws in `load_arch_hparams` / `load_arch_tensors` / the graph
/// that no table states, beyond the REQUIRED keys.
fn load_checks(file: &dyn TensorSource, arch: &str, _n_layers: usize) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    let u = |s: &str| file.metadata_u64(&key(s));
    let count = |s: &str| match file.metadata(&key(s)) {
        Some(GgufValue::Array(items)) => items.first().and_then(|v| v.as_u64()),
        Some(v) => v.as_u64(),
        None => None,
    };
    if count("expert_count").unwrap_or(0) > 0 {
        // `:18-21,145-149`: NONE is SIGMOID; the value router aborts on
        // anything but softmax and sigmoid, and the generic loader serves
        // those two only.
        let gating = u("expert_gating_func");
        if !matches!(gating, None | Some(0..=2)) {
            return Some(format!(
                "expert_gating_func {gating:?}: only softmax (1) and sigmoid (2, or none) are \
                 served for k2-horizon (k2-horizon.cpp:145-149 aborts on any other)"
            ));
        }
        // `:11,90-93`: `get_key_or_arr` REQUIRED, and a routed layer at
        // width 0 throws.
        let dense = u("leading_dense_block_count").unwrap_or(0) as usize;
        match file.metadata(&key("expert_feed_forward_length")) {
            None | Some(GgufValue::U32(0)) | Some(GgufValue::U64(0)) => {
                return Some(format!(
                    "`{arch}.expert_feed_forward_length` is absent or 0; k2-horizon.cpp:11,90-93 \
                     read it REQUIRED and throw on a routed layer without a width"
                ));
            }
            Some(GgufValue::Array(items)) => {
                let routed: Vec<Option<u64>> =
                    items.iter().skip(dense).map(GgufValue::as_u64).collect();
                let first = routed.first().copied().flatten();
                if first.is_none_or(|w| w == 0) || routed.iter().any(|w| *w != first) {
                    return Some(format!(
                        "`{arch}.expert_feed_forward_length` is a per-layer array whose routed \
                         entries are not one positive width; k2-horizon.cpp:90-100 would size \
                         each layer's experts by its own, which frink does not"
                    ));
                }
            }
            Some(_) => {}
        }
    }
    // `:212-213`: `GGML_ASSERT(n_embd_head_v == n_embd_head_k)`, each
    // defaulting to `n_embd / n_head`.
    let n_embd = u("embedding_length");
    let n_head = count("attention.head_count").filter(|&h| h > 0);
    let default_width = n_embd.zip(n_head).map(|(e, h)| e / h);
    let k = u("attention.key_length").or(default_width);
    let v = u("attention.value_length").or(default_width);
    if let (Some(k), Some(v)) = (k, v) {
        if k != v {
            return Some(format!(
                "attention.key_length {k} and attention.value_length {v} differ; \
                 k2-horizon.cpp:212-213 asserts them equal"
            ));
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

    /// A MoE file that passes, with `set` applied.
    fn file(set: Set) -> StubSource {
        let mut keys = vec![
            (
                "attention.layer_norm_rms_epsilon",
                Some(GgufValue::F32(1e-5)),
            ),
            ("embedding_length", Some(GgufValue::U32(32))),
            ("attention.head_count", Some(GgufValue::U32(4))),
            ("expert_count", Some(GgufValue::U32(8))),
            ("expert_used_count", Some(GgufValue::U32(2))),
            ("expert_feed_forward_length", Some(GgufValue::U32(8))),
        ];
        for (k, v) in set {
            match keys.iter_mut().find(|(have, _)| have == k) {
                Some(slot) => slot.1 = v.clone(),
                None => keys.push((k, v.clone())),
            }
        }
        let mut src = StubSource::with_tensors(&[]);
        for (k, v) in keys {
            if let Some(v) = v {
                src = src.with_key(&format!("k2-horizon.{k}"), v);
            }
        }
        src
    }

    #[test]
    fn a_complete_file_passes() {
        assert_eq!(FACTS.rules.refusal(&file(&[]), "k2-horizon", 1), None);
        // A dense file needs no expert width; NONE gating is sigmoid; a
        // per-layer array may differ on the dense prefix.
        for set in [
            &[
                ("expert_count", None),
                ("expert_used_count", None),
                ("expert_feed_forward_length", None),
            ][..],
            &[("expert_gating_func", Some(GgufValue::U32(0)))],
            &[
                ("leading_dense_block_count", Some(GgufValue::U32(1))),
                (
                    "expert_feed_forward_length",
                    Some(GgufValue::Array(vec![
                        GgufValue::U32(0),
                        GgufValue::U32(8),
                        GgufValue::U32(8),
                    ])),
                ),
            ],
        ] {
            assert_eq!(
                FACTS.rules.refusal(&file(set), "k2-horizon", 3),
                None,
                "{set:?}"
            );
        }
    }

    #[test]
    fn each_throw_upstream_is_a_refusal_here() {
        let uneven: Set = &[(
            "expert_feed_forward_length",
            Some(GgufValue::Array(vec![GgufValue::U32(8), GgufValue::U32(4)])),
        )];
        let cases: Vec<(Set, &str)> = vec![
            (
                &[("attention.layer_norm_rms_epsilon", None)],
                "layer_norm_rms_epsilon` is absent; k2-horizon.cpp:4",
            ),
            (
                &[("expert_gating_func", Some(GgufValue::U32(3)))],
                "Some(3)",
            ),
            (
                &[("expert_feed_forward_length", None)],
                "expert_feed_forward_length` is absent or 0",
            ),
            (
                &[("expert_feed_forward_length", Some(GgufValue::U32(0)))],
                "expert_feed_forward_length` is absent or 0",
            ),
            (uneven, "not one positive width"),
            (
                &[("attention.value_length", Some(GgufValue::U32(4)))],
                "k2-horizon.cpp:212-213",
            ),
        ];
        for (i, (set, want)) in cases.into_iter().enumerate() {
            let got = FACTS.rules.refusal(&file(set), "k2-horizon", 2);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "case {i}: {got:?} should name {want:?}"
            );
        }
    }
}
