//! `clover_moe` (Clover-35B-A3B): `src/models/clover-moe.cpp` at the
//! pinned commit.
//!
//! [`crate::models::qwen35moe`]'s hybrid, line for line: the gated delta
//! net on the recurrent layers (`crate::gdn`), gated full attention with
//! the gate interleaved inside `attn_q` and per-head QK norm elsewhere,
//! the pre-FFN norm stored as `post_attention_norm`, softmax routing
//! with `norm_w = true` and a shared expert scaled by its own sigmoid
//! gate. What differs, each a row on a served seam:
//!
//! - **The expert width is PER LAYER** (`:9,70,103-104`): the loader
//!   reads `expert_feed_forward_length` with `get_key_or_arr` and
//!   creates layer `il`'s experts at `n_ff_exp(il)`
//!   (`MoeFacts::per_layer_expert_width`, `crate::expert_widths`).
//! - **Which layers recur** (`:22-31`): `attention.recurrent_layers`
//!   when present, else `full_attention_interval`, REQUIRED there and
//!   refused at 0 (`gdn::INTERVAL_RECURRENT_ARCHITECTURES`'s `None`
//!   default), over every layer: there is no MTP block, and
//!   `nextn_predict_layers` is dead.
//! - **The l2 norm's epsilon is a literal** (`:369-370`, `1e-6f`) where
//!   `qwen35moe.cpp` passes the RMS epsilon (`crate::gdn_l2_eps`).
//! - **The shared expert is optional** (`:11-14,106-111`):
//!   `expert_shared_count` REQUIRED; when positive,
//!   `expert_shared_feed_forward_length` REQUIRED and the four shared
//!   tensors created with flag 0; at 0, none.
//! - **Plain NEOX RoPE** (`llama-model.cpp`'s CLOVER_MOE row), no
//!   M-RoPE sections, no MTP, and none of `qwen35`'s fused spellings:
//!   `attn_qkv`, `attn_gate`, `ssm_beta` and `ssm_alpha` are each
//!   REQUIRED on a recurrent layer (`:91-99`).
//!
//! Every other throw in `load_arch_hparams` is a refusal here
//! ([`load_checks`]): unequal K and V head widths (`:5-7`), a layout
//! with no full or no linear layer (`:33-41`) and gated delta net
//! dimensions that do not fit (`:43-47`).
//!
//! Evidence: `tests/clover_moe_graphs.rs`, against libllama.
//!
//! # Evidence notes: `clover_moe`
//!
//! tests/clover_moe_graphs.rs: recurrent and full-attention layers from
//! the interval and from the array, an expert width that differs by
//! layer, a shared expert and a fixture without shared experts (the l2
//! norm's literal is a floor no head of the fixtures reaches, so
//! `crate::gdn_l2_eps`'s unit test holds it, not the logits); refusal
//! fixtures for a missing interval and for an expert tensor that
//! disagrees with its layer's width, and a 32-step decode.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{ArchFacts, HparamRules, MoeFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, MemoryKind, QkNormStyle};

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        per_layer_expert_width: Some("src/models/clover-moe.cpp:9,70,103-104"),
        ..super::qwen35::FACTS.moe
    },
    topology: TopologyFacts {
        // No MTP block: the loader walks `n_layer` alone (`:67`).
        reads_nextn: false,
        ..super::qwen35::FACTS.topology
    },
    rules: HparamRules {
        load_checks,
        required_keys: &[
            ("expert_feed_forward_length", "clover-moe.cpp:9"),
            ("expert_shared_count", "clover-moe.cpp:10"),
            ("attention.layer_norm_rms_epsilon", "clover-moe.cpp:14"),
            ("ssm.conv_kernel", "clover-moe.cpp:16"),
            ("ssm.inner_size", "clover-moe.cpp:17"),
            ("ssm.state_size", "clover-moe.cpp:18"),
            ("ssm.time_step_rank", "clover-moe.cpp:19"),
            ("ssm.group_count", "clover-moe.cpp:20"),
        ],
        ..super::qwen35::FACTS.rules
    },
    ..super::qwen35::FACTS
};

pub const DEF: ModelDef = ModelDef {
    names: &["clover_moe"],
    source: "src/models/clover-moe.cpp",
    // `clover_moe` was NEW CODE in `NEOX_ROPE_TRIAGED` on its per-layer
    // expert width, and is audited now (`crate::models::clover_moe`).
    profile: ArchProfile::gqa_neox("clover_moe")
        .with_family(DecoderFamily::Hybrid)
        .with_memory(MemoryKind::Hybrid)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some(
        "tests/clover_moe_graphs.rs: gated delta net and gated full-attention layers from the \
         interval and from the array, a per-layer expert width, a shared expert or none, \
         against libllama's logits and a 32-step greedy decode",
    ),
};

/// The throws in `load_arch_hparams` / `load_arch_tensors` that no table
/// states, beyond the REQUIRED keys.
fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    let u = |s: &str| file.metadata_u64(&key(s));
    let first = |s: &str| match file.metadata(&key(s)) {
        Some(GgufValue::Array(items)) => items.first().and_then(|v| v.as_u64()),
        Some(v) => v.as_u64(),
        None => None,
    };
    // `:5-7`: the full key and value head widths, each defaulting to
    // `n_embd / n_head`, must be equal.
    let default_width = u("embedding_length")
        .zip(first("attention.head_count").filter(|&h| h > 0))
        .map(|(e, h)| e / h);
    let k = u("attention.key_length").or(default_width);
    let v = u("attention.value_length").or(default_width);
    if let (Some(k), Some(v)) = (k, v) {
        if k != v {
            return Some(format!(
                "attention.key_length {k} and attention.value_length {v} differ; \
                 clover-moe.cpp:5-7 throws"
            ));
        }
    }
    // `:11-13`: the shared width is REQUIRED only with shared experts.
    let shared = u("expert_shared_count").unwrap_or(0) > 0;
    if shared
        && file
            .metadata(&key("expert_shared_feed_forward_length"))
            .is_none()
    {
        return Some(format!(
            "`{arch}.expert_shared_feed_forward_length` is absent with shared experts; \
             clover-moe.cpp:12 reads it as a REQUIRED key"
        ));
    }
    // `:43-47`, the gated delta net's dimensions.
    let (dt_rank, n_group, d_state, d_inner, d_conv) = (
        u("ssm.time_step_rank").unwrap_or(0),
        u("ssm.group_count").unwrap_or(0),
        u("ssm.state_size").unwrap_or(0),
        u("ssm.inner_size").unwrap_or(0),
        u("ssm.conv_kernel").unwrap_or(0),
    );
    if dt_rank == 0
        || n_group == 0
        || d_state == 0
        || dt_rank % n_group != 0
        || d_inner != d_state.saturating_mul(dt_rank)
        || d_conv == 0
    {
        return Some(format!(
            "ssm time_step_rank {dt_rank}, group_count {n_group}, state_size {d_state}, \
             inner_size {d_inner}, conv_kernel {d_conv}: clover-moe.cpp:43-47 throws \
             \"invalid gated delta net dimensions\""
        ));
    }
    // `:22-41`: the layout, which must hold both kinds of layer.
    let mask = match crate::gdn::recurrent_layers(file, arch, n_layers, n_layers) {
        Ok(Some(mask)) => mask.layers,
        Ok(None) => return Some(format!("{arch} has no recurrent-layer rule")),
        Err(e) => return Some(e.to_string()),
    };
    if !mask.iter().any(|&r| r) || mask.iter().all(|&r| r) {
        return Some(
            "the layout has no full-attention layer or no linear one; clover-moe.cpp:33-41 \
             throws \"Clover requires both full and linear attention layers\""
                .to_string(),
        );
    }
    // Created with flag 0 (`:91-99,106-111`), where the generic loader
    // treats some as optional or accepts `qwen35`'s fused spellings.
    for (l, &recurrent) in mask.iter().enumerate() {
        let mut required: Vec<&str> = Vec::new();
        if recurrent {
            required.extend([
                "attn_qkv.weight",
                "attn_gate.weight",
                "ssm_beta.weight",
                "ssm_alpha.weight",
            ]);
        }
        let shexp = [
            "ffn_gate_inp_shexp.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
        ];
        if shared {
            required.extend(shexp);
        } else if let Some(t) = shexp
            .iter()
            .find(|t| file.find_tensor(&format!("blk.{l}.{t}")).is_some())
        {
            return Some(format!(
                "`blk.{l}.{t}` is present with expert_shared_count 0; clover-moe.cpp:106 \
                 creates no shared expert then, so llama.cpp refuses the extra tensor"
            ));
        }
        for t in required {
            let name = format!("blk.{l}.{t}");
            if file.find_tensor(&name).is_none() {
                return Some(format!(
                    "`{name}` is absent; clover-moe.cpp:91-99,106-111 create it as REQUIRED"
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

    const N_LAYERS: usize = 4;

    /// Four layers, the last full attention (interval 4), with a shared
    /// expert, that pass; `set` applied and `drop` left out.
    fn file(set: Set, drop: &[&str]) -> StubSource {
        let mut keys = vec![
            ("embedding_length", Some(GgufValue::U32(32))),
            ("attention.head_count", Some(GgufValue::U32(4))),
            ("expert_feed_forward_length", Some(GgufValue::U32(8))),
            ("expert_shared_count", Some(GgufValue::U32(1))),
            ("expert_shared_feed_forward_length", Some(GgufValue::U32(8))),
            (
                "attention.layer_norm_rms_epsilon",
                Some(GgufValue::F32(1e-5)),
            ),
            ("ssm.conv_kernel", Some(GgufValue::U32(4))),
            ("ssm.inner_size", Some(GgufValue::U32(16))),
            ("ssm.state_size", Some(GgufValue::U32(8))),
            ("ssm.time_step_rank", Some(GgufValue::U32(2))),
            ("ssm.group_count", Some(GgufValue::U32(1))),
            ("full_attention_interval", Some(GgufValue::U32(4))),
        ];
        for (k, v) in set {
            match keys.iter_mut().find(|(have, _)| have == k) {
                Some(slot) => slot.1 = v.clone(),
                None => keys.push((k, v.clone())),
            }
        }
        let mut names = Vec::new();
        for l in 0..N_LAYERS {
            if l != 3 {
                for t in ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"] {
                    names.push(format!("blk.{l}.{t}.weight"));
                }
            }
            for t in [
                "ffn_gate_inp_shexp",
                "ffn_gate_shexp",
                "ffn_up_shexp",
                "ffn_down_shexp",
            ] {
                names.push(format!("blk.{l}.{t}.weight"));
            }
        }
        let names: Vec<&str> = names
            .iter()
            .map(String::as_str)
            .filter(|t| !drop.contains(t))
            .collect();
        let mut src = StubSource::with_tensors(&names);
        for (k, v) in keys {
            if let Some(v) = v {
                src = src.with_key(&format!("clover_moe.{k}"), v);
            }
        }
        src
    }

    fn refusal(src: &StubSource) -> Option<String> {
        FACTS.rules.refusal(src, "clover_moe", N_LAYERS)
    }

    #[test]
    fn a_complete_file_passes() {
        assert_eq!(refusal(&file(&[], &[])), None);
        // The array instead of the interval.
        let array: Set = &[
            ("full_attention_interval", None),
            (
                "attention.recurrent_layers",
                Some(GgufValue::Array(
                    [true, false, true, true].map(GgufValue::Bool).to_vec(),
                )),
            ),
        ];
        // Layer 3 recurs now, and its four tensors are not in the file.
        let got = refusal(&file(array, &[]));
        assert!(
            got.as_deref()
                .is_some_and(|r| r.contains("blk.3.attn_qkv.weight")),
            "{got:?}"
        );
        let mut src = file(array, &[]);
        for t in ["attn_qkv", "attn_gate", "ssm_beta", "ssm_alpha"] {
            src = src.with_shape(
                &format!("blk.3.{t}.weight"),
                &[1, 1],
                frink_gguf::GgmlType::F32,
            );
        }
        assert_eq!(refusal(&src), None);
    }

    /// Every throw in `load_arch_hparams` and every flag-0 tensor the
    /// generic loader would treat as optional, refused by name.
    #[test]
    fn each_throw_upstream_is_a_refusal_here() {
        let mut cases: Vec<(StubSource, &str)> = Vec::new();
        for (k, line) in FACTS.rules.required_keys {
            cases.push((file(&[(k, None)], &[]), line));
        }
        let unshared_with_tensors: Set = &[("expert_shared_count", Some(GgufValue::U32(0)))];
        cases.extend([
            (
                file(&[("attention.value_length", Some(GgufValue::U32(4)))], &[]),
                "clover-moe.cpp:5-7",
            ),
            (
                file(&[("expert_shared_feed_forward_length", None)], &[]),
                "clover-moe.cpp:12",
            ),
            (
                file(&[("ssm.inner_size", Some(GgufValue::U32(24)))], &[]),
                "clover-moe.cpp:43-47",
            ),
            (
                file(
                    &[
                        ("ssm.time_step_rank", Some(GgufValue::U32(3))),
                        ("ssm.inner_size", Some(GgufValue::U32(24))),
                        ("ssm.group_count", Some(GgufValue::U32(2))),
                    ],
                    &[],
                ),
                "clover-moe.cpp:43-47",
            ),
            (
                file(&[("full_attention_interval", Some(GgufValue::U32(0)))], &[]),
                "full_attention_interval",
            ),
            (
                file(&[("full_attention_interval", None)], &[]),
                "clover-moe.cpp:22-24",
            ),
            (
                file(&[("full_attention_interval", Some(GgufValue::U32(1)))], &[]),
                "clover-moe.cpp:33-41",
            ),
            (
                file(&[("full_attention_interval", Some(GgufValue::U32(8)))], &[]),
                "clover-moe.cpp:33-41",
            ),
            (
                file(&[], &["blk.0.ssm_beta.weight"]),
                "`blk.0.ssm_beta.weight` is absent",
            ),
            (
                file(&[], &["blk.2.ffn_gate_inp_shexp.weight"]),
                "`blk.2.ffn_gate_inp_shexp.weight` is absent",
            ),
            (
                file(unshared_with_tensors, &[]),
                "present with expert_shared_count 0",
            ),
        ]);
        for (i, (src, want)) in cases.into_iter().enumerate() {
            let got = refusal(&src);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "case {i}: {got:?} should name {want:?}"
            );
        }
    }
}
