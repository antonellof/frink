//! `ergo`: `src/models/ergo.cpp` at the pinned commit.
//!
//! A sandwich-normed iSWA decoder whose full layers are NoPE, with
//! leading dense layers and then routed ones. Three pieces no other
//! graph here had, each a parameter of a shared seam (ADR 0004):
//!
//! - **The stream is scaled per channel** (`:45,55,133,180`):
//!   `h = branch + x * scale`, one REQUIRED `{n_embd}` vector per add.
//!   `ResidualForm::StreamScaled` (`crate::residual_form`), the
//!   per-channel add with no branch vector; the fused device stacks keep
//!   such a model on the host.
//! - **Each expert's output is normed with its own weight**
//!   (`:68,161`, `llama-graph.cpp:2802-2816`): RMS, then the expert's
//!   row of `ffn_post_exp_norm` `{n_embd, n_expert}`, before the router
//!   weight; and the shared expert's output is normed by
//!   `ffn_post_shexp_norm` before the two are summed (`:72,170`).
//!   `MoeFacts::expert_norms`, `crate::expert_norms`.
//! - **The expert width is per layer** (`:6,61`): `n_ff_exp(il)`
//!   (`MoeFacts::per_layer_expert_width`, `crate::expert_widths`).
//!
//! The rest is rows:
//!
//! - **The FFN is ungated ReLU-squared everywhere** (`:140-146,148-161,
//!   164-169`): the dense lead layers, the routed experts and the shared
//!   expert (`FfnFacts::relu_sqr`); no `_gate` tensor is created.
//! - **Routing** (`:7-13,148-161`): SIGMOID when `expert_gating_func` is
//!   absent or NONE, `expert_weights_scale` and `expert_weights_norm`
//!   REQUIRED and read, `exp_probs_b` REQUIRED on a routed layer, and
//!   ONE shared expert on every routed layer whatever
//!   `expert_shared_count` says (the graph never reads it,
//!   `MoeFacts::shared_expert_count_literal`).
//! - **The window** (`:20-27`): the width REQUIRED, the pattern a
//!   per-layer array or a period (default 4) with the last layer of each
//!   period full; RoPE on the sliding layers only (`rope_pattern =
//!   is_swa`), at the model's base and scale (`rope.freq_base_swa` is
//!   dead).
//! - **Norms** (`:43-55,103-110,130,136,177`): RMS throughout at the
//!   model's epsilon; per-head Q and K norms, the sandwich's
//!   `post_attention_norm` and `post_ffw_norm`, all REQUIRED.
//! - **Tensors** (`:36`): `output.weight` REQUIRED.
//!
//! Evidence: `tests/ergo_graphs.rs`, against libllama.
//!
//! # Evidence notes: `ergo`
//!
//! tests/ergo_graphs.rs: a leading dense layer, then routed layers with
//! an expert width that differs by layer, each expert's output normed
//! by its own row and the shared expert's by its own norm, joined to a
//! stream scaled per channel, over sliding layers with RoPE and full
//! layers without; a fixture with the sliding pattern from the period
//! default; refusal fixtures for a dense lead longer than the model and
//! for a missing per-expert norm, and a 32-step decode.

use frink_gguf::TensorSource;

use super::facts::{
    ArchFacts, FfnFacts, HparamRules, MoeFacts, SwaFacts, TensorFacts, TopologyFacts,
};
use super::ModelDef;
use crate::arch::{ArchProfile, MemoryKind, QkNormStyle};
use crate::capability::SwaPattern;
use crate::norm_sites::{NormSites, StoredNorm};
use crate::rope_layers::RopeLayers;
use crate::swa_layers::PatternKeyRead;

/// `:25`: `rope_pattern = is_swa_impl`, so the full layers are NoPE.
/// The window is REQUIRED (`:20`), so the rule does not depend on it.
fn rope_layers(_: &str, _: usize, _: bool, _: usize) -> RopeLayers {
    RopeLayers::SlidingOnly
}

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        // `:8,12-14`: absent or NONE is SIGMOID.
        sigmoid_by_default: true,
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        per_layer_expert_width: Some("src/models/ergo.cpp:6,61,66-67"),
        expert_norms: Some("src/models/ergo.cpp:68,72,161,170"),
        shared_expert_count_literal: Some((1, "src/models/ergo.cpp:70-72")),
        ..ArchFacts::DEFAULT.moe
    },
    ffn: FfnFacts {
        relu_sqr: true,
        ..ArchFacts::DEFAULT.ffn
    },
    swa: SwaFacts {
        default_layout: Some(SwaPattern {
            period: 4,
            dense_first: false,
        }),
        window_required: Some("ergo.cpp:20"),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        rope_base_key_unread: Some("ergo.cpp:26-27"),
        pattern_key_read: PatternKeyRead::ArrayThenScalar,
        ..ArchFacts::DEFAULT.swa
    },
    topology: TopologyFacts {
        residual_form: crate::residual_form::ResidualForm::StreamScaled(
            crate::residual_form::ScaleWidth::Channel,
        ),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("ergo.cpp:36"),
        norm_sites: NormSites {
            post_attn: Some(StoredNorm::required(&["post_attention_norm"])),
            post_ffn: Some(StoredNorm::required(&["post_ffw_norm"])),
            ..NormSites::GENERIC
        },
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        rope_layers,
        load_checks,
        required_keys: &[
            ("attention.layer_norm_rms_epsilon", "ergo.cpp:4"),
            ("leading_dense_block_count", "ergo.cpp:5"),
            ("expert_feed_forward_length", "ergo.cpp:6"),
            ("expert_shared_feed_forward_length", "ergo.cpp:7"),
            ("expert_weights_scale", "ergo.cpp:9"),
            ("expert_weights_norm", "ergo.cpp:10"),
            ("attention.sliding_window", "ergo.cpp:20"),
        ],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["ergo"],
    source: "src/models/ergo.cpp",
    // `ergo` was NEW CODE in `NORM_ROPE_TRIAGED` on the stream-scaled
    // residual and the per-expert norms, and is audited now
    // (`crate::models::ergo`). NORM RoPE: `llama_model_rope_type` puts
    // LLM_ARCH_ERGO in the NORM group. Per-head QK norm at `{head_dim}`
    // (`:50-51,109-110`), `iswa` KV (`:92`).
    profile: ArchProfile::gqa_norm("ergo")
        .with_memory(MemoryKind::KvIswa)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some(
        "tests/ergo_graphs.rs: a leading dense layer then routed layers of differing expert \
         widths, each expert's output normed by its own row and the shared expert's by its own \
         norm, joined to a stream scaled per channel, over sliding layers with RoPE and NoPE \
         full layers, against libllama's logits and a 32-step greedy decode",
    ),
};

/// The throws in `load_arch_hparams` / `load_arch_tensors` / the graph
/// that no table states, beyond the REQUIRED keys.
fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    let u = |s: &str| file.metadata_u64(&key(s));
    // `:12-14`: NONE is SIGMOID; the generic loader serves softmax and
    // sigmoid only.
    let gating = u("expert_gating_func");
    if !matches!(gating, None | Some(0..=2)) {
        return Some(format!(
            "expert_gating_func {gating:?}: only softmax (1) and sigmoid (2, or none) are \
             served for ergo (ergo.cpp:12-14 seed sigmoid for none)"
        ));
    }
    let dense = u("leading_dense_block_count").unwrap_or(0) as usize;
    if dense > n_layers {
        return Some(format!(
            "leading_dense_block_count {dense} exceeds the layer count {n_layers}; ergo.cpp:16-18 \
             throws"
        ));
    }
    // `:82-83`: the graph asserts equal K and V head widths.
    let k = u("attention.key_length");
    let v = u("attention.value_length");
    if k != v {
        return Some(format!(
            "attention.key_length {k:?} and attention.value_length {v:?} differ; ergo.cpp:82-83 \
             asserts they are equal"
        ));
    }
    // Every rotated layer takes the graph's `n_rot`, layer 0's
    // (`llama-graph.cpp:1557`), where `ModelConfig::layer_rope` would
    // give a sliding layer `rope.dimension_count_swa`.
    let full = u("rope.dimension_count");
    let swa = u("rope.dimension_count_swa");
    if swa.is_some() && swa != full {
        return Some(format!(
            "rope.dimension_count_swa {swa:?} differs from rope.dimension_count {full:?}: \
             ergo.cpp:114-115 rotate every sliding layer at layer 0's width"
        ));
    }
    // Created with flag 0 (`:50-51,64,70-71`), where the generic loader
    // treats each as optional; the two expert norms are
    // `crate::expert_norms`'s to refuse.
    for l in 0..n_layers {
        let mut required = vec!["attn_q_norm.weight", "attn_k_norm.weight"];
        if l >= dense {
            required.extend([
                "exp_probs_b.bias",
                "ffn_up_shexp.weight",
                "ffn_down_shexp.weight",
            ]);
        }
        for t in required {
            let name = format!("blk.{l}.{t}");
            if file.find_tensor(&name).is_none() {
                return Some(format!(
                    "`{name}` is absent; ergo.cpp:50-72 create it as REQUIRED"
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
    use frink_gguf::GgufValue;

    /// Keys to replace, add, or (`None`) drop.
    type Set<'a> = &'a [(&'a str, Option<GgufValue>)];

    const TENSORS: [&str; 7] = [
        "blk.0.attn_q_norm.weight",
        "blk.0.attn_k_norm.weight",
        "blk.1.attn_q_norm.weight",
        "blk.1.attn_k_norm.weight",
        "blk.1.exp_probs_b.bias",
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
            ("leading_dense_block_count", Some(GgufValue::U32(1))),
            ("expert_feed_forward_length", Some(GgufValue::U32(8))),
            ("expert_shared_feed_forward_length", Some(GgufValue::U32(8))),
            ("expert_weights_scale", Some(GgufValue::F32(2.5))),
            ("expert_weights_norm", Some(GgufValue::Bool(true))),
            ("attention.sliding_window", Some(GgufValue::U32(4))),
        ];
        for (k, v) in set {
            match keys.iter_mut().find(|(have, _)| have == k) {
                Some(slot) => slot.1 = v.clone(),
                None => keys.push((k, v.clone())),
            }
        }
        let tensors: Vec<&str> = TENSORS
            .iter()
            .copied()
            .filter(|t| !drop.contains(t))
            .collect();
        let mut src = StubSource::with_tensors(&tensors);
        for (k, v) in keys {
            if let Some(v) = v {
                src = src.with_key(&format!("ergo.{k}"), v);
            }
        }
        src
    }

    #[test]
    fn a_complete_file_passes() {
        let rules = FACTS.rules;
        assert_eq!(rules.refusal(&file(&[], &[]), "ergo", 2), None);
        let none: Set = &[("expert_gating_func", Some(GgufValue::U32(0)))];
        assert_eq!(rules.refusal(&file(none, &[]), "ergo", 2), None);
        // The dense layer has no routed tensors to ask for.
        let all_routed: Set = &[("leading_dense_block_count", Some(GgufValue::U32(0)))];
        assert!(rules
            .refusal(&file(all_routed, &[]), "ergo", 2)
            .is_some_and(|r| r.contains("blk.0.exp_probs_b.bias")));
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
                    &[("leading_dense_block_count", Some(GgufValue::U32(3)))],
                    &[],
                ),
                "ergo.cpp:16-18",
            ),
            (
                file(&[("attention.value_length", Some(GgufValue::U32(4)))], &[]),
                "ergo.cpp:82-83",
            ),
            (
                file(
                    &[("rope.dimension_count_swa", Some(GgufValue::U32(4)))],
                    &[],
                ),
                "ergo.cpp:114-115",
            ),
        ]);
        for t in TENSORS {
            cases.push((file(&[], &[t]), t));
        }
        for (i, (src, want)) in cases.into_iter().enumerate() {
            let got = FACTS.rules.refusal(&src, "ergo", 2);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "case {i}: {got:?} should name {want:?}"
            );
        }
    }
}
