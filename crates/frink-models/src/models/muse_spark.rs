//! `muse-spark`: `src/models/muse-spark.cpp` at the pinned commit.
//!
//! `muse-glimmer`'s attention (a weightless RMS on the embeddings, QK
//! RMS, a per-element sigmoid gate, NoPE full layers, `logit_scale` and
//! a final softcap) over an iSWA cache, with every layer routed through
//! a latent MoE. Three pieces no other graph here had, each a parameter
//! of a shared seam rather than a body of its own (ADR 0004):
//!
//! - **The residual is a per-channel mix** (`:54-55,59-60,153-155,
//!   195-197`): `h = x * alpha + branch * beta`, the four `{n_embd}`
//!   vectors per layer REQUIRED. `ResidualForm::PerChannel`
//!   (`crate::residual_form`), which every host body's residual add
//!   takes through `ModelConfig::residual_add`; the fused device stacks
//!   keep such a model on the host.
//! - **Norms in two new orders and one new place** (`:129-133,145,
//!   191-192`, `crate::post_norm`): each attention head normed with no
//!   weight before the gate, the attention branch normed with no weight
//!   after `wo`, and the FFN branch multiplied by `ffn_post_norm` BEFORE
//!   its RMS. `BlockNorms::MUSE_SPARK`; there is no
//!   `post_attention_norm` tensor, and a file with one is refused (it is
//!   one tensor more than libllama's loader creates).
//! - **Norms on either side of the latent experts** (`:70-71,165,184`,
//!   `crate::moe_latent`): `ffn_pre_exp_norm` on the experts' operand
//!   after `ffn_latent_down`, and `build_moe_ffn`'s `post_exp_norm` (the
//!   weight, then a weightless RMS) on each expert's output before its
//!   router weight. `MoeFacts::latent_norms`.
//!
//! The rest is rows:
//!
//! - **Epsilons** (`:4-5`): `post_norm_epsilon` REQUIRED and read
//!   (`NormFacts::post_norm_eps_key`), at the post-attention norm, the
//!   post-FFN norm and each expert's output norm; the model's RMS
//!   epsilon everywhere else, the head norm included (`:131`).
//! - **The window** (`:6-7,16-18`): the width, `rope.freq_base_swa` and
//!   the per-layer bool ARRAY all REQUIRED; RoPE on the sliding layers
//!   only ([`rope_layers`]) at that base and unscaled (the SWA scale
//!   keeps `llama-hparams.h:173`'s 1).
//! - **Routing** (`:11-13,64-65,172-184`): every layer routed, the
//!   router reading the full-width normed input (`:169`),
//!   `expert_gating_func`, `expert_weights_norm` and
//!   `expert_weights_scale` REQUIRED and read, `exp_probs_b` REQUIRED.
//! - **Logits** (`:8-9,211-217`): `logit_scale` and
//!   `final_logit_softcapping` REQUIRED; a zero cap is off.
//! - **Tensors** (`:32-75`): QK norms, the gate, `post_ffw_norm` and
//!   `output.weight` REQUIRED.
//!
//! Evidence: `tests/muse_spark_graphs.rs`, against libllama.
//!
//! # Evidence notes: `muse-spark`
//!
//! tests/muse_spark_graphs.rs: every layer routed through latent
//! experts normed on both sides, joined to the stream by the
//! per-channel residual, with heads normed before a sigmoid gate, a
//! weightless post-attention norm, a weight-first post-FFN norm and
//! NoPE full layers. Two fixtures (sigmoid routing unnormalised and
//! scaled, softmax normalised), two refusal fixtures and a 32-step
//! decode. The residual vectors are drawn as the converter resolves a
//! gate: drawn uniformly apart, they conditioned the stream badly
//! enough that frink's own decode and prefill parted by 8e-5.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{
    ArchFacts, HparamRules, MoeFacts, NormFacts, ScalingFacts, SwaFacts, TensorFacts, TopologyFacts,
};
use super::load_throws::{softcap_refusal, zero_expert_refusal};
use super::ModelDef;
use crate::arch::{ArchProfile, MemoryKind, QkNormStyle};
use crate::rope_layers::RopeLayers;
use crate::scalar_multipliers::MultiplierSupport;
use crate::swa_layers::PatternKeyRead;

/// `muse-spark.cpp:18`: `rope_pattern = is_swa_impl`, so the sliding
/// layers rotate and the full ones are NoPE.
pub fn rope_layers(_arch: &str, _n_layers: usize, _window: bool, _dense: usize) -> RopeLayers {
    RopeLayers::SlidingOnly
}

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        // Every layer routes (`:62-75`); the graph never reads the key.
        leading_dense_key_is_inert: true,
        latent: Some("src/models/muse-spark.cpp:10,29,67-68,162,187"),
        latent_norms: Some("src/models/muse-spark.cpp:70-71,165,184"),
        ..ArchFacts::DEFAULT.moe
    },
    swa: SwaFacts {
        window_required: Some("muse-spark.cpp:6"),
        rope_base_required: Some("muse-spark.cpp:7"),
        pattern_key_read: PatternKeyRead::PerLayerBool,
        ..ArchFacts::DEFAULT.swa
    },
    norm: NormFacts {
        post_norm_eps_key: Some("muse-spark.cpp:5"),
        block_norms: crate::post_norm::BlockNorms::MUSE_SPARK,
        ..ArchFacts::DEFAULT.norm
    },
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::COHERE2,
        logit_softcap: true,
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        residual_form: crate::residual_form::ResidualForm::PerChannel,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("muse-spark.cpp:34"),
        attn_gate: Some(crate::attn_gate::MUSE_SPARK),
        weightless_embedding_norm: true,
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        rope_layers,
        load_checks,
        required_keys: &[
            ("attention.layer_norm_rms_epsilon", "muse-spark.cpp:4"),
            ("post_norm_epsilon", "muse-spark.cpp:5"),
            ("attention.sliding_window", "muse-spark.cpp:6"),
            ("rope.freq_base_swa", "muse-spark.cpp:7"),
            ("final_logit_softcapping", "muse-spark.cpp:8"),
            ("logit_scale", "muse-spark.cpp:9"),
            ("moe_latent_size", "muse-spark.cpp:10"),
            ("expert_weights_scale", "muse-spark.cpp:11"),
            ("expert_gating_func", "muse-spark.cpp:12"),
            ("expert_weights_norm", "muse-spark.cpp:13"),
            ("attention.sliding_window_pattern", "muse-spark.cpp:17"),
        ],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["muse-spark"],
    source: "src/models/muse-spark.cpp",
    // `muse-spark` was NEW CODE in `NORM_ROPE_TRIAGED` on a per-channel
    // residual and a latent MoE normed on both sides, and is audited now
    // (`crate::models::muse_spark`). NORM RoPE: `llama_model_rope_type`
    // puts LLM_ARCH_MUSE_SPARK in the NORM group, which
    // `tests/rope_layout.rs` pins. Per-head QK norm at `{head_dim}`
    // (`muse-spark.cpp:47-48,113-114`), `iswa` KV (`:91`).
    profile: ArchProfile::gqa_norm("muse-spark")
        .with_memory(MemoryKind::KvIswa)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some(
        "tests/muse_spark_graphs.rs: a fixture whose every layer routes through latent experts \
         normed on both sides, joined to the stream by the per-channel residual, with heads \
         normed before a sigmoid gate, a weightless post-attention norm, a weight-first \
         post-FFN norm and NoPE full layers, against libllama's logits and a 32-step greedy \
         decode",
    ),
};

/// The throws in `load_arch_hparams` / `load_arch_tensors` / the graph
/// that no table states, beyond the REQUIRED keys.
fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    // `:12,172-184`: `build_moe_ffn`'s switch aborts on NONE (0), and the
    // generic loader here serves softmax (1) and sigmoid (2) only.
    let gating = file.metadata_u64(&key("expert_gating_func"));
    if !matches!(gating, None | Some(1..=2)) {
        return Some(format!(
            "expert_gating_func {gating:?}: only softmax (1) and sigmoid (2) are served for \
             muse-spark (llama-graph.cpp aborts on none, 0)"
        ));
    }
    // `:10,29,67-75`: the latent width and the expert width size every
    // routed tensor, so a zero one does not load upstream.
    if file.metadata_u64(&key("moe_latent_size")) == Some(0) {
        return Some(format!(
            "`{arch}.moe_latent_size` is 0; muse-spark.cpp:29,67-75 size the latent tensors \
             by it"
        ));
    }
    // `:14,30`: read optional per layer, but every layer's experts are
    // created at layer 0's width, so a file without it (width 0) does
    // not load, and one whose layers differ is one frink would size
    // per layer.
    match file.metadata(&key("expert_feed_forward_length")) {
        None | Some(GgufValue::U32(0)) | Some(GgufValue::U64(0)) => {
            return Some(format!(
                "`{arch}.expert_feed_forward_length` is absent or 0; muse-spark.cpp:30,73-75 \
                 create every expert at that width"
            ));
        }
        Some(GgufValue::Array(items)) => {
            let first = items.first().and_then(|v| v.as_u64());
            if first.is_none_or(|w| w == 0) || items.iter().any(|v| v.as_u64() != first) {
                return Some(format!(
                    "`{arch}.expert_feed_forward_length` is a per-layer array that is not one \
                     positive width; muse-spark.cpp:30,73-75 create every layer's experts at \
                     layer 0's"
                ));
            }
        }
        Some(_) => {}
    }
    if let Some(reason) = zero_expert_refusal(file, arch, "muse-spark.cpp:64-75") {
        return Some(reason);
    }
    if let Some(reason) = softcap_refusal(file, arch, "muse-spark.cpp", "muse-spark.cpp:213-217") {
        return Some(reason);
    }
    // `:81-82`: `GGML_ASSERT(n_embd_head == n_embd_head_k())`, the value
    // width read first.
    let u = |s: &str| file.metadata_u64(&key(s));
    if let (Some(k), Some(v)) = (u("attention.key_length"), u("attention.value_length")) {
        if k != v {
            return Some(format!(
                "attention.key_length {k} and attention.value_length {v} differ; \
                 muse-spark.cpp:81-82 asserts them equal"
            ));
        }
    }
    // Created with flag 0 (`:47-48,58,65`), where the generic loader
    // treats each as optional. The gate, the residual vectors and the
    // latent norms are refused by their own loaders.
    for l in 0..n_layers {
        for t in [
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "post_ffw_norm.weight",
            "exp_probs_b.bias",
        ] {
            let name = format!("blk.{l}.{t}");
            if file.find_tensor(&name).is_none() {
                return Some(format!(
                    "`{name}` is absent; muse-spark.cpp:47-48,58,65 creates it as REQUIRED"
                ));
            }
        }
        // `:145`: the post-attention norm has no weight, and the loader
        // creates none, so libllama refuses a file carrying one (one
        // tensor more than it created).
        let name = format!("blk.{l}.post_attention_norm.weight");
        if file.find_tensor(&name).is_some() {
            return Some(format!(
                "`{name}` is present; muse-spark.cpp:36-76 create no such tensor and :145 \
                 norms the attention branch with no weight"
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

    /// A one-layer file that passes, with `set` applied.
    fn file(set: Set, extra_tensors: &[&str]) -> StubSource {
        let mut keys = vec![
            (
                "attention.layer_norm_rms_epsilon",
                Some(GgufValue::F32(1e-5)),
            ),
            ("post_norm_epsilon", Some(GgufValue::F32(1e-5))),
            ("attention.sliding_window", Some(GgufValue::U32(3))),
            ("rope.freq_base_swa", Some(GgufValue::F32(20.0))),
            ("final_logit_softcapping", Some(GgufValue::F32(30.0))),
            ("logit_scale", Some(GgufValue::F32(0.5))),
            ("moe_latent_size", Some(GgufValue::U32(16))),
            ("expert_weights_scale", Some(GgufValue::F32(2.0))),
            ("expert_gating_func", Some(GgufValue::U32(2))),
            ("expert_weights_norm", Some(GgufValue::Bool(true))),
            ("expert_feed_forward_length", Some(GgufValue::U32(8))),
            ("expert_count", Some(GgufValue::U32(8))),
            ("expert_used_count", Some(GgufValue::U32(2))),
            (
                "attention.sliding_window_pattern",
                Some(GgufValue::Array(vec![GgufValue::Bool(true)])),
            ),
        ];
        for (k, v) in set {
            match keys.iter_mut().find(|(have, _)| have == k) {
                Some(slot) => slot.1 = v.clone(),
                None => keys.push((k, v.clone())),
            }
        }
        let mut tensors = vec![
            "blk.0.attn_q_norm.weight",
            "blk.0.attn_k_norm.weight",
            "blk.0.post_ffw_norm.weight",
            "blk.0.exp_probs_b.bias",
        ];
        tensors.extend_from_slice(extra_tensors);
        let mut src = StubSource::with_tensors(&tensors);
        for (k, v) in keys {
            if let Some(v) = v {
                src = src.with_key(&format!("muse-spark.{k}"), v);
            }
        }
        src
    }

    #[test]
    fn a_complete_file_passes() {
        assert_eq!(FACTS.rules.refusal(&file(&[], &[]), "muse-spark", 1), None);
        // A zero cap is off upstream (`:213`), not a throw.
        let set: Set = &[("final_logit_softcapping", Some(GgufValue::F32(0.0)))];
        assert_eq!(FACTS.rules.refusal(&file(set, &[]), "muse-spark", 1), None);
    }

    #[test]
    fn each_throw_upstream_is_a_refusal_here() {
        let uneven_ff: Set = &[(
            "expert_feed_forward_length",
            Some(GgufValue::Array(vec![GgufValue::U32(8), GgufValue::U32(4)])),
        )];
        let uneven_ff = &uneven_ff.to_vec()[..];
        let cases: Vec<(Set, &[&str], &str)> = vec![
            (
                &[("post_norm_epsilon", None)],
                &[],
                "post_norm_epsilon` is absent; muse-spark.cpp:5",
            ),
            (
                &[("rope.freq_base_swa", None)],
                &[],
                "rope.freq_base_swa` is absent; muse-spark.cpp:7",
            ),
            (
                &[("final_logit_softcapping", None)],
                &[],
                "final_logit_softcapping` is absent; muse-spark.cpp:8",
            ),
            (
                &[("logit_scale", None)],
                &[],
                "logit_scale` is absent; muse-spark.cpp:9",
            ),
            (
                &[("expert_gating_func", None)],
                &[],
                "expert_gating_func` is absent; muse-spark.cpp:12",
            ),
            (
                &[("expert_weights_norm", None)],
                &[],
                "expert_weights_norm` is absent; muse-spark.cpp:13",
            ),
            (
                &[("attention.sliding_window_pattern", None)],
                &[],
                "sliding_window_pattern` is absent; muse-spark.cpp:17",
            ),
            (
                &[("expert_gating_func", Some(GgufValue::U32(0)))],
                &[],
                "aborts on none",
            ),
            (
                &[("expert_gating_func", Some(GgufValue::U32(4)))],
                &[],
                "Some(4)",
            ),
            (
                &[("moe_latent_size", Some(GgufValue::U32(0)))],
                &[],
                "moe_latent_size` is 0",
            ),
            (
                &[("expert_feed_forward_length", None)],
                &[],
                "expert_feed_forward_length` is absent or 0",
            ),
            (uneven_ff, &[], "not one positive width"),
            (
                &[("expert_count", Some(GgufValue::U32(0)))],
                &[],
                "muse-spark.cpp:64-75",
            ),
            (
                &[("attn_logit_softcapping", Some(GgufValue::F32(30.0)))],
                &[],
                "never reads an attention softcap",
            ),
            (
                &[("final_logit_softcapping", Some(GgufValue::F32(-2.0)))],
                &[],
                "muse-spark.cpp:213-217 applies a negative cap",
            ),
            (
                &[
                    ("attention.key_length", Some(GgufValue::U32(8))),
                    ("attention.value_length", Some(GgufValue::U32(4))),
                ],
                &[],
                "muse-spark.cpp:81-82",
            ),
            (
                &[],
                &["blk.0.post_attention_norm.weight"],
                "post_attention_norm.weight` is present",
            ),
        ];
        for (i, (set, extra, want)) in cases.into_iter().enumerate() {
            let got = FACTS.rules.refusal(&file(set, extra), "muse-spark", 1);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "case {i}: {got:?} should name {want:?}"
            );
        }
        // A REQUIRED tensor dropped: a second layer with none of them.
        let got = FACTS.rules.refusal(
            &file(
                &[(
                    "attention.sliding_window_pattern",
                    Some(GgufValue::Array(vec![
                        GgufValue::Bool(true),
                        GgufValue::Bool(false),
                    ])),
                )],
                &[],
            ),
            "muse-spark",
            2,
        );
        assert!(
            got.as_deref()
                .is_some_and(|r| r.contains("blk.1.attn_q_norm.weight` is absent")),
            "{got:?}"
        );
    }
}
