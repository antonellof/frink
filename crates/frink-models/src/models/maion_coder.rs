//! `maion-coder`: `src/models/maion-coder.cpp` at the pinned commit.
//!
//! GQA with per-head QK RMS over an iSWA cache, sandwich norms, and a
//! MoE every `interleave_moe_layer_step` layers whose experts run in a
//! narrower width. One piece no other graph here had, a parameter of
//! the shared MoE bodies rather than a body of its own (ADR 0004):
//!
//! - **A latent MoE** (`:7,31,54-58,118-130`): the router reads the
//!   normed FFN input, the experts read `ffn_latent_down` of it and
//!   write `moe_latent_size` wide, and their weighted sum goes back
//!   through `ffn_latent_up` ([`crate::moe_latent`]). `moe_latent_size`
//!   is REQUIRED and positive (`:7,9-10`); every other row still refuses
//!   the key by name. No fused kernel has the projections, so `-ngl`
//!   keeps the model on the host bodies.
//!
//! The rest is rows:
//!
//! - **The interleave** (`:6,9-10,38`): `interleave_moe_layer_step`
//!   REQUIRED and positive, layer `i` routed when `(i + 1) % step == 0`
//!   and dense SiLU otherwise, with no leading-dense prefix: the graph
//!   never reads `leading_dense_block_count`.
//! - **Routing** (`:118,120-129`): the SOFTMAX literal with `norm_w = true`
//!   and no scale, whatever `expert_gating_func`, `expert_weights_norm`
//!   or `expert_weights_scale` say (the graph reads none of them), and
//!   no `exp_probs_b`.
//! - **The window** (`:13-21`): the width and the per-layer bool ARRAY,
//!   both REQUIRED, the array exactly `n_layer_all` long and the width
//!   positive. RoPE on the sliding layers only (`:20,96-98`,
//!   [`rope_layers`]), at the model's base and scale (`:22-23`), so
//!   `rope.freq_base_swa` is dead.
//! - **Attention** (`:44-45,82,92-100`): per-head QK RMS at `{head_dim}`
//!   before RoPE, `kq_scale = 1/sqrt(head_dim)`, NEOX
//!   (`llama-model.cpp`'s MAION_CODER row), the head, value and rotary
//!   widths equal at layer 0 (`:74-75`); the QK and sandwich norms are
//!   REQUIRED (`:44-49`) and applied at `:93-94,107,133`.
//!
//! Evidence: `tests/maion_coder_graphs.rs`, against libllama.

use frink_gguf::{GgufValue, TensorSource};
use frink_moe::GatingFunction;

use super::facts::{ArchFacts, HparamRules, MoeFacts, SwaFacts};
use super::load_throws::{head_width_refusal, zero_expert_refusal};
use super::ModelDef;
use crate::arch::{ArchProfile, MemoryKind, QkNormStyle};
use crate::rope_layers::RopeLayers;
use crate::swa_layers::PatternKeyRead;

/// `maion-coder.cpp:20`: `rope_pattern = is_swa_impl`, so the sliding
/// layers rotate and the full ones are NoPE.
pub fn rope_layers(_arch: &str, _n_layers: usize, _window: bool, _dense: usize) -> RopeLayers {
    RopeLayers::SlidingOnly
}

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        gating_literal: Some(GatingFunction::Softmax),
        leading_dense_key_is_inert: true,
        interleave_step_honoured: Some("src/models/maion-coder.cpp:6,9-10,38"),
        latent: Some("src/models/maion-coder.cpp:7,54-58,118-130"),
        ..ArchFacts::DEFAULT.moe
    },
    swa: SwaFacts {
        window_required: Some("maion-coder.cpp:13"),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        rope_base_key_unread: Some("maion-coder.cpp:22"),
        pattern_key_read: PatternKeyRead::PerLayerBool,
        ..ArchFacts::DEFAULT.swa
    },
    tensors: super::facts::TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("maion-coder.cpp:35"),
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        rope_layers,
        load_checks,
        required_keys: &[
            ("attention.layer_norm_rms_epsilon", "maion-coder.cpp:4"),
            ("expert_feed_forward_length", "maion-coder.cpp:5"),
            ("interleave_moe_layer_step", "maion-coder.cpp:6"),
            ("moe_latent_size", "maion-coder.cpp:7"),
            ("attention.sliding_window", "maion-coder.cpp:13"),
            ("attention.sliding_window_pattern", "maion-coder.cpp:15"),
        ],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["maion-coder"],
    source: "src/models/maion-coder.cpp",
    // `maion-coder` was NEW CODE in `NEOX_ROPE_TRIAGED` on a latent
    // MoE and is audited now (`crate::models::maion_coder`). Per-head
    // QK norm at `{head_dim}` (`maion-coder.cpp:44-45,93-94`), `iswa`
    // KV (`:79`), NEOX (`llama-model.cpp`'s MAION_CODER row).
    profile: ArchProfile::gqa_neox("maion-coder")
        .with_memory(MemoryKind::KvIswa)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some(
        "tests/maion_coder_graphs.rs: fixtures whose routed experts run in a latent width \
         between ffn_latent_down and ffn_latent_up, every second layer routed, with NoPE full \
         layers and sandwich norms, against libllama's logits and a 32-step greedy decode",
    ),
};

/// The throws in `load_arch_hparams` / `load_arch_tensors` / the graph
/// that no table states, beyond the REQUIRED keys.
fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    // `:9-10`. The step's zero and the expert count are
    // `crate::moe_interleave`'s too, which answers first through
    // `ModelConfig::from_gguf`; this states the throw for the row.
    for k in ["interleave_moe_layer_step", "moe_latent_size"] {
        if file.metadata_u64(&key(k)) == Some(0) {
            return Some(format!(
                "`{arch}.{k}` is 0; maion-coder.cpp:9-10 requires a positive MoE layer step, \
                 latent size and expert count"
            ));
        }
    }
    if let Some(reason) = zero_expert_refusal(file, arch, "maion-coder.cpp:9-10") {
        return Some(reason);
    }
    // `:13-18`: a positive width and `get_arr_n` of exactly
    // `n_layer_all` entries, then `get_arr` (`:19`).
    if file.metadata_u64(&key("attention.sliding_window")) == Some(0) {
        return Some(
            "attention.sliding_window is 0; maion-coder.cpp:16-18 requires a positive window"
                .into(),
        );
    }
    if let Some(v) = file.metadata(&key("attention.sliding_window_pattern")) {
        let GgufValue::Array(items) = v else {
            return Some(format!(
                "attention.sliding_window_pattern is a scalar ({v:?}); maion-coder.cpp:15,19 \
                 read it only as an array"
            ));
        };
        if items.len() != n_layers {
            return Some(format!(
                "attention.sliding_window_pattern has {} entries for {n_layers} layers; \
                 maion-coder.cpp:16-18 requires one per layer",
                items.len()
            ));
        }
    }
    if let Some(reason) = head_width_refusal(file, arch, "maion-coder.cpp:74-75") {
        return Some(reason);
    }
    // Created with flag 0 (`:44-49`), where the generic loader treats
    // each as optional. The latent projections are `crate::moe_latent`'s.
    for l in 0..n_layers {
        for t in [
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "post_attention_norm.weight",
            "post_ffw_norm.weight",
        ] {
            let name = format!("blk.{l}.{t}");
            if file.find_tensor(&name).is_none() {
                return Some(format!(
                    "`{name}` is absent; maion-coder.cpp:44-49 creates it as REQUIRED"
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

    fn pattern(flags: &[bool]) -> Option<GgufValue> {
        Some(GgufValue::Array(
            flags.iter().map(|&b| GgufValue::Bool(b)).collect(),
        ))
    }

    /// A one-layer file that passes, with `set` applied.
    fn file(set: Set) -> StubSource {
        let mut keys = vec![
            (
                "attention.layer_norm_rms_epsilon",
                Some(GgufValue::F32(1e-5)),
            ),
            ("expert_feed_forward_length", Some(GgufValue::U32(8))),
            ("interleave_moe_layer_step", Some(GgufValue::U32(1))),
            ("moe_latent_size", Some(GgufValue::U32(16))),
            ("expert_count", Some(GgufValue::U32(8))),
            ("expert_used_count", Some(GgufValue::U32(2))),
            ("attention.sliding_window", Some(GgufValue::U32(3))),
            ("attention.sliding_window_pattern", pattern(&[true])),
        ];
        for (k, v) in set {
            match keys.iter_mut().find(|(have, _)| have == k) {
                Some(slot) => slot.1 = v.clone(),
                None => keys.push((k, v.clone())),
            }
        }
        let mut src = StubSource::with_tensors(&[
            "blk.0.attn_q_norm.weight",
            "blk.0.attn_k_norm.weight",
            "blk.0.post_attention_norm.weight",
            "blk.0.post_ffw_norm.weight",
        ]);
        for (k, v) in keys {
            if let Some(v) = v {
                src = src.with_key(&format!("maion-coder.{k}"), v);
            }
        }
        src
    }

    #[test]
    fn a_complete_file_passes() {
        assert_eq!(FACTS.rules.refusal(&file(&[]), "maion-coder", 1), None);
        // `:16`: no sliding layer is not a throw here, unlike beam.
        let set: Set = &[("attention.sliding_window_pattern", pattern(&[false]))];
        assert_eq!(FACTS.rules.refusal(&file(set), "maion-coder", 1), None);
    }

    #[test]
    fn each_throw_upstream_is_a_refusal_here() {
        let cases: [(Set, usize, &str); 11] = [
            (
                &[("moe_latent_size", None)],
                1,
                "moe_latent_size` is absent; maion-coder.cpp:7",
            ),
            (
                &[("moe_latent_size", Some(GgufValue::U32(0)))],
                1,
                "`maion-coder.moe_latent_size` is 0",
            ),
            (
                &[("interleave_moe_layer_step", Some(GgufValue::U32(0)))],
                1,
                "`maion-coder.interleave_moe_layer_step` is 0",
            ),
            (
                &[("interleave_moe_layer_step", None)],
                1,
                "interleave_moe_layer_step` is absent",
            ),
            (
                &[("expert_count", Some(GgufValue::U32(0)))],
                1,
                "maion-coder.cpp:9-10",
            ),
            (
                &[("attention.sliding_window", Some(GgufValue::U32(0)))],
                1,
                "maion-coder.cpp:16-18 requires a positive window",
            ),
            (
                &[(
                    "attention.sliding_window_pattern",
                    Some(GgufValue::Bool(true)),
                )],
                1,
                "is a scalar",
            ),
            (&[], 2, "has 1 entries for 2 layers"),
            (
                &[("attention.sliding_window_pattern", pattern(&[true, false]))],
                2,
                "blk.1.attn_q_norm.weight",
            ),
            (
                &[("attention.value_length", Some(GgufValue::U32(4)))],
                1,
                "maion-coder.cpp:74-75",
            ),
            (
                &[("attention.sliding_window_pattern", None)],
                1,
                "attention.sliding_window_pattern` is absent",
            ),
        ];
        for (i, (set, layers, want)) in cases.into_iter().enumerate() {
            let set: Vec<(&str, Option<GgufValue>)> = set
                .iter()
                .cloned()
                .chain([
                    ("embedding_length", Some(GgufValue::U32(32))),
                    ("attention.head_count", Some(GgufValue::U32(4))),
                ])
                .collect();
            let got = FACTS.rules.refusal(&file(&set), "maion-coder", layers);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "case {i}: {got:?} should name {want:?}"
            );
        }
    }

    /// The keys the graph never reads, on the side that would move the
    /// answer if they were honoured, are not a refusal either.
    #[test]
    fn the_unread_routing_keys_load() {
        let set: Set = &[
            ("expert_gating_func", Some(GgufValue::U32(2))),
            ("expert_weights_norm", Some(GgufValue::Bool(false))),
            ("expert_weights_scale", Some(GgufValue::F32(2.5))),
            ("leading_dense_block_count", Some(GgufValue::U32(2))),
        ];
        assert_eq!(FACTS.rules.refusal(&file(set), "maion-coder", 1), None);
    }
}
