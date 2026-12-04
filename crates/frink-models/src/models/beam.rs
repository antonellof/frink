//! `beam`: `src/models/beam.cpp` at the pinned commit.
//!
//! GQA with per-head QK RMS over an iSWA cache, sandwich norms, leading
//! dense layers then sigmoid-routed experts. Three pieces no other graph
//! here had, each a parameter of a shared seam rather than a body of
//! its own (ADR 0004):
//!
//! - **The residual is not a sum** (`:109-113,197-198,231`): every
//!   branch rejoins the stream as `h / sqrt(i) + r * sqrt((i - 1) / i)`,
//!   `i = 2 * (il + 1)` after attention and one more after the FFN.
//!   `ResidualForm::DepthScaled` (`crate::residual_form`), which every
//!   host body's residual add takes through `ModelConfig::residual_add`;
//!   the fused device stacks keep such a model on the host.
//! - **A power-form attention temperature** on the NoPE full layers
//!   (`:38-51,128-130,165`): Q times `(1 + (pos + 1) / length) ^ scale`,
//!   `llama-graph.cpp:320-326`, the keys optional over 0.1 and 2048 and
//!   a zero value of either a throw ([`crate::attn_temperature::BEAM`]).
//! - **A per-head bias on the attention gate** (`:82-83,174-182`): the
//!   per-element sigmoid gate's logits plus one bias per head, REQUIRED
//!   ([`crate::attn_gate::BEAM`]).
//!
//! The rest is rows: the window ARRAY, REQUIRED with one entry per layer
//! and at least one sliding layer (`:20-29`); RoPE on the sliding layers
//! only (`:32-33,158-166`, [`rope_layers`]), at the model's base unless
//! `rope.freq_base_swa` says otherwise and at the model's scale
//! (`:34-36`); gating optional with NONE meaning sigmoid (`:7,13-15`),
//! `expert_weights_scale` and `expert_weights_norm` REQUIRED (`:8-9`);
//! `exp_probs_b` REQUIRED on the routed layers (`:96`); and an optional
//! final logit softcap, off when absent (`:10-11,247-251`).
//!
//! Evidence: `tests/beam_graphs.rs`, against libllama.
//!
//! # Evidence notes: `beam`
//!
//! From the hand-written `AUDITED_GENERIC_GQA` list (#403 step 12).
//!
//! tests/beam_graphs.rs: `beam`, GQA with per-head QK RMS over an
//! iSWA cache, NoPE full layers under a power-form attention
//! temperature (`crate::attn_temperature::BEAM`), a per-element gate
//! with a per-head bias (`crate::attn_gate::BEAM`), sandwich norms,
//! leading dense layers and sigmoid experts, joined by a residual that
//! scales the stream as well as the branch (`crate::residual_form`,
//! `beam.cpp:109-113`). Two fixtures and a 32-step decode.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{ArchFacts, HparamRules, MoeFacts, ScalingFacts, SwaFacts, TensorFacts};
use super::ModelDef;
use crate::rope_layers::RopeLayers;
use crate::swa_layers::PatternKeyRead;

/// `beam.cpp:32-33`: `rope_pattern = is_swa_impl`, so the sliding layers
/// rotate and the full ones are NoPE.
pub fn rope_layers(_arch: &str, _n_layers: usize, _window: bool, _dense: usize) -> RopeLayers {
    RopeLayers::SlidingOnly
}

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        sigmoid_by_default: true,
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        ..ArchFacts::DEFAULT.moe
    },
    swa: SwaFacts {
        window_required: Some("beam.cpp:20"),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        pattern_key_read: PatternKeyRead::PerLayerBool,
        ..ArchFacts::DEFAULT.swa
    },
    scaling: ScalingFacts {
        // The final softcap (`:10-11`); [`load_checks`] refuses the
        // attention one, which `beam.cpp` never reads.
        logit_softcap: true,
        attn_temperature_keyed: Some(crate::attn_temperature::BEAM),
        ..ArchFacts::DEFAULT.scaling
    },
    topology: super::facts::TopologyFacts {
        residual_form: crate::residual_form::ResidualForm::DepthScaled,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        attn_gate: Some(crate::attn_gate::BEAM),
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        rope_layers,
        load_checks,
        required_keys: &[
            ("attention.layer_norm_rms_epsilon", "beam.cpp:4"),
            ("leading_dense_block_count", "beam.cpp:5"),
            ("expert_feed_forward_length", "beam.cpp:6"),
            ("expert_weights_scale", "beam.cpp:8"),
            ("expert_weights_norm", "beam.cpp:9"),
            ("attention.sliding_window", "beam.cpp:20"),
            ("attention.sliding_window_pattern", "beam.cpp:23"),
        ],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["beam"],
    source: "src/models/beam.cpp",
    facts: FACTS,
    evidence: Some(
        "tests/beam_graphs.rs: a fixture with NoPE full layers under a power-form \
         temperature, a biased attention gate, sandwich norms, a leading dense layer and \
         sigmoid experts, joined by the depth-scaled residual, against libllama's logits and \
         a 32-step greedy decode",
    ),
};

/// The throws in `load_arch_hparams` / `load_arch_tensors` that no table
/// states, beyond the REQUIRED keys. The temperature's two throws
/// (`:43-48`) are `crate::attn_temperature`'s.
fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    // `:7,13-15`: absent or NONE (0) is sigmoid; 1 softmax and 2 sigmoid
    // are what `build_moe_ffn` serves here, and the loader would read
    // any other value as the sigmoid default.
    let gating = file.metadata_u64(&key("expert_gating_func"));
    if !matches!(gating, None | Some(0..=2)) {
        return Some(format!(
            "expert_gating_func {gating:?}: only none (0, sigmoid), softmax (1) and sigmoid (2) \
             are served for beam"
        ));
    }
    let dense = file.metadata_u64(&key("leading_dense_block_count"));
    if let Some(d) = dense.filter(|&d| d > n_layers as u64) {
        return Some(format!(
            "leading_dense_block_count {d} exceeds the {n_layers} layers; beam.cpp:16-18 throws"
        ));
    }
    if file.metadata_u64(&key("attention.sliding_window")) == Some(0) {
        return Some(
            "attention.sliding_window is 0; beam.cpp:24-26 requires a positive window".into(),
        );
    }
    // `:22-29`: `get_arr_n` then `get_arr`, both required: an array of
    // exactly `n_layer_all` entries with at least one sliding layer.
    if let Some(v) = file.metadata(&key("attention.sliding_window_pattern")) {
        let GgufValue::Array(items) = v else {
            return Some(format!(
                "attention.sliding_window_pattern is a scalar ({v:?}); beam.cpp:23,27 read it \
                 only as an array"
            ));
        };
        if items.len() != n_layers {
            return Some(format!(
                "attention.sliding_window_pattern has {} entries for {n_layers} layers; \
                 beam.cpp:24-26 requires one per layer",
                items.len()
            ));
        }
        if !items.iter().any(|x| x.as_bool() == Some(true)) {
            return Some(
                "attention.sliding_window_pattern has no sliding layer; beam.cpp:28-30 throws"
                    .into(),
            );
        }
    }
    // `logit_softcap` lets the generic loader apply an attention
    // softcap; `beam.cpp` never reads one, so a file declaring it would
    // be answered differently here.
    for k in ["attention.logit_softcapping", "attn_logit_softcapping"] {
        if file.metadata(&key(k)).is_some() {
            return Some(format!(
                "`{arch}.{k}` is declared; beam.cpp never reads an attention softcap and frink \
                 would apply it"
            ));
        }
    }
    // `:247`: `!= 0.0f`, so a negative cap applies upstream; the loader
    // here keeps only a positive one.
    if let Some(cap) = file
        .metadata_f32(&key("final_logit_softcapping"))
        .filter(|&c| c < 0.0)
    {
        return Some(format!(
            "final_logit_softcapping is {cap}; beam.cpp:247-251 applies a negative cap and \
             frink applies only a positive one"
        ));
    }
    // Created with flag 0 (`:74,79-80,86,96`), where the generic loader
    // treats each as optional. The gate and its bias are
    // `crate::attn_gate`'s.
    let dense = dense.unwrap_or(0) as usize;
    for l in 0..n_layers {
        let mut names = vec![
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "post_attention_norm.weight",
            "post_ffw_norm.weight",
        ];
        if l >= dense {
            names.push("exp_probs_b.bias");
        }
        for t in names {
            let name = format!("blk.{l}.{t}");
            if file.find_tensor(&name).is_none() {
                return Some(format!(
                    "`{name}` is absent; beam.cpp:74-96 creates it as REQUIRED"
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

    /// A one-layer routed file that passes, with `set` applied.
    fn file(set: Set) -> StubSource {
        let mut keys = vec![
            (
                "attention.layer_norm_rms_epsilon",
                Some(GgufValue::F32(1e-5)),
            ),
            ("leading_dense_block_count", Some(GgufValue::U32(0))),
            ("expert_feed_forward_length", Some(GgufValue::U32(8))),
            ("expert_weights_scale", Some(GgufValue::F32(2.5))),
            ("expert_weights_norm", Some(GgufValue::Bool(true))),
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
            "blk.0.exp_probs_b.bias",
        ]);
        for (k, v) in keys {
            if let Some(v) = v {
                src = src.with_key(&format!("beam.{k}"), v);
            }
        }
        src
    }

    #[test]
    fn a_complete_file_passes() {
        assert_eq!(FACTS.rules.refusal(&file(&[]), "beam", 1), None);
        // NONE is sigmoid (`:13-15`), and a leading-dense count equal to
        // the layer count is allowed (`:16`'s `>`).
        let set: Set = &[
            ("expert_gating_func", Some(GgufValue::U32(0))),
            ("leading_dense_block_count", Some(GgufValue::U32(1))),
        ];
        assert_eq!(FACTS.rules.refusal(&file(set), "beam", 1), None);
    }

    #[test]
    fn each_throw_upstream_is_a_refusal_here() {
        let cases: [(Set, usize, &str); 12] = [
            (
                &[("expert_gating_func", Some(GgufValue::U32(3)))],
                1,
                "expert_gating_func Some(3)",
            ),
            (
                &[("leading_dense_block_count", Some(GgufValue::U32(2)))],
                1,
                "beam.cpp:16-18",
            ),
            (
                &[("attention.sliding_window", Some(GgufValue::U32(0)))],
                1,
                "beam.cpp:24-26 requires a positive window",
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
                &[("attention.sliding_window_pattern", pattern(&[false]))],
                1,
                "beam.cpp:28-30",
            ),
            (
                &[("attn_logit_softcapping", Some(GgufValue::F32(30.0)))],
                1,
                "never reads an attention softcap",
            ),
            (
                &[("final_logit_softcapping", Some(GgufValue::F32(-3.0)))],
                1,
                "applies a negative cap",
            ),
            (
                &[("expert_weights_scale", None)],
                1,
                "expert_weights_scale` is absent; beam.cpp:8",
            ),
            (
                &[("attention.sliding_window_pattern", None)],
                1,
                "attention.sliding_window_pattern` is absent",
            ),
            (
                &[("attention.sliding_window_pattern", pattern(&[true, false]))],
                2,
                "blk.1.attn_q_norm.weight",
            ),
            (
                &[("leading_dense_block_count", None)],
                1,
                "leading_dense_block_count` is absent",
            ),
        ];
        for (i, (set, layers, want)) in cases.into_iter().enumerate() {
            let got = FACTS.rules.refusal(&file(set), "beam", layers);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "case {i}: {got:?} should name {want:?}"
            );
        }
    }

    /// ...and with flag 0 on every one of them, the first included.
    #[test]
    fn a_routed_layer_without_its_router_bias_is_refused() {
        let mut src = StubSource::with_tensors(&[
            "blk.0.attn_q_norm.weight",
            "blk.0.attn_k_norm.weight",
            "blk.0.post_attention_norm.weight",
            "blk.0.post_ffw_norm.weight",
        ]);
        for (k, v) in [
            ("attention.layer_norm_rms_epsilon", GgufValue::F32(1e-5)),
            ("leading_dense_block_count", GgufValue::U32(0)),
            ("expert_feed_forward_length", GgufValue::U32(8)),
            ("expert_weights_scale", GgufValue::F32(2.5)),
            ("expert_weights_norm", GgufValue::Bool(true)),
            ("attention.sliding_window", GgufValue::U32(3)),
            (
                "attention.sliding_window_pattern",
                pattern(&[true]).unwrap(),
            ),
        ] {
            src = src.with_key(&format!("beam.{k}"), v);
        }
        let got = FACTS.rules.refusal(&src, "beam", 1);
        assert!(
            got.as_deref()
                .is_some_and(|r| r.contains("blk.0.exp_probs_b.bias")),
            "{got:?}"
        );
    }

    /// `exp_probs_b` is created on the routed layers only (`:88-96`).
    #[test]
    fn a_dense_layer_needs_no_router_bias() {
        let set: Set = &[("leading_dense_block_count", Some(GgufValue::U32(1)))];
        let mut src = StubSource::with_tensors(&[
            "blk.0.attn_q_norm.weight",
            "blk.0.attn_k_norm.weight",
            "blk.0.post_attention_norm.weight",
            "blk.0.post_ffw_norm.weight",
        ]);
        for (k, v) in [
            ("attention.layer_norm_rms_epsilon", GgufValue::F32(1e-5)),
            ("expert_feed_forward_length", GgufValue::U32(8)),
            ("expert_weights_scale", GgufValue::F32(2.5)),
            ("expert_weights_norm", GgufValue::Bool(true)),
            ("attention.sliding_window", GgufValue::U32(3)),
            (
                "attention.sliding_window_pattern",
                pattern(&[true]).unwrap(),
            ),
        ] {
            src = src.with_key(&format!("beam.{k}"), v);
        }
        for (k, v) in set {
            src = src.with_key(&format!("beam.{k}"), v.clone().unwrap());
        }
        assert_eq!(FACTS.rules.refusal(&src, "beam", 1), None);
    }
}
