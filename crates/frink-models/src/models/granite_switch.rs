//! `graniteswitch`: `src/models/granite-switch.cpp` at the pinned commit.
//!
//! Granite's dense body with a per-token LoRA adapter selection. The
//! selection is one piece no other graph here had, a parameter of the
//! shared host bodies rather than a body of its own (ADR 0004):
//!
//! - **The adapter switch** (`:25-71,151-220,262-310,355-357,378,401-405`):
//!   activation tokens embedded as their substitutes, a router attention
//!   layer past the last block with its own KV cache that picks each
//!   token's adapter slot, and `B[slot] (A[slot] x)` added to all seven
//!   projections. `crate::adapter_switch`; the router's cache is
//!   `ModelConfig::kv_layer_count`'s extra layer.
//!
//! The rest is rows:
//!
//! - **Multipliers** (`:7-10,252,325,369-371,393,409`): `logit_scale`
//!   REQUIRED, `residual_scale`, `embedding_scale` and `attention.scale`
//!   optional, applied where `granite` applies them
//!   ([`MultiplierSupport::GRANITE`]).
//! - **RoPE** (`:12-15`): `rope.scaling.finetuned` is the switch for RoPE
//!   itself, default true; the router layer never rotates
//!   (`llama-hparams.cpp:349-353`).
//! - **Tensors** (`:82-130`): a fused `attn_qkv` with no bias (`:104`),
//!   `attn_output` (`:105`), a gated dense FFN (`:109-111`) and no biases
//!   anywhere; `output.weight` optional, the embedding standing in for it
//!   (`:94-97`). The converter writes no `output.weight` (`lm_head` is
//!   tied, `conversion/granite.py`).
//! - **Dead keys**: `expert_shared_feed_forward_length` is read (`:23`)
//!   and never used; `expert_used_count` (the converter writes 0) is not
//!   read by this graph.
//! - **Asserts** (`:231-232`): the head width is the K width, the V
//!   width and the rotated width, refused by name otherwise.
//!
//! Evidence: `tests/granite_switch_graphs.rs`, against libllama.
//!
//! # Evidence notes: `graniteswitch`
//!
//! tests/granite_switch_graphs.rs: a fixture whose prompt activates two
//! adapters, so the router answers slot 0, then 1, then 2 (the rounded
//! mean of slots 1 and 3) across its six tokens, every adapter's LoRA
//! pairs drawn nonzero and slot 0 the zero adapter the converter writes;
//! a soft-router fixture (`router_gain` 0.5, RoPE off) whose slots come
//! from the softmax's weights rather than one dominant token; two
//! refusal fixtures (adapter arrays shorter than the count, a missing
//! `ffn_down.lora_b`); and a 32-step decode that generates activation
//! tokens, on every host body.

use frink_gguf::TensorSource;

use super::facts::{ArchFacts, HparamRules, ScalingFacts, TensorFacts, TopologyFacts};
use super::ModelDef;
use crate::arch::ArchProfile;
use crate::scalar_multipliers::MultiplierSupport;

pub const FACTS: ArchFacts = ArchFacts {
    scaling: ScalingFacts {
        multipliers: MultiplierSupport::GRANITE,
        ..ArchFacts::DEFAULT.scaling
    },
    topology: TopologyFacts {
        rope_gated_on_finetuned: true,
        adapter_switch: Some(
            "src/models/granite-switch.cpp:25-71,151-220,262-310,355-357,378,401-405",
        ),
        ..ArchFacts::DEFAULT.topology
    },
    tensors: TensorFacts {
        // `:104`: `attn_qkv.weight` with flag 0, and no bias anywhere.
        qkv_tensors: crate::qkv_fused::QkvTensors::Fused(None),
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        load_checks,
        required_keys: &[
            ("attention.layer_norm_rms_epsilon", "granite-switch.cpp:6"),
            ("logit_scale", "granite-switch.cpp:7"),
        ],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["graniteswitch"],
    source: "src/models/granite-switch.cpp",
    // `graniteswitch` was NEW CODE in `NORM_ROPE_TRIAGED` on its
    // per-token adapter selection, and is audited now
    // (`crate::models::granite_switch`, `crate::adapter_switch`). NORM
    // RoPE: `llama-model.cpp`'s GRANITE_SWITCH row, which
    // `tests/rope_layout.rs` pins; plain KV with one router layer past
    // the last block.
    profile: ArchProfile::gqa_norm("graniteswitch"),
    facts: FACTS,
    evidence: Some(
        "tests/granite_switch_graphs.rs: fixtures whose prompts route tokens to different \
         adapter slots through the router layer, every slot's LoRA pair on all seven \
         projections, against libllama's logits and a 32-step greedy decode",
    ),
};

/// The asserts of `:231-232` that no table states: one head width for
/// K, V and RoPE.
fn load_checks(file: &dyn TensorSource, arch: &str, _n_layers: usize) -> Option<String> {
    let u = |s: &str| file.metadata_u64(&format!("{arch}.{s}"));
    let n_embd = u("embedding_length");
    let n_head = u("attention.head_count").filter(|&h| h > 0);
    let default_width = n_embd.zip(n_head).map(|(e, h)| e / h);
    let k = u("attention.key_length").or(default_width);
    let v = u("attention.value_length").or(default_width);
    let rot = u("rope.dimension_count").or(k);
    match (k, v, rot) {
        (Some(k), Some(v), Some(rot)) if k != v || k != rot => Some(format!(
            "attention.key_length {k}, attention.value_length {v} and rope.dimension_count \
             {rot} are not one width; granite-switch.cpp:231-232 asserts them equal"
        )),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;
    use frink_gguf::GgufValue;

    fn file(set: &[(&str, Option<GgufValue>)]) -> StubSource {
        let mut keys = vec![
            (
                "attention.layer_norm_rms_epsilon",
                Some(GgufValue::F32(1e-5)),
            ),
            ("logit_scale", Some(GgufValue::F32(2.0))),
            ("embedding_length", Some(GgufValue::U32(32))),
            ("attention.head_count", Some(GgufValue::U32(4))),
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
                src = src.with_key(&format!("graniteswitch.{k}"), v);
            }
        }
        src
    }

    #[test]
    fn a_complete_file_passes() {
        assert_eq!(FACTS.rules.refusal(&file(&[]), "graniteswitch", 2), None);
        let explicit = file(&[
            ("attention.key_length", Some(GgufValue::U32(8))),
            ("attention.value_length", Some(GgufValue::U32(8))),
            ("rope.dimension_count", Some(GgufValue::U32(8))),
        ]);
        assert_eq!(FACTS.rules.refusal(&explicit, "graniteswitch", 2), None);
    }

    #[test]
    fn each_throw_upstream_is_a_refusal_here() {
        for (set, want) in [
            (
                vec![("logit_scale", None)],
                "logit_scale` is absent; granite-switch.cpp:7",
            ),
            (
                vec![("attention.layer_norm_rms_epsilon", None)],
                "layer_norm_rms_epsilon` is absent; granite-switch.cpp:6",
            ),
            (
                vec![("attention.value_length", Some(GgufValue::U32(4)))],
                "granite-switch.cpp:231-232",
            ),
            (
                vec![("rope.dimension_count", Some(GgufValue::U32(4)))],
                "granite-switch.cpp:231-232",
            ),
        ] {
            let got = FACTS.rules.refusal(&file(&set), "graniteswitch", 2);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "{set:?}: {got:?} should name {want:?}"
            );
        }
    }
}
