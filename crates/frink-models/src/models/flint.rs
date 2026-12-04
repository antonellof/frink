//! `flint`: `src/models/flint.cpp` at the pinned commit.
//!
//! GQA over an iSWA cache, then a dense FFN on the leading layers and
//! routed experts plus a shared expert on the rest. Every piece is a
//! seam frink already serves; this file is the rows that wire them:
//!
//! - **Attention** (`:117-130`): per-head QK RMS at `{head_dim}` before
//!   RoPE, attention sinks on every layer (`:41`, REQUIRED), `kq_scale =
//!   1/sqrt(head_dim)`, NEOX RoPE (`llama-model.cpp`'s FLINT row).
//! - **Which layers rotate is the file's** (`:14`, `get_arr`, REQUIRED):
//!   `attention.rope_pattern`, `RopeLayers::FileMask`, as `granite_swa`
//!   reads it, except that a file without it does not load.
//! - **The window** (`:13,15`): the per-layer bool ARRAY by `get_arr`
//!   and the width, both REQUIRED. The sliding layers rope with the
//!   model's base AND scale (`:73-80`), so `rope.freq_base_swa` is dead
//!   (`flint.cpp` never reads it), and the scaling is not switched off
//!   on them.
//! - **FFN** (`:143-176`): `leading_dense_block_count` dense SiLU layers
//!   (`:5`, REQUIRED, honoured), then routed experts with gating,
//!   `norm_w` and `w_scale` from the file (`:7-10`; the scale optional,
//!   0 and 1 both meaning none) and an optional `exp_probs_b` (`:51`),
//!   plus one shared SiLU FFN summed with them, with no gate on its
//!   output (`:66-68,164-175`), `expert_shared_feed_forward_length`
//!   wide. `expert_shared_count` is REQUIRED (`:7`) but never multiplies
//!   anything: the converter writes the width ratio there
//!   (`conversion/flint.py:18-20`).
//! - **The amax rescale** `build_moe_ffn` adds around `ffn_down_exps`
//!   for this architecture (`llama-graph.cpp:2739`, `llm_arch_mmid_
//!   down_bf16`) divides the activation by a power of two before the
//!   matmul and multiplies the product back; the exponent is clamped at
//!   0 below, so under `|x| <= 1024` it is the identity, and above it a
//!   rescale that only an f16 activation path can see.
//!
//! Evidence: `tests/flint_graphs.rs`, against libllama.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{
    zero_expert_refusal, ArchFacts, HparamRules, MoeFacts, SwaFacts, TopologyFacts,
};
use super::ModelDef;

pub const FACTS: ArchFacts = ArchFacts {
    moe: MoeFacts {
        reads_expert_weights_norm: true,
        reads_expert_weights_scale: true,
        ..ArchFacts::DEFAULT.moe
    },
    swa: SwaFacts {
        pattern_key_read: crate::swa_layers::PatternKeyRead::PerLayerBool,
        window_required: Some("flint.cpp:15"),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        rope_base_key_unread: Some("flint.cpp:73-80"),
        ..ArchFacts::DEFAULT.swa
    },
    topology: TopologyFacts {
        reads_rope_pattern: true,
        ..ArchFacts::DEFAULT.topology
    },
    tensors: super::facts::TensorFacts {
        // `output.weight` flag `0`: a file without it is refused (#670).
        output_head: crate::required_tensors::OutputHead::Required("flint.cpp:28"),
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        load_checks,
        required_keys: &[
            ("attention.layer_norm_rms_epsilon", "flint.cpp:4"),
            ("leading_dense_block_count", "flint.cpp:5"),
            ("expert_feed_forward_length", "flint.cpp:6"),
            ("expert_shared_count", "flint.cpp:7"),
            ("expert_weights_norm", "flint.cpp:9"),
            ("expert_gating_func", "flint.cpp:10"),
            ("expert_shared_feed_forward_length", "flint.cpp:12"),
            ("attention.rope_pattern", "flint.cpp:14"),
        ],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["flint"],
    source: "src/models/flint.cpp",
    facts: FACTS,
    evidence: Some(
        "tests/flint_graphs.rs: a fixture whose RoPE mask is neither every layer nor the \
         sliding ones, with sinks, a leading dense layer and a shared expert, against \
         libllama's logits and a 32-step greedy decode",
    ),
};

/// The throws in `load_arch_hparams` / `load_arch_tensors` / the graph
/// that no table states, beyond the REQUIRED keys.
fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    // 1 softmax, 2 sigmoid. 0 aborts in `build_moe_ffn`
    // (`llama-graph.cpp:2271`); 3 and 4 are gatings the router here
    // does not apply to this graph.
    let gating = file.metadata_u64(&key("expert_gating_func"));
    if !matches!(gating, Some(1 | 2)) {
        return Some(format!(
            "expert_gating_func {gating:?}: only softmax (1) and sigmoid (2) are served for \
             flint"
        ));
    }
    // `:66-68,164-175` create and run the shared expert whatever the
    // count says; the loader here counts it by the key.
    if file.metadata_u64(&key("expert_shared_count")) == Some(0) {
        return Some(
            "expert_shared_count is 0: flint.cpp:66-68,164-175 create and run the shared \
             expert regardless of the count, and frink would drop it"
                .into(),
        );
    }
    // `get_arr` with `required` defaulted: a scalar is `array key not
    // found in model` (`llama-model-loader.cpp:357-360`). The loader
    // reads a scalar as no mask, as `granite-swa.cpp:43`'s optional read
    // does, so the throw is here.
    if let Some(v) = file.metadata(&key("attention.rope_pattern")) {
        if !matches!(v, GgufValue::Array(_)) {
            return Some(format!(
                "attention.rope_pattern is a scalar ({v:?}); flint.cpp:14 reads it only as an \
                 array (`get_arr`, required), so the file does not load upstream"
            ));
        }
    }
    if let Some(reason) = zero_expert_refusal(file, arch, "flint.cpp:53-58") {
        return Some(reason);
    }
    if let Some(reason) = head_width_refusal(file, arch) {
        return Some(reason);
    }
    // Created with flag 0 (`:38-41`), where the generic loader treats
    // each as optional.
    for l in 0..n_layers {
        for t in [
            "attn_q_norm.weight",
            "attn_k_norm.weight",
            "attn_sinks.weight",
        ] {
            let name = format!("blk.{l}.{t}");
            if file.find_tensor(&name).is_none() {
                return Some(format!(
                    "`{name}` is absent; flint.cpp:38-41 creates it as REQUIRED"
                ));
            }
        }
    }
    None
}

/// `:89-92`: `GGML_ASSERT(n_embd_head == n_embd_head_k())` and
/// `GGML_ASSERT(n_embd_head == n_rot)`, all three at layer 0
/// (`llama-graph.cpp:1770`, `llama-hparams.h:503-512`), with the
/// defaults `llama-model.cpp:1741-1778` gives each key. A sliding
/// layer 0 takes the `_swa` widths.
fn head_width_refusal(file: &dyn TensorSource, arch: &str) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    let u = |s: &str| file.metadata_u64(&key(s));
    let n_embd = u("embedding_length")?;
    let n_head = match file.metadata(&key("attention.head_count"))? {
        GgufValue::Array(items) => items.first()?.as_u64()?,
        v => v.as_u64()?,
    };
    if n_head == 0 {
        return None;
    }
    let first_slides = match file.metadata(&key("attention.sliding_window_pattern")) {
        Some(GgufValue::Array(items)) => items.first().is_some_and(|v| {
            matches!(v, GgufValue::Bool(true)) || v.as_u64().is_some_and(|x| x != 0)
        }),
        _ => false,
    };
    let k_full = u("attention.key_length").unwrap_or(n_embd / n_head);
    let v_full = u("attention.value_length").unwrap_or(n_embd / n_head);
    let rot_full = u("rope.dimension_count").unwrap_or(k_full);
    let (k, v, rot) = if first_slides {
        (
            u("attention.key_length_swa").unwrap_or(k_full),
            u("attention.value_length_swa").unwrap_or(v_full),
            u("rope.dimension_count_swa").unwrap_or(rot_full),
        )
    } else {
        (k_full, v_full, rot_full)
    };
    (k != v || v != rot).then(|| {
        format!(
            "layer 0's key width {k}, value width {v} and rotary width {rot} differ: \
             flint.cpp:91-92 asserts all three equal"
        )
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    /// Keys to replace, add, or (`None`) drop.
    type Set<'a> = &'a [(&'a str, Option<GgufValue>)];

    /// A file that passes, with `set` replacing or adding keys (`None`
    /// drops one): `StubSource` answers the FIRST entry for a key.
    fn file(set: Set) -> StubSource {
        let mut keys = vec![
            (
                "attention.layer_norm_rms_epsilon",
                Some(GgufValue::F32(1e-5)),
            ),
            ("leading_dense_block_count", Some(GgufValue::U32(1))),
            ("expert_feed_forward_length", Some(GgufValue::U32(8))),
            ("expert_shared_count", Some(GgufValue::U32(2))),
            ("expert_weights_norm", Some(GgufValue::Bool(true))),
            ("expert_gating_func", Some(GgufValue::U32(2))),
            (
                "expert_shared_feed_forward_length",
                Some(GgufValue::U32(16)),
            ),
            (
                "attention.rope_pattern",
                Some(GgufValue::Array(vec![GgufValue::Bool(true)])),
            ),
            ("expert_count", Some(GgufValue::U32(8))),
            ("expert_used_count", Some(GgufValue::U32(2))),
            ("embedding_length", Some(GgufValue::U32(32))),
            ("attention.head_count", Some(GgufValue::U32(4))),
            ("attention.key_length", Some(GgufValue::U32(8))),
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
        let mut src = StubSource::with_tensors(&[
            "blk.0.attn_q_norm.weight",
            "blk.0.attn_k_norm.weight",
            "blk.0.attn_sinks.weight",
        ]);
        for (k, v) in keys {
            if let Some(v) = v {
                src = src.with_key(&format!("flint.{k}"), v);
            }
        }
        src
    }

    #[test]
    fn a_complete_file_passes() {
        assert_eq!(FACTS.rules.refusal(&file(&[]), "flint", 1), None);
    }

    #[test]
    fn each_throw_upstream_is_a_refusal_here() {
        let cases: [(Set, usize, &str); 9] = [
            (
                &[("expert_gating_func", Some(GgufValue::U32(4)))],
                1,
                "expert_gating_func Some(4)",
            ),
            (
                &[("attention.rope_pattern", Some(GgufValue::U32(1)))],
                1,
                "attention.rope_pattern is a scalar",
            ),
            (
                &[("expert_shared_count", Some(GgufValue::U32(0)))],
                1,
                "expert_shared_count is 0",
            ),
            (
                &[("expert_used_count", Some(GgufValue::U32(0)))],
                1,
                "flint.cpp:53-58",
            ),
            (
                &[("attention.rope_pattern", None)],
                1,
                "attention.rope_pattern` is absent",
            ),
            (
                &[("leading_dense_block_count", None)],
                1,
                "leading_dense_block_count` is absent",
            ),
            (
                &[("rope.dimension_count", Some(GgufValue::U32(4)))],
                1,
                "rotary width 4",
            ),
            // Layer 0 slides, so its `_swa` width is the one asserted.
            (
                &[("rope.dimension_count_swa", Some(GgufValue::U32(6)))],
                1,
                "rotary width 6",
            ),
            (&[], 2, "blk.1.attn_q_norm.weight"),
        ];
        for (i, (set, layers, want)) in cases.into_iter().enumerate() {
            let got = FACTS.rules.refusal(&file(set), "flint", layers);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "case {i}: {got:?} should name {want:?}"
            );
        }
    }

    /// A full layer 0 asserts the full widths, not the `_swa` ones.
    #[test]
    fn a_full_first_layer_ignores_the_sliding_widths() {
        let set: Set = &[
            (
                "attention.sliding_window_pattern",
                Some(GgufValue::Array(vec![GgufValue::Bool(false)])),
            ),
            ("rope.dimension_count_swa", Some(GgufValue::U32(6))),
        ];
        assert_eq!(FACTS.rules.refusal(&file(set), "flint", 1), None);
    }
}
