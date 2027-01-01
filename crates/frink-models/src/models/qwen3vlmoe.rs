//! `qwen3vlmoe` (the text tower of Qwen3-VL 30B-A3B and 235B-A22B, and of
//! Qwen3-Omni): `src/models/qwen3vlmoe.cpp` at the pinned commit.
//!
//! [`super::qwen3vl`]'s layers with [`super::qwen3moe`]'s routed FFN and
//! nothing of its own: interleaved M-RoPE (`llama-model.cpp`'s
//! `QWEN3VLMOE` row), REQUIRED per-head Q and K norms (`:41-42`), a
//! deepstack slice after each of the first `n_deepstack_layers` layers
//! (`:157-161`), and softmax gating with a renormalised top-k and no
//! scale (`:137-148`). An expert is `expert_feed_forward_length` wide, or
//! `feed_forward_length / expert_used_count` without the key (`:56`).
//! Every layer is routed.
//!
//! Its projector is `qwen3vl_merger`, the one the dense model has
//! (`conversion/qwen3vl.py` registers one vision class for both), so
//! images go through `crate::mmproj::qwen3vl` and
//! `crate::decoder::embd_rows` unchanged.
//!
//! Unlike `qwen3vl` it has no reranker head and no head narrower than the
//! vocabulary: `:25` creates `output.weight` with `n_vocab` rows.
//!
//! Evidence: `tests/qwen3vlmoe_graphs.rs`, against libllama,
//! `tests/mtmd_decode_graphs.rs` through an image, against libmtmd, and
//! `tests/qwen3vlmoe_metal.rs`.

use frink_gguf::TensorSource;

use super::facts::{ArchFacts, HparamRules};
use super::load_throws::zero_expert_refusal;
use super::ModelDef;
use crate::arch::{ArchProfile, DecoderFamily, QkNormStyle};
use crate::required_tensors::{layer, missing_required, Required};

/// Created with flag 0, where the generic loader treats each as optional
/// (a layer without a router would run dense).
const REQUIRED: &[Required] = &[
    layer("attn_k_norm.weight", "qwen3vlmoe.cpp:41"),
    layer("attn_q_norm.weight", "qwen3vlmoe.cpp:42"),
    layer("ffn_gate_inp.weight", "qwen3vlmoe.cpp:46"),
];

fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    zero_expert_refusal(file, arch, "qwen3vlmoe.cpp:48-53")
        .or_else(|| missing_required(file, arch, n_layers, REQUIRED))
        .or_else(|| super::qwen2vl::whole_head_rotates(file, arch, "qwen3vlmoe.cpp:75"))
        .or_else(|| {
            super::qwen3vl::deepstack_past_the_layers(
                file,
                arch,
                n_layers,
                "qwen3vlmoe.cpp:157-161",
            )
        })
        .or_else(|| {
            super::qwen3vl::head_off_the_vocabulary(
                file,
                "qwen3vlmoe.cpp:25 creates it with the vocabulary's, and the loader throws on \
                 another shape",
            )
        })
}

pub const DEF: ModelDef = ModelDef {
    names: &["qwen3vlmoe"],
    source: "src/models/qwen3vlmoe.cpp",
    profile: ArchProfile::gqa_neox("qwen3vlmoe")
        .with_family(DecoderFamily::Qwen3Family)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: ArchFacts {
        rules: HparamRules {
            load_checks,
            required_keys: &[("attention.layer_norm_rms_epsilon", "qwen3vlmoe.cpp:7")],
            ..HparamRules::LEGACY
        },
        ..ArchFacts::DEFAULT
    },
    evidence: Some(
        "tests/qwen3vlmoe_graphs.rs: text fixtures two deepstack layers deep, with and without \
         an expert width of their own and a band on interleaved M-RoPE's fourth stream, against \
         libllama's logits and a 32-step greedy decode",
    ),
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;
    use frink_gguf::GgufValue;

    const TENSORS: [&str; 3] = [
        "blk.0.attn_k_norm.weight",
        "blk.0.attn_q_norm.weight",
        "blk.0.ffn_gate_inp.weight",
    ];

    /// A one-layer file with key `set` replaced (`None` drops it) and
    /// tensor `drop` left out.
    fn refusal(set: Option<(&str, Option<GgufValue>)>, drop: &str) -> Option<String> {
        let mut keys = vec![
            ("attention.layer_norm_rms_epsilon", GgufValue::F32(1e-6)),
            ("expert_count", GgufValue::U32(5)),
            ("expert_used_count", GgufValue::U32(2)),
            ("embedding_length", GgufValue::U32(24)),
            ("attention.head_count", GgufValue::U32(2)),
            ("rope.dimension_count", GgufValue::U32(12)),
        ];
        if let Some((k, v)) = set {
            keys.retain(|(have, _)| *have != k);
            keys.extend(v.map(|v| (k, v)));
        }
        let tensors: Vec<&str> = TENSORS.into_iter().filter(|t| *t != drop).collect();
        let src = keys
            .into_iter()
            .fold(StubSource::with_tensors(&tensors), |s, (k, v)| {
                s.with_key(&format!("qwen3vlmoe.{k}"), v)
            });
        DEF.facts.rules.refusal(&src, "qwen3vlmoe", 1)
    }

    #[test]
    fn what_upstream_cannot_load_or_run_is_refused_by_name() {
        assert_eq!(refusal(None, ""), None);
        for t in TENSORS {
            let got = refusal(None, t).expect(t);
            assert!(got.contains(&format!("{t} is absent")), "{got}");
        }
        for (k, v, want) in [
            ("attention.layer_norm_rms_epsilon", None, "qwen3vlmoe.cpp:7"),
            ("expert_count", None, "qwen3vlmoe.cpp:48-53"),
            ("expert_used_count", Some(0), "qwen3vlmoe.cpp:48-53"),
            ("rope.dimension_count", Some(6), "qwen3vlmoe.cpp:75"),
            ("n_deepstack_layers", Some(1), "qwen3vlmoe.cpp:157-161"),
        ] {
            let got = refusal(Some((k, v.map(GgufValue::U32))), "").expect(k);
            assert!(got.contains(want), "{k}: {got}");
        }
    }
}
