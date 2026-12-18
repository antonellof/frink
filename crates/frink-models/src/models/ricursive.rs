//! `ricursive`: `src/models/ricursive.cpp` at the pinned commit.
//!
//! GQA with per-head QK RMS over an iSWA cache, sandwich norms, NEOX
//! RoPE on the sliding layers only, and one piece no other graph here
//! had, a parameter of the V projection every host body shares rather
//! than a body of its own (ADR 0004):
//!
//! - **A value residual** (`:87,103-105,121-122,148-155`): on a file
//!   whose layers carry `attn_vres_lambda`, every layer's V is projected
//!   from `x0 + (attn_norm(h) - x0) * sigmoid(lambda)`, `x0` the scaled
//!   token embeddings ([`crate::value_residual`]). Q, K and the gate
//!   still read `attn_norm(h)`. The lambda is OPTIONAL and in every
//!   layer or in none (`:103-105` throws otherwise).
//!
//! The rest is rows:
//!
//! - **The window** (`:19-34`): the width REQUIRED and positive; the
//!   pattern a per-layer array of exactly `n_layer` entries when the
//!   file has one, else `load_swa_pattern(ml, 5)` (a scalar period, else
//!   every fifth layer full, the last of each five); at least one
//!   sliding layer (`:35-37`).
//! - **RoPE on the sliding layers only** (`:39-47,167-168`,
//!   [`rope_layers`]): `rope_pattern` optional, and when the file has
//!   one it must rotate exactly the sliding layers (`:42-47` throw), so
//!   the answer is always the sliding layers'. The sliding layers'
//!   base is `rope.freq_base_swa` when the file has it, else the model's,
//!   and their scale the model's (`:49-52`).
//! - **The clamped SwiGLU** (`:7-12,207-209`): `{arch}.swiglu_clamp`
//!   optional, a scalar or one entry per layer, each finite and
//!   non-negative, clamping the gate BEFORE the SiLU where above zero
//!   (`crate::act_layers::read_dense_swiglu_clamp`).
//! - **The gate** ([`crate::attn_gate::RICURSIVE`]): per element,
//!   sigmoid, optional, in every layer or in none (`:99-102`).
//! - **Scaling** (`:5`): `embedding_scale` optional, applied by
//!   `build_inp_embd`, so `x0` carries it too.
//! - **Attention** (`:14-16,83-84,130,161-162`): per-head QK RMS at
//!   `{head_dim}` before RoPE, REQUIRED; `kq_scale = 1/sqrt(head_dim)`;
//!   key and value widths equal. The sandwich norms are REQUIRED
//!   (`:89,95`) and applied at `:195,215`.
//! - **Tensors** (`:65-69`): `output.weight` optional, the embedding
//!   standing in for it. No bias anywhere.
//!
//! Evidence: `tests/ricursive_graphs.rs`, against libllama.
//!
//! # Evidence notes: `ricursive`
//!
//! tests/ricursive_graphs.rs: a value residual on every layer with a
//! different lambda on each, an embedding scale it carries into V, a
//! per-layer clamp that binds, a per-element gate, a pattern array whose
//! full layers are not the default's with the matching `rope_pattern`
//! and a sliding base of its own; a plain fixture with none of the
//! optional pieces (the default period, the tied head); refusal fixtures
//! for a lambda on one layer only and a `rope_pattern` that rotates a
//! full layer; and a 32-step decode.

use frink_gguf::{GgufValue, TensorSource};

use super::facts::{ArchFacts, FfnFacts, HparamRules, ScalingFacts, SwaFacts, TensorFacts};
use super::ModelDef;
use crate::arch::{ArchProfile, MemoryKind, QkNormStyle};
use crate::capability::SwaPattern;
use crate::rope_layers::RopeLayers;
use crate::swa_layers::PatternKeyRead;

/// `ricursive.cpp:40-47`: `rope_pattern = is_swa_impl`, and any other
/// pattern throws, so the sliding layers rotate and the full ones are
/// NoPE.
pub fn rope_layers(_arch: &str, _n_layers: usize, _window: bool, _dense: usize) -> RopeLayers {
    RopeLayers::SlidingOnly
}

pub const FACTS: ArchFacts = ArchFacts {
    ffn: FfnFacts {
        clamp_before_silu: true,
        dense_swiglu_clamp: Some("src/models/ricursive.cpp:7-12,207-209"),
        ..ArchFacts::DEFAULT.ffn
    },
    swa: SwaFacts {
        // `:31-33`: `load_swa_pattern(ml, 5)`, full iff `il % 5 == 4`.
        default_layout: Some(SwaPattern {
            period: 5,
            dense_first: false,
        }),
        window_required: Some("ricursive.cpp:19-22"),
        rope_base_follows_model: true,
        rope_scale_follows_model: true,
        pattern_key_read: PatternKeyRead::ArrayThenScalar,
        ..ArchFacts::DEFAULT.swa
    },
    scaling: ScalingFacts {
        multipliers: crate::scalar_multipliers::MultiplierSupport::EMBEDDING_ONLY,
        ..ArchFacts::DEFAULT.scaling
    },
    tensors: TensorFacts {
        attn_gate: Some(crate::attn_gate::RICURSIVE),
        // `:78-80`: `create_tensor` for each of Q, K and V, no bias.
        qkv_tensors: crate::qkv_fused::QkvTensors::SplitUnbiased,
        value_residual: Some("src/models/ricursive.cpp:87,103-105,121-122,148-155"),
        ..ArchFacts::DEFAULT.tensors
    },
    rules: HparamRules {
        rope_layers,
        load_checks,
        config_checks,
        required_keys: &[
            ("attention.layer_norm_rms_epsilon", "ricursive.cpp:4"),
            ("attention.sliding_window", "ricursive.cpp:19"),
        ],
        ..HparamRules::LEGACY
    },
    ..ArchFacts::DEFAULT
};

pub const DEF: ModelDef = ModelDef {
    names: &["ricursive"],
    source: "src/models/ricursive.cpp",
    // `ricursive` was NEW CODE in `NEOX_ROPE_TRIAGED` on its value
    // residual and is audited now (`crate::models::ricursive`). Per-head
    // QK norm at `{head_dim}` (`ricursive.cpp:83-84,161-162`), `iswa` KV
    // (`:126`), NEOX (`llama-model.cpp`'s RICURSIVE row).
    profile: ArchProfile::gqa_neox("ricursive")
        .with_memory(MemoryKind::KvIswa)
        .with_qk_norm(QkNormStyle::PerHead),
    facts: FACTS,
    evidence: Some(
        "tests/ricursive_graphs.rs: fixtures whose every layer projects V from a mix of its \
         normed input and the scaled token embeddings, under a per-layer clamped SwiGLU, a \
         per-element gate, sandwich norms and NoPE full layers, against libllama's logits and \
         a 32-step greedy decode",
    ),
};

/// The throws in `load_arch_hparams` / `load_arch_tensors` that need the
/// file alone, beyond the REQUIRED keys.
fn load_checks(file: &dyn TensorSource, arch: &str, n_layers: usize) -> Option<String> {
    let key = |s: &str| format!("{arch}.{s}");
    let u = |s: &str| file.metadata_u64(&key(s));
    // `:14-16`: the key and value widths, each defaulting to
    // `n_embd / n_head`, must be equal.
    let n_head = match file.metadata(&key("attention.head_count")) {
        Some(GgufValue::Array(items)) => items.first().and_then(GgufValue::as_u64),
        Some(v) => v.as_u64(),
        None => None,
    }
    .filter(|&h| h > 0);
    let default_width = u("embedding_length").zip(n_head).map(|(e, h)| e / h);
    let k = u("attention.key_length").or(default_width);
    let v = u("attention.value_length").or(default_width);
    if let (Some(k), Some(v)) = (k, v) {
        if k != v {
            return Some(format!(
                "attention.key_length {k} and attention.value_length {v} differ; \
                 ricursive.cpp:14-16 throws"
            ));
        }
    }
    // `:20-22`: a zero window throws.
    if u("attention.sliding_window") == Some(0) {
        return Some("attention.sliding_window is 0; ricursive.cpp:20-22 requires it > 0".into());
    }
    // `:24-29`: a pattern ARRAY must have one entry per layer, where
    // `load_swa_pattern` alone would bound it only by LLAMA_MAX_LAYERS.
    if let Some(GgufValue::Array(items)) = file.metadata(&key("attention.sliding_window_pattern")) {
        if items.len() != n_layers {
            return Some(format!(
                "attention.sliding_window_pattern has {} entries for {n_layers} layers; \
                 ricursive.cpp:24-29 requires one per layer",
                items.len()
            ));
        }
    }
    // `:99-105`: the gate and the lambda are per-model switches, in
    // every layer or in none.
    for t in ["attn_gate.weight", "attn_vres_lambda.weight"] {
        let has = |l: usize| file.find_tensor(&format!("blk.{l}.{t}")).is_some();
        if let Some(l) = (1..n_layers).find(|&l| has(l) != has(0)) {
            return Some(format!(
                "`{t}` is in layer {} and not in layer {}; ricursive.cpp:99-105 require it in \
                 every layer or in none",
                if has(0) { 0 } else { l },
                if has(0) { l } else { 0 },
            ));
        }
    }
    // Created with flag 0 (`:83-84,89,95`), where the generic loader
    // treats each as optional.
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
                    "`{name}` is absent; ricursive.cpp:83-95 creates it as REQUIRED"
                ));
            }
        }
    }
    None
}

/// The throws that hold the file to the sliding layers the loader
/// resolved (`:35-47`): at least one sliding layer, and a `rope_pattern`,
/// when the file has one (`get_key_or_arr`: a scalar for every layer or
/// exactly one entry per layer), that rotates exactly those layers.
fn config_checks(file: &dyn TensorSource, config: &crate::ModelConfig) -> Option<String> {
    let n = config.n_layers;
    let slides: Vec<bool> = (0..n)
        .map(|il| config.layer_sliding_window(il).is_some())
        .collect();
    if !slides.contains(&true) {
        return Some(
            "no sliding-window layer: ricursive.cpp:35-37 throws, as RoPE runs on the sliding \
             layers only and the model would have no positional encoding"
                .into(),
        );
    }
    let key = "ricursive.attention.rope_pattern";
    let rotates: Vec<bool> = match file.metadata(key)? {
        GgufValue::Array(items) if items.len() != n => {
            return Some(format!(
                "attention.rope_pattern has {} entries for {n} layers; ricursive.cpp:41 reads \
                 it with get_key_or_arr, which throws on any other length",
                items.len()
            ));
        }
        GgufValue::Array(items) => items.iter().map(flag).collect(),
        scalar => vec![flag(scalar); n],
    };
    let il = (0..n).find(|&il| rotates[il] != slides[il])?;
    Some(format!(
        "attention.rope_pattern {} layer {il}, which {}; ricursive.cpp:42-47 throws unless \
         exactly the sliding layers rotate",
        if rotates[il] {
            "rotates"
        } else {
            "does not rotate"
        },
        if slides[il] {
            "slides"
        } else {
            "does not slide"
        },
    ))
}

/// One `rope_pattern` entry as `get_arr` reads it: nonzero is true.
fn flag(v: &GgufValue) -> bool {
    match v {
        GgufValue::Bool(b) => *b,
        other => other.as_u64().is_some_and(|x| x != 0),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_source::StubSource;

    /// Keys to replace, add, or (`None`) drop.
    type Set<'a> = &'a [(&'a str, Option<GgufValue>)];

    const PER_LAYER: [&str; 4] = [
        "attn_q_norm.weight",
        "attn_k_norm.weight",
        "post_attention_norm.weight",
        "post_ffw_norm.weight",
    ];

    /// A two-layer file that passes, with `set` applied, `extra` tensors
    /// added and `drop` left out.
    fn file(set: Set, extra: &[&str], drop: &[&str]) -> StubSource {
        let mut keys = vec![
            (
                "attention.layer_norm_rms_epsilon",
                Some(GgufValue::F32(1e-5)),
            ),
            ("embedding_length", Some(GgufValue::U32(32))),
            ("attention.head_count", Some(GgufValue::U32(4))),
            ("attention.sliding_window", Some(GgufValue::U32(3))),
        ];
        for (k, v) in set {
            match keys.iter_mut().find(|(have, _)| have == k) {
                Some(slot) => slot.1 = v.clone(),
                None => keys.push((k, v.clone())),
            }
        }
        let mut names: Vec<String> = (0..2)
            .flat_map(|l| PER_LAYER.iter().map(move |t| format!("blk.{l}.{t}")))
            .collect();
        names.extend(extra.iter().map(|t| t.to_string()));
        names.retain(|t| !drop.contains(&t.as_str()));
        let refs: Vec<&str> = names.iter().map(String::as_str).collect();
        let mut src = StubSource::with_tensors(&refs);
        for (k, v) in keys {
            if let Some(v) = v {
                src = src.with_key(&format!("ricursive.{k}"), v);
            }
        }
        src
    }

    fn refusal(src: &StubSource) -> Option<String> {
        FACTS.rules.refusal(src, "ricursive", 2)
    }

    #[test]
    fn a_complete_file_passes() {
        assert_eq!(refusal(&file(&[], &[], &[])), None);
        // The gate and the lambda in every layer.
        let both = [
            "blk.0.attn_gate.weight",
            "blk.1.attn_gate.weight",
            "blk.0.attn_vres_lambda.weight",
            "blk.1.attn_vres_lambda.weight",
        ];
        assert_eq!(refusal(&file(&[], &both, &[])), None);
    }

    #[test]
    fn each_file_throw_upstream_is_a_refusal_here() {
        let short = Some(GgufValue::Array(vec![GgufValue::Bool(true)]));
        let cases: Vec<(StubSource, &str)> = vec![
            (
                file(&[("attention.layer_norm_rms_epsilon", None)], &[], &[]),
                "ricursive.cpp:4",
            ),
            (
                file(&[("attention.sliding_window", None)], &[], &[]),
                "ricursive.cpp:19",
            ),
            (
                file(
                    &[("attention.sliding_window", Some(GgufValue::U32(0)))],
                    &[],
                    &[],
                ),
                "ricursive.cpp:20-22",
            ),
            (
                file(
                    &[("attention.value_length", Some(GgufValue::U32(4)))],
                    &[],
                    &[],
                ),
                "ricursive.cpp:14-16",
            ),
            (
                file(&[("attention.sliding_window_pattern", short)], &[], &[]),
                "has 1 entries for 2 layers",
            ),
            (
                file(&[], &["blk.0.attn_vres_lambda.weight"], &[]),
                "`attn_vres_lambda.weight` is in layer 0 and not in layer 1",
            ),
            (
                file(&[], &["blk.1.attn_gate.weight"], &[]),
                "`attn_gate.weight` is in layer 1 and not in layer 0",
            ),
            (
                file(&[], &[], &["blk.1.post_ffw_norm.weight"]),
                "`blk.1.post_ffw_norm.weight` is absent",
            ),
        ];
        for (i, (src, want)) in cases.into_iter().enumerate() {
            let got = refusal(&src);
            assert!(
                got.as_deref().is_some_and(|r| r.contains(want)),
                "case {i}: {got:?} should name {want:?}"
            );
        }
    }

    /// The config side: a `rope_pattern` is held to the sliding layers
    /// the loader resolved, entry by entry or as a scalar.
    #[test]
    fn a_rope_pattern_must_rotate_exactly_the_sliding_layers() {
        let mut config = crate::config::test_dense_fixture();
        config.sliding_window = Some(3);
        let n = config.n_layers;
        config.swa_layers =
            crate::swa_layers::SwaLayers::PerLayer((0..n).map(|il| il % 2 == 0).collect());
        let with = |v: Option<GgufValue>| {
            let src = StubSource::with_tensors(&[]);
            match v {
                Some(v) => src.with_key("ricursive.attention.rope_pattern", v),
                None => src,
            }
        };
        let arr = |f: &dyn Fn(usize) -> bool| {
            Some(GgufValue::Array(
                (0..n).map(|il| GgufValue::Bool(f(il))).collect(),
            ))
        };
        assert_eq!(config_checks(&with(None), &config), None);
        assert_eq!(config_checks(&with(arr(&|il| il % 2 == 0)), &config), None);
        let flipped = config_checks(&with(arr(&|il| il == 1 || il % 2 == 0)), &config);
        assert!(
            flipped
                .as_deref()
                .is_some_and(|r| r.contains("rotates layer 1, which does not slide")),
            "{flipped:?}"
        );
        let scalar = config_checks(&with(Some(GgufValue::U32(1))), &config);
        assert!(
            scalar.as_deref().is_some_and(|r| r.contains("layer 1")),
            "{scalar:?}"
        );
        let short = config_checks(&with(Some(GgufValue::Array(vec![]))), &config);
        assert!(
            short.as_deref().is_some_and(|r| r.contains("0 entries")),
            "{short:?}"
        );
        // No sliding layer at all.
        config.swa_layers = crate::swa_layers::SwaLayers::PerLayer(vec![false; n].into());
        let none = config_checks(&with(None), &config);
        assert!(
            none.as_deref()
                .is_some_and(|r| r.contains("no sliding-window layer")),
            "{none:?}"
        );
    }
}
