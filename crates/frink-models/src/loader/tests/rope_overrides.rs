//! llama.cpp's RoPE context overrides (`crate::rope_overrides`) as the
//! config resolves them. Most are checked against the FILE that
//! declares the same value: llama.cpp's context resolves an override
//! and the key it replaces into the same `cparams` field
//! (`llama-context.cpp:203-230`), so the two must give one config.

use super::*;
use crate::rope_overrides::{RopeOverrides, RopeScalingType};

const NONE: RopeOverrides = RopeOverrides::NONE;

fn llama_with(
    tag: &str,
    extra: &[(&str, Kv)],
    ov: &RopeOverrides,
) -> Result<ModelConfig, LoadError> {
    let mut kvs: Vec<(&str, Kv)> = vec![
        ("general.architecture", Kv::Str("llama")),
        ("llama.block_count", Kv::U32(1)),
        ("llama.embedding_length", Kv::U32(64)),
        ("llama.attention.head_count", Kv::U32(1)),
        ("llama.attention.head_count_kv", Kv::U32(1)),
        ("llama.attention.key_length", Kv::U32(64)),
        ("llama.context_length", Kv::U32(4096)),
        ("llama.rope.freq_base", Kv::F32(10_000.0)),
    ];
    for (k, v) in extra {
        kvs.push((
            k,
            match v {
                Kv::Str(s) => Kv::Str(s),
                Kv::U32(n) => Kv::U32(*n),
                Kv::F32(f) => Kv::F32(*f),
                Kv::Arr32(a) => Kv::Arr32(a),
            },
        ));
    }
    ModelConfig::from_gguf_with_rope(&open_metadata_gguf(tag, &kvs), ov)
}

/// The RoPE half of a config: what the kernels rotate with.
fn rope_of(cfg: &ModelConfig) -> (f32, Option<Vec<f32>>, f32) {
    (
        cfg.rope_theta,
        cfg.rope_freqs.as_ref().map(|f| f.full.to_vec()),
        cfg.rope_attn_factor,
    )
}

/// `--rope-freq-base` is the base every layer of a model without
/// sliding layers rotates at (`llama-context.cpp:225`).
///
/// Sabotage to confirm: drop the `rope_overrides.freq_base` line in
/// `from_gguf_with_rope` and this fails.
#[test]
fn the_base_override_replaces_the_files_base() {
    let ov = RopeOverrides {
        freq_base: Some(500_000.0),
        ..NONE
    };
    let cfg = llama_with("ov_base", &[], &ov).expect("loads");
    assert_eq!(cfg.rope_theta, 500_000.0);
    assert_eq!(cfg.layer_rope_theta(0), Some(500_000.0));
    let file = llama_with(
        "ov_base_file",
        &[("llama.rope.freq_base", Kv::F32(500_000.0))],
        &NONE,
    )
    .expect("loads");
    assert_eq!(rope_of(&cfg), rope_of(&file));
}

/// `--rope-freq-scale 0.25` (and `--rope-scale 4`) on a file with no
/// declared type is linear scaling by 4, the type llama.cpp defaults to
/// (`llama-model.cpp:1714-1715`), exactly as the file declaring factor 4.
#[test]
fn the_scale_override_is_the_declared_factor() {
    let ov = RopeOverrides {
        freq_scale: Some(0.25),
        ..NONE
    };
    let cfg = llama_with("ov_lin", &[], &ov).expect("loads");
    let file = llama_with(
        "ov_lin_file",
        &[("llama.rope.scaling.factor", Kv::F32(4.0))],
        &NONE,
    )
    .unwrap();
    assert_eq!(rope_of(&cfg), rope_of(&file));
    assert_eq!(cfg.rope_freqs.unwrap().full[0], 4.0);
    // An override REPLACES the declared factor rather than composing.
    let over = llama_with(
        "ov_lin_over",
        &[("llama.rope.scaling.factor", Kv::F32(8.0))],
        &ov,
    )
    .unwrap();
    assert_eq!(rope_of(&over), rope_of(&file));
}

/// `--rope-scaling none` forces a scale of 1 (`llama-context.cpp:263-
/// 265`): a file declaring linear scaling by 8 rotates unscaled.
#[test]
fn the_none_type_switches_a_declared_scaling_off() {
    let ov = RopeOverrides {
        scaling_type: Some(RopeScalingType::None),
        ..NONE
    };
    let declared = [("llama.rope.scaling.factor", Kv::F32(8.0))];
    let cfg = llama_with("ov_none", &declared, &ov).expect("loads");
    assert!(cfg.rope_freqs.is_none());
    assert_eq!(cfg.rope_attn_factor, 1.0);
    assert!(llama_with("ov_none_base", &declared, &NONE)
        .unwrap()
        .rope_freqs
        .is_some());
}

/// `--rope-scaling yarn --rope-freq-scale 0.125 --yarn-orig-ctx 131072`
/// on a plain file is the YaRN the same three keys declare: the band
/// divisors AND the magnitude (`get_yarn_attn_factor`).
///
/// Sabotage to confirm: make `effective_type` ignore `ov.scaling_type`
/// and this fails (the override loads as linear).
#[test]
fn yarn_from_the_command_line_is_yarn_from_the_file() {
    let ov = RopeOverrides {
        scaling_type: Some(RopeScalingType::Yarn),
        freq_scale: Some(0.125),
        yarn_orig_ctx: Some(131_072),
        ..NONE
    };
    let cfg = llama_with("ov_yarn", &[], &ov).expect("loads");
    let file = llama_with(
        "ov_yarn_file",
        &[
            ("llama.rope.scaling.type", Kv::Str("yarn")),
            ("llama.rope.scaling.factor", Kv::F32(8.0)),
            (
                "llama.rope.scaling.original_context_length",
                Kv::U32(131_072),
            ),
        ],
        &NONE,
    )
    .unwrap();
    assert_eq!(rope_of(&cfg), rope_of(&file));
    assert!(cfg.rope_attn_factor > 1.2, "the YaRN magnitude applies");
    // `--yarn-orig-ctx` reaches the ramp only; the LongRoPE pick and
    // the temperature floor keep the model's (`llama-model.cpp:3014`).
    assert_eq!(cfg.rope_orig_ctx, Some(4096));
}

/// The four YaRN floats replace their keys: the betas move the bands,
/// an ext factor of 0 takes the attn-factor value as the magnitude
/// (`llama-model.cpp:2973-2975`).
#[test]
fn the_yarn_floats_replace_their_keys() {
    let yarn = [
        ("llama.rope.scaling.type", Kv::Str("yarn")),
        ("llama.rope.scaling.factor", Kv::F32(8.0)),
    ];
    let with_keys = |tag: &str, keys: &[(&str, Kv)]| {
        let mut all: Vec<(&str, Kv)> = yarn
            .iter()
            .map(|(k, v)| {
                (
                    *k,
                    if let Kv::Str(s) = v {
                        Kv::Str(s)
                    } else {
                        Kv::F32(8.0)
                    },
                )
            })
            .collect();
        for (k, v) in keys {
            all.push((
                k,
                if let Kv::F32(f) = v {
                    Kv::F32(*f)
                } else {
                    unreachable!()
                },
            ));
        }
        llama_with(tag, &all, &NONE).unwrap()
    };
    let ov = RopeOverrides {
        yarn_beta_fast: Some(16.0),
        yarn_beta_slow: Some(2.0),
        yarn_ext_factor: Some(0.0),
        yarn_attn_factor: Some(0.75),
        ..NONE
    };
    let cfg = llama_with("ov_floats", &yarn, &ov).expect("loads");
    let file = with_keys(
        "ov_floats_file",
        &[
            ("llama.rope.scaling.yarn_beta_fast", Kv::F32(16.0)),
            ("llama.rope.scaling.yarn_beta_slow", Kv::F32(2.0)),
            ("llama.rope.scaling.yarn_ext_factor", Kv::F32(0.0)),
            ("llama.rope.scaling.yarn_attn_factor", Kv::F32(0.75)),
        ],
    );
    assert_eq!(rope_of(&cfg), rope_of(&file));
    assert_eq!(cfg.rope_attn_factor, 0.75);
    let plain = llama_with("ov_floats_plain", &yarn, &NONE).unwrap();
    assert_ne!(
        rope_of(&cfg).1,
        rope_of(&plain).1,
        "the betas moved the bands"
    );
}

/// What frink does not build is refused as the same file would be: a
/// YaRN ramp mixed into linear scaling, a compressing factor, and a
/// model with sliding layers.
#[test]
fn what_frink_cannot_build_is_refused_by_name() {
    let refused = |tag: &str, extra: &[(&str, Kv)], ov: RopeOverrides, want: &str| {
        let err = llama_with(tag, extra, &ov).expect_err(tag).to_string();
        assert!(err.contains(want), "{tag}: {err}");
    };
    refused(
        "ov_lin_ext",
        &[],
        RopeOverrides {
            freq_scale: Some(0.5),
            yarn_ext_factor: Some(1.0),
            ..NONE
        },
        "yarn_ext_factor",
    );
    refused(
        "ov_compress",
        &[],
        RopeOverrides {
            scaling_type: Some(RopeScalingType::Yarn),
            freq_scale: Some(2.0),
            ..NONE
        },
        "--rope-freq-scale 2",
    );
    refused(
        "ov_compress_lin",
        &[],
        RopeOverrides {
            freq_scale: Some(2.0),
            ..NONE
        },
        "--rope-freq-scale 2",
    );
    let err = ModelConfig::from_gguf_with_rope(
        &open_metadata_gguf(
            "ov_swa",
            &[
                ("general.architecture", Kv::Str("gemma2")),
                ("gemma2.block_count", Kv::U32(2)),
                ("gemma2.embedding_length", Kv::U32(256)),
                ("gemma2.attention.head_count", Kv::U32(1)),
                ("gemma2.attention.head_count_kv", Kv::U32(1)),
                ("gemma2.attention.key_length", Kv::U32(256)),
                ("gemma2.attention.value_length", Kv::U32(256)),
                ("gemma2.rope.freq_base", Kv::F32(10_000.0)),
                ("gemma2.attention.sliding_window", Kv::U32(4096)),
            ],
        ),
        &RopeOverrides {
            freq_base: Some(20_000.0),
            ..NONE
        },
    )
    .expect_err("a sliding-window model is refused")
    .to_string();
    assert!(err.contains("sliding-window"), "{err}");
}
