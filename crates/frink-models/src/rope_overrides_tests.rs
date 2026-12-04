//! The sentinels, the environment channel and the refusals of
//! `crate::rope_overrides`.

use super::*;

/// `common_params`' defaults are "every value the model's": the
/// sentinels resolve to no override at all.
///
/// Sabotage to confirm: make `positive` return `Some(v)` for `v == 0`
/// and the first assertion fails.
#[test]
fn llama_cpp_defaults_override_nothing() {
    assert_eq!(
        RopeOverrides::from_llama(LlamaRopeParams::default()),
        Ok(RopeOverrides::NONE)
    );
    assert!(RopeOverrides::NONE.is_empty());
}

/// `0` is "not set" for the base, the scale and the original context
/// (`llama-context.cpp:225-230`), and any negative YaRN float is "not
/// set" (`:203-206`), so `--yarn-ext-factor -1` restores the model's.
#[test]
fn the_sentinels_read_as_llama_cpp_reads_them() {
    let p = LlamaRopeParams {
        scaling_type: Some(RopeScalingType::Yarn),
        freq_base: 500_000.0,
        freq_scale: 0.25,
        yarn_orig_ctx: 8192,
        yarn_ext_factor: 0.0,
        yarn_attn_factor: -1.0,
        yarn_beta_slow: 2.0,
        yarn_beta_fast: -0.5,
    };
    let ov = RopeOverrides::from_llama(p).expect("valid");
    assert_eq!(ov.scaling_type, Some(RopeScalingType::Yarn));
    assert_eq!(ov.freq_base, Some(500_000.0));
    assert_eq!(ov.freq_scale, Some(0.25));
    assert_eq!(ov.yarn_orig_ctx, Some(8192));
    // 0 is a VALUE for the YaRN floats, not the sentinel.
    assert_eq!(ov.yarn_ext_factor, Some(0.0));
    assert_eq!(ov.yarn_attn_factor, None);
    assert_eq!(ov.yarn_beta_slow, Some(2.0));
    assert_eq!(ov.yarn_beta_fast, None);
    assert_eq!(
        ov.flags(),
        "--rope-scaling, --rope-freq-base, --rope-freq-scale/--rope-scale, --yarn-orig-ctx, \
         --yarn-ext-factor, --yarn-beta-slow"
    );
}

/// What would rotate by a meaningless value is refused, naming the
/// flag: a non-finite anything, a negative base or scale or context,
/// and a beta of 0.
#[test]
fn a_meaningless_value_is_refused_by_name() {
    let d = LlamaRopeParams::default();
    let cases = [
        (
            LlamaRopeParams {
                freq_base: -1.0,
                ..d
            },
            "--rope-freq-base",
        ),
        (
            LlamaRopeParams {
                freq_base: f32::NAN,
                ..d
            },
            "--rope-freq-base",
        ),
        (
            LlamaRopeParams {
                freq_scale: f32::INFINITY,
                ..d
            },
            "--rope-scale",
        ),
        (
            LlamaRopeParams {
                freq_scale: -0.5,
                ..d
            },
            "--rope-freq-scale",
        ),
        (
            LlamaRopeParams {
                yarn_orig_ctx: -1,
                ..d
            },
            "--yarn-orig-ctx",
        ),
        (
            LlamaRopeParams {
                yarn_ext_factor: f32::NAN,
                ..d
            },
            "--yarn-ext-factor",
        ),
        (
            LlamaRopeParams {
                yarn_attn_factor: f32::INFINITY,
                ..d
            },
            "--yarn-attn-factor",
        ),
        (
            LlamaRopeParams {
                yarn_beta_slow: 0.0,
                ..d
            },
            "--yarn-beta-slow",
        ),
        (
            LlamaRopeParams {
                yarn_beta_fast: 0.0,
                ..d
            },
            "--yarn-beta-fast",
        ),
    ];
    for (p, flag) in cases {
        let why = RopeOverrides::from_llama(p).expect_err(flag);
        assert!(why.contains(flag), "{flag}: {why}");
    }
}

/// `--rope-scaling` takes llama.cpp's three exact spellings.
#[test]
fn the_scaling_type_takes_three_exact_spellings() {
    for t in [
        RopeScalingType::None,
        RopeScalingType::Linear,
        RopeScalingType::Yarn,
    ] {
        assert_eq!(parse_scaling_type(t.name()), Ok(t));
    }
    for bad in ["YARN", "longrope", "", " yarn"] {
        assert!(parse_scaling_type(bad).is_err(), "{bad:?}");
    }
}

/// The variables `frink parity` and the dumper share: unset or empty is
/// the default, a value is the flag's, and garbage is refused naming
/// the variable.
///
/// Sabotage to confirm: swap two entries of `ENV_VARS` and the
/// base/scale assertions fail.
#[test]
fn the_environment_channel_reads_each_variable_as_its_flag() {
    let vars = |pairs: &'static [(&'static str, &'static str)]| {
        move |k: &str| {
            pairs
                .iter()
                .find(|(n, _)| *n == k)
                .map(|(_, v)| v.to_string())
        }
    };
    assert_eq!(RopeOverrides::from_vars(|_| None), Ok(RopeOverrides::NONE));
    assert_eq!(
        RopeOverrides::from_vars(vars(&[("FRINK_ROPE_FREQ_BASE", "")])),
        Ok(RopeOverrides::NONE)
    );
    let ov = RopeOverrides::from_vars(vars(&[
        ("FRINK_ROPE_SCALING", "yarn"),
        ("FRINK_ROPE_FREQ_BASE", "20000"),
        ("FRINK_ROPE_FREQ_SCALE", "0.5"),
        ("FRINK_YARN_ORIG_CTX", "512"),
        ("FRINK_YARN_EXT_FACTOR", "0.75"),
        ("FRINK_YARN_ATTN_FACTOR", "0.9"),
        ("FRINK_YARN_BETA_SLOW", "2"),
        ("FRINK_YARN_BETA_FAST", "16"),
    ]))
    .expect("valid");
    assert_eq!(
        ov,
        RopeOverrides {
            scaling_type: Some(RopeScalingType::Yarn),
            freq_base: Some(20_000.0),
            freq_scale: Some(0.5),
            yarn_orig_ctx: Some(512),
            yarn_ext_factor: Some(0.75),
            yarn_attn_factor: Some(0.9),
            yarn_beta_slow: Some(2.0),
            yarn_beta_fast: Some(16.0),
        }
    );
    for (k, v) in [
        ("FRINK_ROPE_SCALING", "ntk"),
        ("FRINK_ROPE_FREQ_BASE", "fast"),
        ("FRINK_YARN_ORIG_CTX", "1.5"),
    ] {
        let why =
            RopeOverrides::from_vars(|n| (n == k).then(|| v.to_string())).expect_err("refused");
        assert!(why.contains(k), "{k}: {why}");
    }
}

/// A sliding-window model is refused whatever the override; LongRoPE
/// factor tensors refuse everything but the base; OLMo-2 refuses a type
/// that differs from its file's. Nothing refuses no override.
///
/// Sabotage to confirm: drop the `sliding_window` arm of `refusal` and
/// the first assertion fails.
#[test]
fn the_models_frink_cannot_override_are_refused_by_name() {
    let base = RopeOverrides {
        freq_base: Some(1e6),
        ..RopeOverrides::NONE
    };
    let scale = RopeOverrides {
        freq_scale: Some(0.5),
        ..RopeOverrides::NONE
    };
    let why = base
        .refusal("gemma2", "linear", true, false)
        .expect("refused");
    assert!(
        why.contains("--rope-freq-base") && why.contains("sliding-window"),
        "{why}"
    );
    assert!(base.refusal("phi3", "longrope", false, true).is_none());
    let why = scale
        .refusal("phi3", "longrope", false, true)
        .expect("refused");
    assert!(why.contains("LongRoPE"), "{why}");
    let yarn = RopeOverrides {
        scaling_type: Some(RopeScalingType::Yarn),
        ..RopeOverrides::NONE
    };
    assert!(yarn.refusal("olmo2", "yarn", false, false).is_none());
    let why = yarn
        .refusal("olmo2", "linear", false, false)
        .expect("refused");
    assert!(why.contains("olmo2.cpp"), "{why}");
    assert!(yarn.refusal("llama", "linear", false, false).is_none());
    assert!(RopeOverrides::NONE
        .refusal("gemma2", "linear", true, true)
        .is_none());
}
