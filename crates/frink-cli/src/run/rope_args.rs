//! `frink run`'s RoPE and YaRN context overrides, llama-cli's
//! `--rope-scaling`, `--rope-scale`, `--rope-freq-base`,
//! `--rope-freq-scale`, `--yarn-orig-ctx`, `--yarn-ext-factor`,
//! `--yarn-attn-factor`, `--yarn-beta-slow` and `--yarn-beta-fast`
//! (`common/arg.cpp:2329-2394` at `ee467158`).
//!
//! Each parses into the field `common_params` holds, with llama.cpp's
//! default as the "not set" sentinel, and
//! `frink_models::rope_overrides` resolves them as `llama_context`
//! does. The generic decoder applies them; the dedicated engines and a
//! draft model refuse them by name.

use clap::Args;
use frink_models::rope_overrides::{
    parse_scaling_type, LlamaRopeParams, RopeOverrides, RopeScalingType,
};

#[derive(Args, Debug, Clone)]
pub struct RopeArgs {
    /// RoPE frequency scaling method, llama.cpp's `--rope-scaling`:
    /// `none`, `linear` or `yarn`. Defaults to the model's
    /// (`rope.scaling.type`, linear when absent). `none` switches a
    /// declared scaling off.
    #[arg(
        long = "rope-scaling",
        value_name = "{none,linear,yarn}",
        value_parser = parse_scaling_type
    )]
    pub rope_scaling: Option<RopeScalingType>,

    /// RoPE context scaling factor, llama.cpp's `--rope-scale N`: expands
    /// the context by a factor of N, i.e. `--rope-freq-scale 1/N`. The
    /// later of the two wins, as upstream, where both write one field.
    #[arg(
        long = "rope-scale",
        value_name = "N",
        overrides_with = "rope_freq_scale"
    )]
    pub rope_scale: Option<f32>,

    /// RoPE base frequency, llama.cpp's `--rope-freq-base`. 0 (the
    /// default) is the model's `rope.freq_base`.
    #[arg(long = "rope-freq-base", value_name = "N", default_value_t = 0.0)]
    pub rope_freq_base: f32,

    /// RoPE frequency scaling factor, llama.cpp's `--rope-freq-scale`:
    /// expands the context by a factor of 1/N. 0 (or absent) is the
    /// model's, the inverse of `rope.scaling.factor`.
    #[arg(
        long = "rope-freq-scale",
        value_name = "N",
        overrides_with = "rope_scale"
    )]
    pub rope_freq_scale: Option<f32>,

    /// YaRN original context size of the model, llama.cpp's
    /// `--yarn-orig-ctx`. 0 (the default) is the model's
    /// `rope.scaling.original_context_length`, else its training
    /// context. It moves the YaRN ramp only.
    #[arg(long = "yarn-orig-ctx", value_name = "N", default_value_t = 0)]
    pub yarn_orig_ctx: i32,

    /// YaRN extrapolation mix factor, llama.cpp's `--yarn-ext-factor`:
    /// 0.0 is full interpolation. Negative (the default, -1) is the
    /// model's, which is 1 under YaRN and 0 otherwise.
    #[arg(long = "yarn-ext-factor", value_name = "N", default_value_t = -1.0)]
    pub yarn_ext_factor: f32,

    /// YaRN attention magnitude, llama.cpp's `--yarn-attn-factor`.
    /// Negative (the default, -1) is the model's.
    #[arg(long = "yarn-attn-factor", value_name = "N", default_value_t = -1.0)]
    pub yarn_attn_factor: f32,

    /// YaRN high correction dim (alpha), llama.cpp's `--yarn-beta-slow`.
    /// Negative (the default, -1) is the model's.
    #[arg(long = "yarn-beta-slow", value_name = "N", default_value_t = -1.0)]
    pub yarn_beta_slow: f32,

    /// YaRN low correction dim (beta), llama.cpp's `--yarn-beta-fast`.
    /// Negative (the default, -1) is the model's.
    #[arg(long = "yarn-beta-fast", value_name = "N", default_value_t = -1.0)]
    pub yarn_beta_fast: f32,
}

impl RopeArgs {
    /// The overrides as `common_params` would hold them, resolved, or
    /// the flag whose value has no meaning refused by name.
    pub fn overrides(&self) -> anyhow::Result<RopeOverrides> {
        let freq_scale = match (self.rope_scale, self.rope_freq_scale) {
            // `params.rope_freq_scale = 1.0f / std::stof(value)`.
            (Some(n), _) => 1.0 / n,
            (None, Some(s)) => s,
            (None, None) => 0.0,
        };
        RopeOverrides::from_llama(LlamaRopeParams {
            scaling_type: self.rope_scaling,
            freq_base: self.rope_freq_base,
            freq_scale,
            yarn_orig_ctx: i64::from(self.yarn_orig_ctx),
            yarn_ext_factor: self.yarn_ext_factor,
            yarn_attn_factor: self.yarn_attn_factor,
            yarn_beta_slow: self.yarn_beta_slow,
            yarn_beta_fast: self.yarn_beta_fast,
        })
        .map_err(anyhow::Error::msg)
    }
}

#[cfg(test)]
mod tests {
    use super::super::InferArgs;
    use super::*;
    use clap::Parser;

    #[derive(Parser, Debug)]
    struct Cli {
        #[command(flatten)]
        infer: InferArgs,
    }

    fn overrides(argv: &[&str]) -> anyhow::Result<RopeOverrides> {
        let mut full = vec!["frink", "-m", "m.gguf"];
        full.extend_from_slice(argv);
        Cli::try_parse_from(full)?.infer.rope.overrides()
    }

    /// No flag is no override: every default is llama.cpp's sentinel.
    ///
    /// Sabotage to confirm: give `--yarn-ext-factor` a default of 0.0
    /// and this fails.
    #[test]
    fn the_defaults_are_llama_cpps_sentinels() {
        assert_eq!(overrides(&[]).unwrap(), RopeOverrides::NONE);
        assert_eq!(
            overrides(&["--rope-freq-base", "0", "--yarn-ext-factor", "-1"]).unwrap(),
            RopeOverrides::NONE
        );
    }

    /// Each flag lands in its own field, under llama.cpp's spelling.
    #[test]
    fn each_flag_sets_its_field() {
        let ov = overrides(&[
            "--rope-scaling",
            "yarn",
            "--rope-freq-base",
            "1e6",
            "--rope-freq-scale",
            "0.25",
            "--yarn-orig-ctx",
            "32768",
            "--yarn-ext-factor",
            "0.5",
            "--yarn-attn-factor",
            "0.8",
            "--yarn-beta-slow",
            "2",
            "--yarn-beta-fast",
            "16",
        ])
        .unwrap();
        assert_eq!(
            ov,
            RopeOverrides {
                scaling_type: Some(RopeScalingType::Yarn),
                freq_base: Some(1e6),
                freq_scale: Some(0.25),
                yarn_orig_ctx: Some(32768),
                yarn_ext_factor: Some(0.5),
                yarn_attn_factor: Some(0.8),
                yarn_beta_slow: Some(2.0),
                yarn_beta_fast: Some(16.0),
            }
        );
    }

    /// `--rope-scale N` is `--rope-freq-scale 1/N`, and the two write
    /// one field upstream, so the later one wins (`common/arg.cpp:
    /// 2343,2357`).
    ///
    /// Sabotage to confirm: drop the two `overrides_with` and the
    /// third assertion fails.
    #[test]
    fn rope_scale_is_the_inverse_and_the_later_spelling_wins() {
        let scale = |argv: &[&str]| overrides(argv).unwrap().freq_scale;
        assert_eq!(scale(&["--rope-scale", "4"]), Some(0.25));
        assert_eq!(
            scale(&["--rope-freq-scale", "0.5", "--rope-scale", "4"]),
            Some(0.25)
        );
        assert_eq!(
            scale(&["--rope-scale", "4", "--rope-freq-scale", "0.5"]),
            Some(0.5)
        );
    }

    /// llama.cpp throws `invalid value` on any other type, and a value
    /// that would rotate by nothing meaningful is refused naming the
    /// flag.
    #[test]
    fn bad_values_are_refused() {
        assert!(overrides(&["--rope-scaling", "YARN"]).is_err());
        assert!(overrides(&["--rope-scaling", "longrope"]).is_err());
        let why = overrides(&["--rope-scale", "0"]).unwrap_err().to_string();
        assert!(why.contains("--rope-scale"), "{why}");
        let why = overrides(&["--yarn-orig-ctx", "-5"])
            .unwrap_err()
            .to_string();
        assert!(why.contains("--yarn-orig-ctx"), "{why}");
    }
}
