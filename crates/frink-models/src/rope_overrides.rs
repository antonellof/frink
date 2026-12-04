//! llama.cpp's RoPE context overrides: `--rope-scaling`, `--rope-scale`,
//! `--rope-freq-base`, `--rope-freq-scale`, `--yarn-orig-ctx`,
//! `--yarn-ext-factor`, `--yarn-attn-factor`, `--yarn-beta-slow` and
//! `--yarn-beta-fast` (`common/arg.cpp:2329-2394` at `ee467158`).
//!
//! They are CONTEXT parameters, not model ones. `common_params` holds
//! each with a sentinel for "not set" (`common/common.h:491-497,525`:
//! `0` for the base, the scale and the original context, `-1` for the
//! four YaRN floats, `UNSPECIFIED` for the type), and `llama_context`
//! resolves each against the GGUF's own value
//! (`llama-context.cpp:203-206,221-230,259-278`):
//!
//! * the type replaces `rope.scaling.type` where it decides the context
//!   (the effective `ext_factor`, and `none` forcing a scale of 1), and
//!   nowhere the loader reads it (`hparams.rope_scaling_type_train`);
//! * the base and the scale replace the full-attention layers' values
//!   (`llama_model::get_rope_freq_base/_scale`, `llama-model.cpp:2998-
//!   3004`; how a sliding layer takes them is per graph);
//! * the original context replaces only the YaRN ramp's
//!   (`n_ctx_orig`, `llama-model.cpp:2944`); the LongRoPE pick and
//!   Mistral-3's temperature floor read `hparams.n_ctx_orig_yarn`;
//! * the YaRN floats replace the `rope.scaling.yarn_*` keys.
//!
//! `crate::loader::rope_scaling` applies them at exactly those points,
//! and [`RopeOverrides::refusal`] names the models where frink cannot.

/// `--rope-scaling`'s three values (`common/arg.cpp:2333-2336`).
/// LongRoPE is the model's to declare and has no spelling here.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeScalingType {
    None,
    Linear,
    Yarn,
}

impl RopeScalingType {
    /// The spelling `rope.scaling.type` and the flag share.
    pub fn name(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Linear => "linear",
            Self::Yarn => "yarn",
        }
    }
}

/// `--rope-scaling`'s value as llama.cpp reads it: the three exact,
/// lower-case spellings, and `invalid value` for anything else.
pub fn parse_scaling_type(value: &str) -> Result<RopeScalingType, String> {
    match value {
        "none" => Ok(RopeScalingType::None),
        "linear" => Ok(RopeScalingType::Linear),
        "yarn" => Ok(RopeScalingType::Yarn),
        other => Err(format!(
            "invalid RoPE scaling type `{other}`: llama.cpp takes none, linear or yarn"
        )),
    }
}

/// The values the command line leaves in `common_params`, sentinels
/// included, before anything resolves them. [`Default`] is
/// `common/common.h:491-497,525`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LlamaRopeParams {
    pub scaling_type: Option<RopeScalingType>,
    pub freq_base: f32,
    pub freq_scale: f32,
    pub yarn_orig_ctx: i64,
    pub yarn_ext_factor: f32,
    pub yarn_attn_factor: f32,
    pub yarn_beta_slow: f32,
    pub yarn_beta_fast: f32,
}

impl Default for LlamaRopeParams {
    fn default() -> Self {
        Self {
            scaling_type: None,
            freq_base: 0.0,
            freq_scale: 0.0,
            yarn_orig_ctx: 0,
            yarn_ext_factor: -1.0,
            yarn_attn_factor: -1.0,
            yarn_beta_slow: -1.0,
            yarn_beta_fast: -1.0,
        }
    }
}

/// The overrides a run was given, each `None` where llama.cpp's
/// sentinel says "the model's value".
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct RopeOverrides {
    pub scaling_type: Option<RopeScalingType>,
    pub freq_base: Option<f32>,
    pub freq_scale: Option<f32>,
    pub yarn_orig_ctx: Option<usize>,
    pub yarn_ext_factor: Option<f32>,
    pub yarn_attn_factor: Option<f32>,
    pub yarn_beta_slow: Option<f32>,
    pub yarn_beta_fast: Option<f32>,
}

/// The variables `frink parity` and the reference dumper
/// (`tools/llama_logits.c`) both read, so one setting reaches both sides
/// of the comparison, as `FRINK_CTK` does for `-ctk`. In flag order:
/// `--rope-scaling`, `--rope-freq-base`, `--rope-freq-scale`,
/// `--yarn-orig-ctx`, `--yarn-ext-factor`, `--yarn-attn-factor`,
/// `--yarn-beta-slow`, `--yarn-beta-fast`.
pub const ENV_VARS: [&str; 8] = [
    "FRINK_ROPE_SCALING",
    "FRINK_ROPE_FREQ_BASE",
    "FRINK_ROPE_FREQ_SCALE",
    "FRINK_YARN_ORIG_CTX",
    "FRINK_YARN_EXT_FACTOR",
    "FRINK_YARN_ATTN_FACTOR",
    "FRINK_YARN_BETA_SLOW",
    "FRINK_YARN_BETA_FAST",
];

impl RopeOverrides {
    /// No override: every value is the model's.
    pub const NONE: Self = Self {
        scaling_type: None,
        freq_base: None,
        freq_scale: None,
        yarn_orig_ctx: None,
        yarn_ext_factor: None,
        yarn_attn_factor: None,
        yarn_beta_slow: None,
        yarn_beta_fast: None,
    };

    pub fn is_empty(&self) -> bool {
        *self == Self::NONE
    }

    /// The sentinels read as llama.cpp reads them: `0` for the base, the
    /// scale and the original context, and any negative YaRN float, is
    /// "not set" (`llama-context.cpp:203-206,225-230`).
    ///
    /// What llama.cpp would turn into a meaningless rotation is refused
    /// by name instead: a non-finite value, a negative base, scale or
    /// context, and a beta of exactly 0 (the YaRN band is a log of
    /// `orig_ctx / (beta * 2 pi)`). A NaN YaRN float is "not set"
    /// upstream only by accident of `NaN >= 0` being false, so it is
    /// refused too.
    pub fn from_llama(p: LlamaRopeParams) -> Result<Self, String> {
        let positive =
            |flag: &str, v: f32| -> Result<Option<f32>, String> {
                if v == 0.0 {
                    Ok(None)
                } else if v.is_finite() && v > 0.0 {
                    Ok(Some(v))
                } else {
                    Err(format!(
                    "{flag} {v}: llama.cpp rotates by it as given, and a RoPE {} that is not a \
                     positive finite number has no meaning",
                    if flag.contains("base") { "base" } else { "scale" }
                ))
                }
            };
        let yarn = |flag: &str, v: f32| -> Result<Option<f32>, String> {
            if !v.is_finite() {
                Err(format!("{flag} {v} is not a finite number"))
            } else if v < 0.0 {
                Ok(None)
            } else {
                Ok(Some(v))
            }
        };
        let beta = |flag: &str, v: f32| -> Result<Option<f32>, String> {
            match yarn(flag, v)? {
                Some(0.0) => Err(format!(
                    "{flag} 0: llama.cpp takes the YaRN correction band from \
                     ln(original_context / (beta * 2 pi)), which has no value at 0"
                )),
                other => Ok(other),
            }
        };
        let yarn_orig_ctx = match p.yarn_orig_ctx {
            0 => None,
            n if n > 0 => Some(n as usize),
            n => {
                return Err(format!(
                    "--yarn-orig-ctx {n}: an original context length is a count of tokens"
                ))
            }
        };
        Ok(Self {
            scaling_type: p.scaling_type,
            freq_base: positive("--rope-freq-base", p.freq_base)?,
            freq_scale: positive("--rope-freq-scale (or 1 / --rope-scale)", p.freq_scale)?,
            yarn_orig_ctx,
            yarn_ext_factor: yarn("--yarn-ext-factor", p.yarn_ext_factor)?,
            yarn_attn_factor: yarn("--yarn-attn-factor", p.yarn_attn_factor)?,
            yarn_beta_slow: beta("--yarn-beta-slow", p.yarn_beta_slow)?,
            yarn_beta_fast: beta("--yarn-beta-fast", p.yarn_beta_fast)?,
        })
    }

    /// The overrides [`ENV_VARS`] name, read through `lookup` (the
    /// process environment in [`Self::from_env`]). An unset or empty
    /// variable is the flag's default; one that does not parse is
    /// refused by name, as the dumper refuses it.
    pub fn from_vars(lookup: impl Fn(&str) -> Option<String>) -> Result<Self, String> {
        let get = |i: usize| lookup(ENV_VARS[i]).filter(|v| !v.is_empty());
        let float = |i: usize, default: f32| -> Result<f32, String> {
            get(i).map_or(Ok(default), |v| {
                v.trim()
                    .parse::<f32>()
                    .map_err(|_| format!("{}={v} is not a number", ENV_VARS[i]))
            })
        };
        let d = LlamaRopeParams::default();
        Self::from_llama(LlamaRopeParams {
            scaling_type: get(0)
                .map(|v| parse_scaling_type(&v).map_err(|e| format!("{}: {e}", ENV_VARS[0])))
                .transpose()?,
            freq_base: float(1, d.freq_base)?,
            freq_scale: float(2, d.freq_scale)?,
            yarn_orig_ctx: get(3).map_or(Ok(0), |v| {
                v.trim()
                    .parse::<i64>()
                    .map_err(|_| format!("{}={v} is not an integer", ENV_VARS[3]))
            })?,
            yarn_ext_factor: float(4, d.yarn_ext_factor)?,
            yarn_attn_factor: float(5, d.yarn_attn_factor)?,
            yarn_beta_slow: float(6, d.yarn_beta_slow)?,
            yarn_beta_fast: float(7, d.yarn_beta_fast)?,
        })
    }

    /// [`Self::from_vars`] over the process environment.
    pub fn from_env() -> Result<Self, String> {
        Self::from_vars(|k| std::env::var(k).ok())
    }

    /// The flags given, for a refusal to name.
    pub fn flags(&self) -> String {
        let given = [
            ("--rope-scaling", self.scaling_type.is_some()),
            ("--rope-freq-base", self.freq_base.is_some()),
            ("--rope-freq-scale/--rope-scale", self.freq_scale.is_some()),
            ("--yarn-orig-ctx", self.yarn_orig_ctx.is_some()),
            ("--yarn-ext-factor", self.yarn_ext_factor.is_some()),
            ("--yarn-attn-factor", self.yarn_attn_factor.is_some()),
            ("--yarn-beta-slow", self.yarn_beta_slow.is_some()),
            ("--yarn-beta-fast", self.yarn_beta_fast.is_some()),
        ];
        given
            .iter()
            .filter(|(_, on)| *on)
            .map(|(f, _)| *f)
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Why frink cannot apply these overrides to this model as
    /// llama.cpp would, or `None` when it can.
    ///
    /// * **Sliding-window layers.** Which of the override and the
    ///   model's own `*_swa` values a sliding layer takes is decided per
    ///   graph: `llama_model::get_rope_params` gives it the model's
    ///   (`llama-model.cpp:2998-3004`), and six graphs override that to
    ///   give it the command line's (`cohere2.cpp:47-55`, `exaone4.cpp:
    ///   74-82`, `lfm2.cpp:137-145`, `granite-swa.cpp:117-125`,
    ///   `flint.cpp:73-81`, `limite.cpp:78-86`). frink applies the
    ///   override to every layer of a model without them, and refuses
    ///   the rest rather than pick.
    /// * **LongRoPE factor tensors.** frink re-picks the long or short
    ///   set from the run's context after load
    ///   (`ModelConfig::apply_runtime_context`), which would drop a
    ///   scaling folded on top of them. The base alone is not folded.
    /// * **A `--rope-scaling` that differs from the file's type on
    ///   OLMo-2's legacy magnitude rule** (`olmo2.cpp:3-17` reads BOTH
    ///   the trained and the context type, and frink's
    ///   `crate::yarn_magnitude` carries one).
    pub(crate) fn refusal(
        &self,
        arch: &str,
        file_type: &str,
        sliding_window: bool,
        longrope_factors: bool,
    ) -> Option<String> {
        if self.is_empty() {
            return None;
        }
        let flags = self.flags();
        if sliding_window {
            return Some(format!(
                "{flags} on a model with sliding-window layers: llama.cpp gives a sliding \
                 layer either the override or the model's own sliding-layer base and scale, \
                 per graph (llama-model.cpp:2998-3004, cohere2.cpp:47-55 and five more), and \
                 frink applies the override only to models without them"
            ));
        }
        let scales = Self {
            freq_base: None,
            ..*self
        };
        if longrope_factors && !scales.is_empty() {
            return Some(format!(
                "{} on a model with LongRoPE factor tensors (rope_factors_long/_short): frink \
                 re-picks the factor set from the context size after loading and does not \
                 compose a scaling override with it",
                scales.flags()
            ));
        }
        if let Some(kind) = self.scaling_type {
            let legacy = crate::yarn_magnitude::LEGACY_FINAL_MAGNITUDE
                .iter()
                .any(|(a, _)| *a == arch);
            if legacy && !kind.name().eq_ignore_ascii_case(file_type) {
                return Some(format!(
                    "--rope-scaling {} on a {arch} file declaring \"{file_type}\": llama.cpp's \
                     {arch} magnitude rule reads both the trained and the context scaling type \
                     (src/models/olmo2.cpp:3-17), and frink resolves it from one",
                    kind.name()
                ));
            }
        }
        None
    }
}

#[cfg(test)]
#[path = "rope_overrides_tests.rs"]
mod tests;
