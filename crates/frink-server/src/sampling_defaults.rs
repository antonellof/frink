//! llama-server's sampling flags, as the server-wide defaults a request's
//! absent fields resolve to.
//!
//! Upstream starts every request's sampling from `params_base.sampling`,
//! which the command line set, and lets each field the body carries
//! overwrite one (`eval_llama_cmpl_schema`, `server-schema.cpp`). So
//! `llama-server --temp 0.7` answers a request with no `temperature` at
//! 0.7 and one with `temperature: 0` greedily. This module is that
//! layer: the flags (`crate::cli::sampling`) lower to ONE variable,
//! [`ENV`], a JSON object in the request's own field names, read once at
//! startup into the [`SamplingKnobs`] every route's
//! `SamplingKnobs::resolve` fills its gaps from
//! (`SamplerModel::defaults`).
//!
//! A knob no flag set keeps this server's own baseline, which is NOT
//! llama-server's: an unconfigured frink-server decodes greedily with
//! every filter off (see `crate::sampling_knobs`), where llama-server
//! samples at 0.8 with top-k 40, top-p 0.95 and min-p 0.05. That
//! difference is the server's documented default and predates these
//! flags; a flag given here means exactly what it means upstream.

use std::sync::OnceLock;

use frink_models::sampler_order::SamplerOrder;
use serde::{Deserialize, Serialize};

use crate::sampling_knobs::{SamplingKnobs, NO_DEFAULTS};

/// The variable the sampling flags lower to.
pub(crate) const ENV: &str = "FRINK_SAMPLING_DEFAULTS";

/// The defaults, in llama.cpp's request field names.
///
/// `deny_unknown_fields`: a misspelt default in [`ENV`] would otherwise
/// be a knob silently left at the baseline.
#[derive(Debug, Default, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(crate) struct SamplingDefaults {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) top_k: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) top_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) min_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) top_n_sigma: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) xtc_probability: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) xtc_threshold: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) typical_p: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) repeat_last_n: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) repeat_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) presence_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) frequency_penalty: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) dry_multiplier: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) dry_base: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) dry_allowed_length: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) dry_penalty_last_n: Option<i32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) dry_sequence_breakers: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) dynatemp_range: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) dynatemp_exponent: Option<f32>,
    /// `;`-separated sampler names, `--samplers`' own spelling.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) samplers: Option<String>,
}

impl SamplingDefaults {
    /// The [`ENV`] value, or the empty defaults when it is unset.
    pub(crate) fn from_env_value(value: Option<&str>) -> Result<Self, String> {
        match value {
            None => Ok(SamplingDefaults::default()),
            Some(text) => serde_json::from_str(text).map_err(|e| format!("{ENV}: {e}")),
        }
    }

    /// These defaults as knobs, refusing what llama.cpp's flags throw on
    /// and what frink cannot run as upstream would.
    ///
    /// **Exhaustive destructure, no `..`**: a default added to the struct
    /// and not lowered here is an unused variable, and clippy is a gate.
    pub(crate) fn knobs(&self) -> Result<SamplingKnobs, String> {
        let SamplingDefaults {
            temperature,
            top_k,
            top_p,
            min_p,
            top_n_sigma,
            xtc_probability,
            xtc_threshold,
            typical_p,
            repeat_last_n,
            repeat_penalty,
            presence_penalty,
            frequency_penalty,
            dry_multiplier,
            dry_base,
            dry_allowed_length,
            dry_penalty_last_n,
            dry_sequence_breakers,
            dynatemp_range,
            dynatemp_exponent,
            samplers,
        } = self;
        for (name, value) in [
            ("temperature", temperature),
            ("top_p", top_p),
            ("min_p", min_p),
            ("top_n_sigma", top_n_sigma),
            ("xtc_probability", xtc_probability),
            ("xtc_threshold", xtc_threshold),
            ("typical_p", typical_p),
            ("repeat_penalty", repeat_penalty),
            ("presence_penalty", presence_penalty),
            ("frequency_penalty", frequency_penalty),
            ("dry_multiplier", dry_multiplier),
            ("dry_base", dry_base),
            ("dynatemp_range", dynatemp_range),
            ("dynatemp_exponent", dynatemp_exponent),
        ] {
            if value.is_some_and(f32::is_nan) {
                return Err(format!("the default {name} is NaN, which samples nothing"));
            }
        }
        // `--repeat-penalty`'s own check (`common/arg.cpp`).
        if let Some(p) = repeat_penalty {
            if !p.is_finite() || *p <= 0.0 || !(1.0 / p).is_finite() {
                return Err(format!(
                    "the default repeat_penalty {p} must be finite and greater than 0"
                ));
            }
        }
        for (name, value) in [
            ("presence_penalty", presence_penalty),
            ("frequency_penalty", frequency_penalty),
        ] {
            if value.is_some_and(|v| !v.is_finite()) {
                return Err(format!("the default {name} must be finite"));
            }
        }
        // `--repeat-last-n` and `--dry-penalty-last-n` throw on a
        // negative count upstream.
        for (name, value) in [
            ("repeat_last_n", repeat_last_n),
            ("dry_penalty_last_n", dry_penalty_last_n),
        ] {
            if value.is_some_and(|v| v < 0) {
                return Err(format!(
                    "the default {name} must be 0 or more, as llama.cpp's flag requires"
                ));
            }
        }
        // Upstream keeps its 1.75 when `--dry-base` is below 1 and says
        // nothing; a flag that silently does not take is refused here.
        if let Some(base) = dry_base.filter(|b| *b < 1.0) {
            return Err(format!(
                "the default dry_base {base} is below 1, which llama.cpp ignores without a \
                 word, keeping 1.75. Pass a base of 1 or more"
            ));
        }
        // Upstream's `--temp` is `std::max(stof(value), 0)`.
        let temperature = temperature.map(|t| t.max(0.0));
        if dynatemp_range.is_some_and(|r| r > 0.0) && temperature.unwrap_or(0.0) <= 0.0 {
            return Err(format!(
                "a default dynatemp_range of {} needs a positive default temperature: \
                 llama.cpp samples there and frink decodes greedily whenever the temperature \
                 is zero or below, and frink-server's own default temperature is 0. Pass \
                 --temp",
                dynatemp_range.unwrap_or_default()
            ));
        }
        let sampler_order = samplers
            .as_deref()
            .map(|s| s.parse::<SamplerOrder>())
            .transpose()
            .map_err(|e| format!("the default samplers: {e}"))?;
        Ok(SamplingKnobs {
            temperature,
            // A `top_k` of zero or below is off upstream
            // (`llama_sampler_top_k` with `k <= 0`), which is frink's 0.
            top_k: top_k.map(|k| usize::try_from(k).unwrap_or(0)),
            top_p: *top_p,
            min_p: *min_p,
            typical_p: *typical_p,
            top_n_sigma: *top_n_sigma,
            xtc_probability: *xtc_probability,
            xtc_threshold: *xtc_threshold,
            dry_multiplier: *dry_multiplier,
            dry_base: *dry_base,
            dry_allowed_length: *dry_allowed_length,
            dry_penalty_last_n: *dry_penalty_last_n,
            dry_sequence_breakers: dry_sequence_breakers.clone(),
            repetition_penalty: *repeat_penalty,
            presence_penalty: *presence_penalty,
            frequency_penalty: *frequency_penalty,
            penalty_last_n: repeat_last_n.map(|n| n as usize),
            sampler_order,
            dynatemp_range: *dynatemp_range,
            dynatemp_exponent: *dynatemp_exponent,
        })
    }
}

static DEFAULTS: OnceLock<SamplingKnobs> = OnceLock::new();

/// Reads [`ENV`] into the process's defaults, refusing a value that
/// does not parse or that [`SamplingDefaults::knobs`] refuses. Called
/// once at startup, before a request can resolve against them.
pub(crate) fn init_from_env() -> anyhow::Result<()> {
    let value = std::env::var(ENV).ok();
    let knobs = SamplingDefaults::from_env_value(value.as_deref())
        .and_then(|d| d.knobs())
        .map_err(|why| anyhow::anyhow!("{why}"))?;
    // A second start in one process (tests, `frink serve` restarting)
    // reads the same variable; the first value stands.
    let _ = DEFAULTS.set(knobs);
    Ok(())
}

/// The defaults every request resolves against: none until
/// [`init_from_env`] ran, which is the state every unit test sees.
pub(crate) fn server_defaults() -> &'static SamplingKnobs {
    DEFAULTS.get().unwrap_or(&NO_DEFAULTS)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling_knobs::SamplerModel;

    fn knobs(json: &str) -> Result<SamplingKnobs, String> {
        SamplingDefaults::from_env_value(Some(json))?.knobs()
    }

    /// Enough vocabulary for DRY's default breakers to tokenise.
    struct Bytes;

    impl frink_models::dry::DryVocab for Bytes {
        fn n_tokens(&self) -> usize {
            256
        }
        fn detokenize(&self, token: usize) -> String {
            char::from(token as u8).to_string()
        }
        fn tokenize(&self, text: &str) -> Vec<usize> {
            text.bytes().map(usize::from).collect()
        }
    }

    fn with(defaults: &SamplingKnobs) -> SamplerModel<'_> {
        SamplerModel {
            vocab: Some(&Bytes),
            context_size: 4096,
            defaults,
        }
    }

    /// **A default fills a gap and never overrides the request**, which
    /// is upstream's order: `params_base.sampling` first, the body's
    /// fields over it.
    #[test]
    fn a_default_fills_only_what_the_request_left_out() {
        let defaults =
            knobs(r#"{"temperature": 0.7, "top_k": 40, "dynatemp_range": 0.5}"#).expect("valid");
        let silent = SamplingKnobs::default()
            .resolve(with(&defaults))
            .expect("served");
        assert_eq!(silent.temperature, 0.7);
        assert_eq!(silent.top_k, 40);
        assert_eq!(silent.dynatemp_range, 0.5);

        let asked = SamplingKnobs {
            temperature: Some(1.2),
            top_k: Some(5),
            ..SamplingKnobs::default()
        }
        .resolve(with(&defaults))
        .expect("served");
        assert_eq!(asked.temperature, 1.2);
        assert_eq!(asked.top_k, 5);
        assert_eq!(
            asked.dynatemp_range, 0.5,
            "the request said nothing about it"
        );
    }

    /// Every field the variable accepts reaches the resolved sampler.
    /// The list is derived from the struct's own serialisation, so a
    /// field added and not lowered turns this red.
    #[test]
    fn every_default_reaches_the_sampler() {
        let full = SamplingDefaults {
            temperature: Some(0.9),
            top_k: Some(7),
            top_p: Some(0.8),
            min_p: Some(0.02),
            top_n_sigma: Some(1.5),
            xtc_probability: Some(0.3),
            xtc_threshold: Some(0.2),
            typical_p: Some(0.95),
            repeat_last_n: Some(32),
            repeat_penalty: Some(1.1),
            presence_penalty: Some(0.25),
            frequency_penalty: Some(0.5),
            dry_multiplier: Some(0.8),
            dry_base: Some(1.5),
            dry_allowed_length: Some(3),
            dry_penalty_last_n: Some(16),
            dry_sequence_breakers: Some(Vec::new()),
            dynatemp_range: Some(0.4),
            dynatemp_exponent: Some(2.0),
            samplers: Some("penalties;dry;top_k;temperature".to_string()),
        };
        let declared = serde_json::to_value(&full).expect("serialises");
        let declared = declared.as_object().expect("an object");
        let baseline = crate::response_cache::sampling_key(
            &SamplingKnobs::default()
                .resolve(with(&NO_DEFAULTS))
                .expect("served"),
        );
        let full_knobs = full.knobs().expect("valid");
        let full_key = crate::response_cache::sampling_key(
            &SamplingKnobs::default()
                .resolve(with(&full_knobs))
                .expect("served"),
        );
        for name in declared.keys() {
            // Everything but `name`, so the probe isolates it.
            let mut less = declared.clone();
            less.remove(name);
            // Dynamic temperature needs the temperature to stay on.
            if name == "temperature" {
                less.remove("dynatemp_range");
                less.remove("dynatemp_exponent");
            }
            let less: SamplingDefaults =
                serde_json::from_value(serde_json::Value::Object(less)).expect("parses");
            let less_knobs = less.knobs().expect("valid");
            let key = crate::response_cache::sampling_key(
                &SamplingKnobs::default()
                    .resolve(with(&less_knobs))
                    .expect("served"),
            );
            assert_ne!(key, full_key, "the default `{name}` changes nothing");
        }
        assert_ne!(full_key, baseline);
    }

    /// llama.cpp's flags throw on these; a variable set by hand gets the
    /// same answer.
    #[test]
    fn what_llama_cpps_flags_refuse_is_refused() {
        for bad in [
            r#"{"repeat_penalty": 0}"#,
            r#"{"repeat_penalty": -1}"#,
            r#"{"repeat_last_n": -1}"#,
            r#"{"dry_penalty_last_n": -1}"#,
            r#"{"dry_base": 0.5}"#,
            r#"{"dynatemp_range": 0.5}"#,
            r#"{"temperature": 0, "dynatemp_range": 0.5}"#,
            r#"{"samplers": "penalties;mirostat"}"#,
            r#"{"temp": 0.5}"#,
            r#"not json"#,
        ] {
            assert!(knobs(bad).is_err(), "{bad} was accepted");
        }
    }

    /// `--temp -1` is upstream's `max(-1, 0)`, greedy; a negative
    /// `top_k` is off.
    #[test]
    fn upstreams_clamps_are_applied() {
        let k = knobs(r#"{"temperature": -1, "top_k": -5}"#).expect("valid");
        assert_eq!(k.temperature, Some(0.0));
        assert_eq!(k.top_k, Some(0));
    }

    #[test]
    fn an_unset_variable_is_no_defaults() {
        let d = SamplingDefaults::from_env_value(None).expect("unset");
        assert_eq!(d, SamplingDefaults::default());
        let k = d.knobs().expect("valid");
        assert_eq!(
            crate::response_cache::sampling_key(
                &SamplingKnobs::default().resolve(with(&k)).expect("served")
            ),
            crate::response_cache::sampling_key(
                &SamplingKnobs::default()
                    .resolve(with(&NO_DEFAULTS))
                    .expect("served")
            ),
        );
    }
}
