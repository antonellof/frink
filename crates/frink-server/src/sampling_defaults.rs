//! llama-server's sampling flags, and the sampling defaults a GGUF
//! carries, as the server-wide defaults a request's absent fields
//! resolve to.
//!
//! Upstream starts every request's sampling from `params_base.sampling`
//! and lets each field the body carries overwrite one
//! (`eval_llama_cmpl_schema`, `server-schema.cpp`). `params_base.sampling`
//! is built in two steps: the command line, then the model's own
//! `general.sampling.*` keys, each applied unless the flag for that field
//! was given (`common_init_sampler_from_model`, `common/common.cpp`). So
//! the order is file, then flag, then request: `llama-server --temp 0.7`
//! answers a request with no `temperature` at 0.7 whatever the GGUF says,
//! and one with `temperature: 0` greedily.
//!
//! This module is those two layers. The flags (`crate::cli::sampling`)
//! lower to ONE variable, [`ENV`], a JSON object in the request's own
//! field names, read once at startup ([`init_from_env`]). Each checkpoint
//! load lays the flags over that file's keys ([`for_file`]) into the
//! [`SamplingKnobs`] its requests fill their gaps from
//! (`SamplerModel::defaults`), so `/admin/models/load` swapping in another
//! GGUF swaps in its defaults too. The flags that are not sampler knobs
//! (`-s`, `--ignore-eos`, `-l`, the grammar flags) are in
//! [`crate::request_defaults`].
//!
//! A knob neither a flag nor the file sets keeps this server's own
//! baseline, which is NOT llama-server's: an unconfigured frink-server
//! decodes greedily with every filter off (see `crate::sampling_knobs`),
//! where llama-server samples at 0.8 with top-k 40, top-p 0.95 and min-p
//! 0.05. That difference is the server's documented default and predates
//! these flags. A GGUF that carries `general.sampling.temp` is therefore
//! sampled at that temperature with no flag, as upstream samples it; one
//! that carries nothing is greedy, as before.

use std::sync::{Arc, OnceLock};

use frink_models::sampler_order::SamplerOrder;
use frink_models::sampling::GgufSamplingDefaults;
use serde::{Deserialize, Serialize};

use crate::request_defaults::RequestDefaults;
use crate::sampling_knobs::SamplingKnobs;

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
    /// `--sampler-seq`'s characters. Apart from `samplers` because
    /// upstream treats them apart: only `--samplers` marks the chain as
    /// the user's, so a GGUF's `general.sampling.sequence` replaces a
    /// `--sampler-seq` and not a `--samplers` ([`Self::over_file`]).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) sampler_seq: Option<String>,
    /// `--mirostat`. Only 0 is served; it is kept because it masks a
    /// GGUF's `general.sampling.mirostat`, as upstream's flag does.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) mirostat: Option<i32>,
    /// `-s`: `-1` (or 4294967295, `LLAMA_DEFAULT_SEED`) is a fresh seed
    /// per request. Read by [`RequestDefaults::from_defaults`], as are
    /// the fields below it.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) seed: Option<i64>,
    /// `--ignore-eos`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) ignore_eos: Option<bool>,
    /// `-l`, each entry as typed: `TOKEN_ID(+/-)BIAS`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) logit_bias: Option<Vec<String>>,
    /// `--grammar`: GBNF text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) grammar: Option<String>,
    /// `--grammar-file`: a path, read at startup.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) grammar_file: Option<String>,
    /// `-j`: JSON Schema text.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) json_schema: Option<String>,
    /// `-jf`: a path, read at startup.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) json_schema_file: Option<String>,
}

impl SamplingDefaults {
    /// The [`ENV`] value, or the empty defaults when it is unset.
    pub(crate) fn from_env_value(value: Option<&str>) -> Result<Self, String> {
        match value {
            None => Ok(SamplingDefaults::default()),
            Some(text) => serde_json::from_str(text).map_err(|e| format!("{ENV}: {e}")),
        }
    }

    /// These defaults with a GGUF's own laid under them, as
    /// `common_init_sampler_from_model` does: each file key applies
    /// unless the flag for its field was given. The fields the file has
    /// no key for keep the flags' value or none.
    ///
    /// Exhaustive over the file's keys, no `..`: a key added to
    /// [`GgufSamplingDefaults`] and not laid here does not compile.
    pub(crate) fn over_file(&self, file: &GgufSamplingDefaults) -> SamplingDefaults {
        let GgufSamplingDefaults {
            sequence,
            top_k,
            top_p,
            min_p,
            xtc_probability,
            xtc_threshold,
            temp,
            penalty_last_n,
            penalty_repeat,
            mirostat,
        } = file;
        let mut d = self.clone();
        // `--samplers` is the only flag that marks the chain as given;
        // `--sampler-seq` does not, so the file's sequence beats it.
        if d.samplers.is_none() {
            if let Some(sequence) = sequence {
                d.samplers = Some(sequence.clone());
                d.sampler_seq = None;
            }
        }
        fn under<T: Copy>(slot: &mut Option<T>, file: &Option<T>) {
            if slot.is_none() {
                *slot = *file;
            }
        }
        under(&mut d.top_k, top_k);
        under(&mut d.top_p, top_p);
        under(&mut d.min_p, min_p);
        under(&mut d.xtc_probability, xtc_probability);
        under(&mut d.xtc_threshold, xtc_threshold);
        under(&mut d.temperature, temp);
        under(&mut d.repeat_last_n, penalty_last_n);
        under(&mut d.repeat_penalty, penalty_repeat);
        under(&mut d.mirostat, mirostat);
        d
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
            sampler_seq,
            mirostat,
            // Not sampler knobs: `RequestDefaults::from_defaults` reads
            // these.
            seed: _,
            ignore_eos: _,
            logit_bias: _,
            grammar: _,
            grammar_file: _,
            json_schema: _,
            json_schema_file: _,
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
        // Mirostat replaces the whole chain upstream
        // (`common_sampler_init`), with a stateful sampler frink lacks.
        match mirostat {
            None | Some(0) => {}
            Some(n @ (1 | 2)) => {
                return Err(format!(
                    "the default mirostat is {n}: Mirostat is not implemented. llama.cpp \
                     replaces the whole sampler chain with a stateful Mirostat sampler for it, \
                     and running the ordinary chain instead would be a different sampler. Pass \
                     --mirostat 0"
                ))
            }
            Some(other) => {
                return Err(format!(
                    "the default mirostat is {other}: expected 0 (off), 1 (Mirostat) or 2 \
                     (Mirostat 2.0)"
                ))
            }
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
        let sampler_order = match (samplers, sampler_seq) {
            (Some(_), Some(_)) => {
                return Err(
                    "the defaults name a chain twice, as samplers and as sampler_seq; set one"
                        .to_string(),
                )
            }
            (Some(names), None) => Some(
                names
                    .parse::<SamplerOrder>()
                    .map_err(|e| format!("the default samplers: {e}"))?,
            ),
            (None, Some(chars)) => Some(
                SamplerOrder::from_chars(chars)
                    .map_err(|e| format!("the default sampler_seq {chars:?}: {e}"))?,
            ),
            (None, None) => None,
        };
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

/// Everything a model's requests fill their gaps from: the knobs (the
/// flags over the GGUF's own keys) and the request defaults (the flags
/// alone). Carried by the model (`ActiveModel::sampling`), so a request
/// resolves against the checkpoint it decodes on.
///
/// `Default` is no defaults at all, what a test model is served with.
#[derive(Clone, Default)]
pub(crate) struct ServedDefaults {
    pub(crate) knobs: SamplingKnobs,
    pub(crate) request: Arc<RequestDefaults>,
}

/// What the command line set, read once.
struct Server {
    /// As written, for [`for_file`] to lay a GGUF's keys under.
    flags: SamplingDefaults,
    /// The flags alone, for a checkpoint with no GGUF behind it.
    knobs: SamplingKnobs,
    request: Arc<RequestDefaults>,
}

static SERVER: OnceLock<Server> = OnceLock::new();

/// Reads [`ENV`] into the process's defaults, refusing a value that
/// does not parse or that [`SamplingDefaults::knobs`] or
/// [`RequestDefaults::from_defaults`] refuses. Called once at startup,
/// before a model is loaded or a request resolves against them.
pub(crate) fn init_from_env() -> anyhow::Result<()> {
    let value = std::env::var(ENV).ok();
    let flags = SamplingDefaults::from_env_value(value.as_deref()).map_err(anyhow::Error::msg)?;
    let knobs = flags.knobs().map_err(anyhow::Error::msg)?;
    let request = RequestDefaults::from_defaults(&flags).map_err(anyhow::Error::msg)?;
    // A second start in one process (tests, `frink serve` restarting)
    // reads the same variable; the first value stands.
    let _ = SERVER.set(Server {
        flags,
        knobs,
        request: Arc::new(request),
    });
    Ok(())
}

/// The flags alone: what a checkpoint with no GGUF (a Kimi directory,
/// the synthetic fallback, an encoder) is served with. No defaults
/// until [`init_from_env`] ran, which is the state every unit test sees.
pub(crate) fn flags_only() -> ServedDefaults {
    SERVER
        .get()
        .map(|s| ServedDefaults {
            knobs: s.knobs.clone(),
            request: Arc::clone(&s.request),
        })
        .unwrap_or_default()
}

/// What a GGUF is served with: the flags over the file's own
/// `general.sampling.*`. Refused, naming the file's keys, where the
/// result is one [`SamplingDefaults::knobs`] refuses; the flags alone
/// passed at startup, so the file is what made it so, and a flag for
/// the same field replaces the file's value.
pub(crate) fn for_file(file: &impl frink_gguf::TensorSource) -> anyhow::Result<ServedDefaults> {
    let refused = |why: String| {
        anyhow::anyhow!(
            "the sampling defaults this GGUF carries (general.sampling.*): {why}. A flag that \
             sets the same default (--temp, --samplers, --mirostat 0, ...) replaces the file's"
        )
    };
    let gguf = GgufSamplingDefaults::from_gguf(file).map_err(refused)?;
    let none = SamplingDefaults::default();
    let flags = SERVER.get().map_or(&none, |s| &s.flags);
    Ok(ServedDefaults {
        knobs: flags.over_file(&gguf).knobs().map_err(refused)?,
        request: flags_only().request,
    })
}

#[cfg(test)]
mod load_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sampling_knobs::{SamplerModel, NO_DEFAULTS};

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
            request: &crate::request_defaults::NONE,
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
            // `sampler_seq` names the chain `samplers` does, and the
            // rest are not sampler knobs (`crate::request_defaults`).
            ..SamplingDefaults::default()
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

    /// Every key a GGUF can carry, at once.
    fn gguf_with_everything() -> GgufSamplingDefaults {
        GgufSamplingDefaults {
            sequence: Some("top_k;temperature".to_string()),
            top_k: Some(20),
            top_p: Some(0.95),
            min_p: Some(0.0),
            xtc_probability: Some(0.25),
            xtc_threshold: Some(0.2),
            temp: Some(0.6),
            penalty_last_n: Some(32),
            penalty_repeat: Some(1.05),
            mirostat: Some(0),
        }
    }

    /// **File, then flag**: each GGUF key fills only a field no flag
    /// set, as `common_init_sampler_from_model` skips a key whose flag
    /// was given; with no flag, every key lands in its own field.
    #[test]
    fn a_gguf_key_applies_under_the_flags() {
        let file = gguf_with_everything();
        let d = SamplingDefaults::default().over_file(&file);
        assert_eq!(
            d,
            SamplingDefaults {
                samplers: Some("top_k;temperature".to_string()),
                top_k: Some(20),
                top_p: Some(0.95),
                min_p: Some(0.0),
                xtc_probability: Some(0.25),
                xtc_threshold: Some(0.2),
                temperature: Some(0.6),
                repeat_last_n: Some(32),
                repeat_penalty: Some(1.05),
                mirostat: Some(0),
                ..SamplingDefaults::default()
            }
        );
        let flags = SamplingDefaults {
            temperature: Some(0.0),
            top_k: Some(5),
            samplers: Some("penalties;temperature".to_string()),
            ..SamplingDefaults::default()
        };
        let d = flags.over_file(&file);
        assert_eq!(d.temperature, Some(0.0), "--temp 0 beats the file's 0.6");
        assert_eq!(d.top_k, Some(5));
        assert_eq!(d.samplers.as_deref(), Some("penalties;temperature"));
        assert_eq!(d.top_p, Some(0.95), "no flag, so the file's");
    }

    /// `--sampler-seq` does not mark the chain as the user's upstream,
    /// so the file's sequence replaces it; with no sequence in the file
    /// it stands.
    #[test]
    fn a_gguf_sequence_replaces_sampler_seq_and_not_samplers() {
        let flags = SamplingDefaults {
            sampler_seq: Some("ekt".to_string()),
            ..SamplingDefaults::default()
        };
        let d = flags.over_file(&gguf_with_everything());
        assert_eq!(d.samplers.as_deref(), Some("top_k;temperature"));
        assert_eq!(d.sampler_seq, None);
        let kept = flags.over_file(&GgufSamplingDefaults::default());
        let order = kept.knobs().expect("valid").sampler_order.expect("a chain");
        assert_eq!(order.to_string(), "penalties;top_k;temperature");
    }

    /// The file's values reach the sampler a request with no fields is
    /// served with, and a request's own field still wins.
    #[test]
    fn a_gguf_default_reaches_a_silent_request() {
        let knobs = SamplingDefaults::default()
            .over_file(&gguf_with_everything())
            .knobs()
            .expect("valid");
        let silent = SamplingKnobs::default()
            .resolve(with(&knobs))
            .expect("served");
        assert_eq!(
            (silent.temperature, silent.top_k, silent.top_p),
            (0.6, 20, 0.95)
        );
        assert_eq!(silent.penalty_last_n, 32);
        let greedy = SamplingKnobs {
            temperature: Some(0.0),
            ..SamplingKnobs::default()
        }
        .resolve(with(&knobs))
        .expect("served");
        assert_eq!(greedy.temperature, 0.0);
    }

    /// A Mirostat the file asks for is refused, and `--mirostat 0`
    /// masks it as upstream's flag does.
    #[test]
    fn a_gguf_mirostat_is_refused_unless_the_flag_masks_it() {
        let file = GgufSamplingDefaults {
            mirostat: Some(2),
            ..GgufSamplingDefaults::default()
        };
        let err = SamplingDefaults::default()
            .over_file(&file)
            .knobs()
            .expect_err("Mirostat is not implemented");
        assert!(err.contains("mirostat"), "{err}");
        let masked = SamplingDefaults {
            mirostat: Some(0),
            ..SamplingDefaults::default()
        };
        assert!(masked.over_file(&file).knobs().is_ok());
    }
}
