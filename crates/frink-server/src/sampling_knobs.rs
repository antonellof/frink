//! The sampler knobs an OpenAI request body carries, resolved to
//! [`SamplingParams`] in exactly one place.
//!
//! `/v1/chat/completions` and `/v1/completions` cannot share a request
//! struct -- their bodies are genuinely different shapes -- so each
//! names its own wire fields. What they must NOT each own is the
//! mapping: which knobs exist, and what each one means when the caller
//! said nothing. That copy had already drifted. `/v1/completions`
//! hardcoded `top_k: 0` and `repetition_penalty: 1.0` while the chat
//! route read both off the request, so four real sampler fields were
//! dropped by serde on one route and honoured on the other -- the same
//! defect as `logit_bias`, four more times.
//!
//! So the knobs are one struct and the defaults are one function. A knob
//! added here is added to both routes at once, or to neither.

use frink_models::dry::{DryRequest, DryVocab, DryVocabMissing};
use frink_models::sampler_order::SamplerOrder;
use frink_models::sampling::SamplingParams;

/// How many recent tokens the repetition/presence/frequency penalties
/// look at. llama.cpp's `penalty_last_n` default (`common/common.h:238`);
/// the OpenAI wire has no field for it on either route.
const DEFAULT_PENALTY_LAST_N: usize = 64;

/// One request's sampler knobs, each `None` when the caller said
/// nothing about it.
#[derive(Debug, Default, Clone)]
pub(crate) struct SamplingKnobs {
    pub(crate) temperature: Option<f32>,
    pub(crate) top_p: Option<f32>,
    /// llama.cpp's `--min-p`: keep only candidates at least this
    /// fraction as likely as the most likely one.
    ///
    /// `None` resolves to `0.0` (off), NOT to llama.cpp's CLI default of
    /// 0.05. A server that quietly truncated every request nobody
    /// configured would be a behaviour change no caller asked for, and
    /// an HTTP client is not running llama.cpp's command line. The
    /// number lives on the CLI flag, where the person who typed it can
    /// see it: `frink-server --min-p 0.05` makes it the default
    /// (`crate::sampling_defaults`).
    pub(crate) min_p: Option<f32>,
    pub(crate) top_k: Option<usize>,
    /// llama.cpp's `typical_p` / `typ_p`. `None` resolves to `1.0`,
    /// which is off and is also upstream's default.
    pub(crate) typical_p: Option<f32>,
    /// llama.cpp's `top_n_sigma`. `None` resolves to `-1.0`, off.
    pub(crate) top_n_sigma: Option<f32>,
    /// llama.cpp's `xtc_probability`. `None` resolves to `0.0`, off.
    pub(crate) xtc_probability: Option<f32>,
    /// llama.cpp's `xtc_threshold`. `None` resolves to upstream's
    /// `0.1`, which is NOT itself a disabling value -- the probability
    /// is what switches XTC off -- so a request that sets only the
    /// threshold still gets no XTC.
    pub(crate) xtc_threshold: Option<f32>,
    /// llama.cpp's `dry_multiplier`. `None` resolves to `0.0`, off.
    pub(crate) dry_multiplier: Option<f32>,
    /// llama.cpp's `dry_base`, default 1.75.
    pub(crate) dry_base: Option<f32>,
    /// llama.cpp's `dry_allowed_length`, default 2.
    pub(crate) dry_allowed_length: Option<i32>,
    /// llama.cpp's `dry_penalty_last_n`, default 64 (`-1` is the context).
    pub(crate) dry_penalty_last_n: Option<i32>,
    /// llama.cpp's `dry_sequence_breakers`. `None` is llama.cpp's own
    /// four defaults; an explicit empty list is "no breakers", which is
    /// what `--dry-sequence-breaker none` asks for on the command line.
    pub(crate) dry_sequence_breakers: Option<Vec<String>>,
    pub(crate) repetition_penalty: Option<f32>,
    pub(crate) presence_penalty: Option<f32>,
    pub(crate) frequency_penalty: Option<f32>,
    /// llama.cpp's `repeat_last_n`: how many recent tokens the three
    /// penalties look back over. `0` disables them entirely.
    ///
    /// Only llama.cpp's native `/completion` wire has a field for this;
    /// neither OpenAI route does, so both leave it `None` and get
    /// [`DEFAULT_PENALTY_LAST_N`]. It lives here rather than on that one
    /// route because it is a sampler knob, and the whole point of this
    /// struct is that no route owns its own copy of what a knob means.
    pub(crate) penalty_last_n: Option<usize>,
    /// llama.cpp's `samplers`: the ORDER the chain runs in.
    ///
    /// Already validated -- every route parses it through
    /// [`crate::unsupported_sampling::parse_sampler_order`], which
    /// refuses an unknown or unimplemented sampler BY NAME before the
    /// request reaches here. `None` is a request that said nothing,
    /// which resolves to frink's default chain and therefore samples
    /// exactly what it did before this field existed.
    pub(crate) sampler_order: Option<SamplerOrder>,
    /// llama.cpp's `dynatemp_range`. `None` resolves to `0.0`, off.
    pub(crate) dynatemp_range: Option<f32>,
    /// llama.cpp's `dynatemp_exponent`. `None` resolves to upstream's
    /// `1.0`, read only while the range is positive.
    pub(crate) dynatemp_exponent: Option<f32>,
}

/// The sampler fields llama.cpp's chain gained over OpenAI's schema,
/// as ONE `#[serde(flatten)]`ed struct rather than nine fields repeated
/// in three request bodies.
///
/// `/v1/chat/completions`, `/v1/completions` and llama.cpp's native
/// `/completion` are genuinely different shapes and cannot share a
/// request struct -- but they can share this. Nine fields written out
/// three times is nine chances to add one to two routes, and that exact
/// defect has already shipped here twice: `logit_bias` declared on one
/// route and not the other, and four sampler fields hardcoded on
/// `/v1/completions` while the chat route read them.
///
/// The names are llama.cpp's server's own, so a client written against
/// upstream works here unchanged.
#[derive(Debug, Default, Clone, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default)]
pub(crate) struct ExtraSamplerFields {
    pub(crate) typical_p: Option<f32>,
    pub(crate) top_n_sigma: Option<f32>,
    pub(crate) xtc_probability: Option<f32>,
    pub(crate) xtc_threshold: Option<f32>,
    pub(crate) dry_multiplier: Option<f32>,
    pub(crate) dry_base: Option<f32>,
    pub(crate) dry_allowed_length: Option<i32>,
    pub(crate) dry_penalty_last_n: Option<i32>,
    pub(crate) dry_sequence_breakers: Option<Vec<String>>,
    pub(crate) dynatemp_range: Option<f32>,
    pub(crate) dynatemp_exponent: Option<f32>,
}

impl ExtraSamplerFields {
    /// Copy these onto a [`SamplingKnobs`].
    ///
    /// **Exhaustive destructure, no `..`**, for the same reason
    /// [`SamplingKnobs::resolve`] has one: a field added to the wire
    /// struct and not copied here is an unused variable, and
    /// `cargo clippy -- -D warnings` is a gate. A caller's field would
    /// otherwise be deserialized, discarded, and answered with a 200.
    pub(crate) fn apply(&self, knobs: &mut SamplingKnobs) {
        let ExtraSamplerFields {
            typical_p,
            top_n_sigma,
            xtc_probability,
            xtc_threshold,
            dry_multiplier,
            dry_base,
            dry_allowed_length,
            dry_penalty_last_n,
            dry_sequence_breakers,
            dynatemp_range,
            dynatemp_exponent,
        } = self;
        knobs.typical_p = *typical_p;
        knobs.top_n_sigma = *top_n_sigma;
        knobs.xtc_probability = *xtc_probability;
        knobs.xtc_threshold = *xtc_threshold;
        knobs.dry_multiplier = *dry_multiplier;
        knobs.dry_base = *dry_base;
        knobs.dry_allowed_length = *dry_allowed_length;
        knobs.dry_penalty_last_n = *dry_penalty_last_n;
        knobs.dry_sequence_breakers = dry_sequence_breakers.clone();
        knobs.dynatemp_range = *dynatemp_range;
        knobs.dynatemp_exponent = *dynatemp_exponent;
    }
}

/// The model facts the sampler needs that a request body cannot carry:
/// the vocabulary DRY's sequence breakers are tokenised against, and the
/// context size `dry_penalty_last_n = -1` resolves to.
///
/// Passed rather than looked up, because the route already holds the
/// pinned `ActiveModel` and a second lookup could see a different model
/// after `/admin/models/load`.
#[derive(Clone, Copy)]
pub(crate) struct SamplerModel<'a> {
    /// `None` for a checkpoint with no real vocabulary (the
    /// synthetic-weight fallback), which makes DRY a refusal rather
    /// than a sampler that silently ignores its breakers.
    pub(crate) vocab: Option<&'a dyn DryVocab>,
    /// llama.cpp's `n_ctx_train`. `usize::MAX` when this server could
    /// not price a ceiling for the model: that reads as "no ceiling
    /// smaller than the sequence itself", which is what upstream's
    /// clamp degenerates to, and is derived rather than a chosen
    /// constant that would silently truncate someone's window.
    pub(crate) context_size: usize,
    /// The defaults llama-server's sampling flags set, over the GGUF's
    /// own `general.sampling.*` (`crate::sampling_defaults`): what a
    /// knob the request left out resolves to before this server's own
    /// baseline does.
    pub(crate) defaults: &'a SamplingKnobs,
    /// `-s`, `--ignore-eos`, `-l` and the grammar flags
    /// (`crate::request_defaults`).
    pub(crate) request: &'a crate::request_defaults::RequestDefaults,
}

/// No server-wide defaults: every gap resolves to the baseline. For
/// tests; a served model carries its own (`ActiveModel::sampling`).
#[cfg(test)]
pub(crate) static NO_DEFAULTS: SamplingKnobs = SamplingKnobs {
    temperature: None,
    top_p: None,
    min_p: None,
    top_k: None,
    typical_p: None,
    top_n_sigma: None,
    xtc_probability: None,
    xtc_threshold: None,
    dry_multiplier: None,
    dry_base: None,
    dry_allowed_length: None,
    dry_penalty_last_n: None,
    dry_sequence_breakers: None,
    repetition_penalty: None,
    presence_penalty: None,
    frequency_penalty: None,
    penalty_last_n: None,
    sampler_order: None,
    dynatemp_range: None,
    dynatemp_exponent: None,
};

/// Why a request's knobs cannot be resolved into a sampler this server
/// runs as llama.cpp would.
#[derive(Debug)]
pub(crate) enum KnobsRefused {
    /// DRY asked for against a checkpoint with no vocabulary.
    Dry(DryVocabMissing),
    /// Dynamic temperature over a temperature of zero or below.
    /// llama.cpp samples there (its chain ends in `dist`, not
    /// `greedy`, whenever `dynatemp_range` is non-zero, and
    /// `temp_ext` picks a temperature up to `range` per token); frink
    /// decodes greedily before the chain runs whenever the temperature
    /// is zero or below.
    GreedyDynatemp { temperature: f32, range: f32 },
    /// A penalty no draw can be made under
    /// ([`frink_models::sampling::penalty_refusal`]).
    Penalty(String),
}

impl KnobsRefused {
    /// The 501 a route answers with, naming the field.
    pub(crate) fn refusal(&self, route: &str) -> crate::ApiError {
        match self {
            KnobsRefused::Penalty(why) => {
                crate::invalid_request(&format!("{route}: {why}"), "repeat_penalty")
            }
            KnobsRefused::Dry(e) => {
                crate::unsupported_feature(&format!("`dry_multiplier` on {route}: {e}"))
            }
            KnobsRefused::GreedyDynatemp { temperature, range } => {
                crate::unsupported_feature(&format!(
                    "`dynatemp_range` {range} with `temperature` {temperature} on {route}: \
                     llama.cpp samples here, picking a temperature up to {} per token, and \
                     frink decodes greedily whenever the temperature is zero or below. Send a \
                     positive `temperature`",
                    temperature + range
                ))
            }
        }
    }
}

impl SamplerModel<'_> {
    /// No vocabulary and no ceiling.
    ///
    /// For tests that resolve knobs without loading a checkpoint, and
    /// it is deliberately the one value that makes DRY a REFUSAL rather
    /// than a silently breaker-less sampler -- so a test that wants DRY
    /// has to say which vocabulary it wants it against.
    #[cfg(test)]
    pub(crate) fn absent() -> Self {
        SamplerModel {
            vocab: None,
            context_size: usize::MAX,
            defaults: &NO_DEFAULTS,
            request: &crate::request_defaults::NONE,
        }
    }
}

impl SamplingKnobs {
    /// This request's knobs, each gap filled from `defaults`: what
    /// llama.cpp's server does when it starts a request's params from
    /// `params_base.sampling` (`eval_llama_cmpl_schema`) and lets each
    /// field the body carries overwrite one.
    ///
    /// Exhaustive, with no `..`, for the reason [`Self::resolve`]
    /// gives.
    pub(crate) fn over(&self, defaults: &SamplingKnobs) -> SamplingKnobs {
        let SamplingKnobs {
            temperature,
            top_p,
            min_p,
            top_k,
            typical_p,
            top_n_sigma,
            xtc_probability,
            xtc_threshold,
            dry_multiplier,
            dry_base,
            dry_allowed_length,
            dry_penalty_last_n,
            dry_sequence_breakers,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            penalty_last_n,
            sampler_order,
            dynatemp_range,
            dynatemp_exponent,
        } = self;
        SamplingKnobs {
            temperature: temperature.or(defaults.temperature),
            top_p: top_p.or(defaults.top_p),
            min_p: min_p.or(defaults.min_p),
            top_k: top_k.or(defaults.top_k),
            typical_p: typical_p.or(defaults.typical_p),
            top_n_sigma: top_n_sigma.or(defaults.top_n_sigma),
            xtc_probability: xtc_probability.or(defaults.xtc_probability),
            xtc_threshold: xtc_threshold.or(defaults.xtc_threshold),
            dry_multiplier: dry_multiplier.or(defaults.dry_multiplier),
            dry_base: dry_base.or(defaults.dry_base),
            dry_allowed_length: dry_allowed_length.or(defaults.dry_allowed_length),
            dry_penalty_last_n: dry_penalty_last_n.or(defaults.dry_penalty_last_n),
            dry_sequence_breakers: dry_sequence_breakers
                .clone()
                .or_else(|| defaults.dry_sequence_breakers.clone()),
            repetition_penalty: repetition_penalty.or(defaults.repetition_penalty),
            presence_penalty: presence_penalty.or(defaults.presence_penalty),
            frequency_penalty: frequency_penalty.or(defaults.frequency_penalty),
            penalty_last_n: penalty_last_n.or(defaults.penalty_last_n),
            sampler_order: sampler_order.or(defaults.sampler_order),
            dynatemp_range: dynatemp_range.or(defaults.dynatemp_range),
            dynatemp_exponent: dynatemp_exponent.or(defaults.dynatemp_exponent),
        }
    }

    /// Fill every gap the request left with this server's default.
    ///
    /// **The destructure is exhaustive ON PURPOSE, with no `..`.** A
    /// knob added to this struct and not read here is an `unused
    /// variable` warning, and `cargo clippy -- -D warnings` is a gate in
    /// this repo, so it does not compile. That is the whole defence
    /// against the defect this module's header describes: a field the
    /// wire accepts, serde deserializes, and the sampler never sees.
    pub(crate) fn resolve(&self, model: SamplerModel<'_>) -> Result<SamplingParams, KnobsRefused> {
        let SamplingKnobs {
            temperature,
            top_p,
            min_p,
            top_k,
            typical_p,
            top_n_sigma,
            xtc_probability,
            xtc_threshold,
            dry_multiplier,
            dry_base,
            dry_allowed_length,
            dry_penalty_last_n,
            dry_sequence_breakers,
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
            penalty_last_n,
            sampler_order,
            dynatemp_range,
            dynatemp_exponent,
        } = &self.over(model.defaults);
        let defaults = DryRequest::default();
        let dry = DryRequest {
            multiplier: dry_multiplier.unwrap_or(defaults.multiplier),
            base: dry_base.unwrap_or(defaults.base),
            allowed_length: dry_allowed_length.unwrap_or(defaults.allowed_length),
            penalty_last_n: dry_penalty_last_n.unwrap_or(defaults.penalty_last_n),
            sequence_breakers: dry_sequence_breakers
                .clone()
                .unwrap_or(defaults.sequence_breakers),
        };
        let temperature = temperature.unwrap_or(0.0);
        let dynatemp_range = dynatemp_range.unwrap_or(0.0);
        if dynatemp_range > 0.0 && temperature <= 0.0 {
            return Err(KnobsRefused::GreedyDynatemp {
                temperature,
                range: dynatemp_range,
            });
        }
        let repetition_penalty = repetition_penalty.unwrap_or(1.0);
        let presence_penalty = presence_penalty.unwrap_or(0.0);
        let frequency_penalty = frequency_penalty.unwrap_or(0.0);
        if let Some(why) = frink_models::sampling::penalty_refusal(
            repetition_penalty,
            presence_penalty,
            frequency_penalty,
        ) {
            return Err(KnobsRefused::Penalty(why));
        }
        Ok(SamplingParams {
            temperature,
            dynatemp_range,
            dynatemp_exponent: dynatemp_exponent.unwrap_or(1.0),
            top_p: top_p.unwrap_or(1.0),
            min_p: min_p.unwrap_or(0.0),
            top_k: top_k.unwrap_or(0),
            typical_p: typical_p.unwrap_or(1.0),
            top_n_sigma: top_n_sigma.unwrap_or(-1.0),
            xtc_probability: xtc_probability.unwrap_or(0.0),
            xtc_threshold: xtc_threshold.unwrap_or(0.1),
            dry: dry
                .resolve(model.vocab, model.context_size)
                .map_err(KnobsRefused::Dry)?,
            repetition_penalty,
            penalty_last_n: penalty_last_n.unwrap_or(DEFAULT_PENALTY_LAST_N),
            presence_penalty,
            frequency_penalty,
            sampler_order: sampler_order.unwrap_or_default(),
            // Resolved against the model, which this has not
            // (`crate::logit_bias`).
            logit_bias: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An empty request is greedy decoding with every filter off: the
    /// same "do nothing the caller did not ask for" baseline
    /// `SamplingParams::default` is.
    #[test]
    fn an_empty_request_resolves_to_the_do_nothing_baseline() {
        let resolved = SamplingKnobs::default()
            .resolve(crate::sampling_knobs::SamplerModel::absent())
            .expect("no dry");
        let baseline = SamplingParams::default();
        assert_eq!(resolved.temperature, baseline.temperature);
        assert_eq!(resolved.top_p, baseline.top_p);
        assert_eq!(resolved.min_p, baseline.min_p);
        assert_eq!(resolved.top_k, baseline.top_k);
        assert_eq!(resolved.repetition_penalty, baseline.repetition_penalty);
        assert_eq!(resolved.penalty_last_n, baseline.penalty_last_n);
    }

    /// The penalty window is a knob like any other: absent means this
    /// server's default, and `0` means the caller asked for the
    /// penalties to be switched off, which is not the same thing.
    #[test]
    fn the_penalty_window_is_honoured_including_the_value_that_disables_it() {
        assert_eq!(
            SamplingKnobs::default()
                .resolve(crate::sampling_knobs::SamplerModel::absent())
                .expect("no dry")
                .penalty_last_n,
            DEFAULT_PENALTY_LAST_N
        );
        let asked = SamplingKnobs {
            penalty_last_n: Some(0),
            ..SamplingKnobs::default()
        };
        assert_eq!(
            asked
                .resolve(crate::sampling_knobs::SamplerModel::absent())
                .expect("no dry")
                .penalty_last_n,
            0
        );
        let wide = SamplingKnobs {
            penalty_last_n: Some(4096),
            ..SamplingKnobs::default()
        };
        assert_eq!(
            wide.resolve(crate::sampling_knobs::SamplerModel::absent())
                .expect("no dry")
                .penalty_last_n,
            4096
        );
    }

    /// A request that said nothing about `samplers` gets the chain
    /// frink has always run, and one that did gets the chain it asked
    /// for, in that order.
    ///
    /// The default half is the one that matters: every existing client
    /// omits this field, so a default that resolved to anything but
    /// `SamplerOrder::default()` would change the output of every
    /// request already in flight.
    #[test]
    fn an_unset_sampler_order_is_the_chain_this_server_already_ran() {
        assert_eq!(
            SamplingKnobs::default()
                .resolve(crate::sampling_knobs::SamplerModel::absent())
                .expect("no dry")
                .sampler_order,
            SamplerOrder::default()
        );
        let asked = SamplingKnobs {
            sampler_order: Some(
                "penalties;temperature;top_k"
                    .parse()
                    .expect("a chain frink implements"),
            ),
            ..SamplingKnobs::default()
        };
        assert_eq!(
            asked
                .resolve(crate::sampling_knobs::SamplerModel::absent())
                .expect("no dry")
                .sampler_order
                .to_string(),
            "penalties;temperature;top_k"
        );
    }

    /// Specifically: a server that shipped llama.cpp's 0.05 would
    /// truncate the distribution of every request nobody configured.
    #[test]
    fn min_p_defaults_to_off_rather_than_to_llama_cpps_cli_number() {
        assert_eq!(
            SamplingKnobs::default()
                .resolve(crate::sampling_knobs::SamplerModel::absent())
                .expect("no dry")
                .min_p,
            0.0
        );
        assert_eq!(
            SamplingKnobs {
                min_p: Some(0.05),
                ..SamplingKnobs::default()
            }
            .resolve(crate::sampling_knobs::SamplerModel::absent())
            .expect("no dry")
            .min_p,
            0.05
        );
    }

    /// A vocabulary just large enough for DRY to tokenise a breaker
    /// against, so a test can switch DRY on without loading a model.
    struct TinyVocab;

    impl DryVocab for TinyVocab {
        fn n_tokens(&self) -> usize {
            4
        }
        fn detokenize(&self, token: usize) -> String {
            ["a", "b", "\n", "c"][token].to_string()
        }
        fn tokenize(&self, text: &str) -> Vec<usize> {
            text.chars()
                .filter_map(|c| match c {
                    'a' => Some(0),
                    'b' => Some(1),
                    '\n' => Some(2),
                    'c' => Some(3),
                    _ => None,
                })
                .collect()
        }
    }

    fn tiny_model() -> SamplerModel<'static> {
        SamplerModel {
            vocab: Some(&TinyVocab),
            context_size: 4096,
            defaults: &NO_DEFAULTS,
            request: &crate::request_defaults::NONE,
        }
    }

    /// One live value per extra wire field, all set at once so the
    /// `dry_*` fields have a non-zero multiplier to matter under.
    fn live_fields() -> ExtraSamplerFields {
        ExtraSamplerFields {
            typical_p: Some(0.9),
            top_n_sigma: Some(1.5),
            xtc_probability: Some(0.3),
            xtc_threshold: Some(0.2),
            dry_multiplier: Some(0.8),
            dry_base: Some(1.5),
            dry_allowed_length: Some(3),
            dry_penalty_last_n: Some(128),
            dry_sequence_breakers: Some(vec!["\n".to_string()]),
            dynatemp_range: Some(0.3),
            dynatemp_exponent: Some(1.5),
        }
    }

    /// **Every field the wire accepts changes what the sampler does.**
    ///
    /// This is the assertion for the defect ADR 0004 names: a wire
    /// struct and a sampler that silently disagree about which fields
    /// exist, six parameters accepted and ignored. Serde deserializing a
    /// field is not evidence that anything reads it.
    ///
    /// The coverage list is DERIVED, not restated: the field names come
    /// out of `serde_json::to_value` on a fully populated
    /// [`ExtraSamplerFields`], so a field added to that struct and not
    /// probed here turns this red rather than passing unnoticed. And
    /// each probe is checked through
    /// [`crate::response_cache::sampling_key`], which is the exhaustive
    /// destructure of `SamplingParams` -- so "reaches the sampler" and
    /// "is in the cache key" are one assertion, and neither can be
    /// satisfied without the other.
    #[test]
    fn every_extra_wire_sampler_field_changes_the_resolved_sampler() {
        let live = live_fields();
        let key_of = |fields: &ExtraSamplerFields| {
            // A positive temperature, which dynamic temperature needs.
            let mut knobs = SamplingKnobs {
                temperature: Some(0.8),
                ..SamplingKnobs::default()
            };
            fields.apply(&mut knobs);
            crate::response_cache::sampling_key(
                &knobs
                    .resolve(tiny_model())
                    .expect("the tiny vocab serves DRY"),
            )
        };
        let baseline = key_of(&live);

        let probes: Vec<(&str, ExtraSamplerFields)> = vec![
            (
                "typical_p",
                ExtraSamplerFields {
                    typical_p: Some(0.5),
                    ..live.clone()
                },
            ),
            (
                "top_n_sigma",
                ExtraSamplerFields {
                    top_n_sigma: Some(2.5),
                    ..live.clone()
                },
            ),
            (
                "xtc_probability",
                ExtraSamplerFields {
                    xtc_probability: Some(0.7),
                    ..live.clone()
                },
            ),
            (
                "xtc_threshold",
                ExtraSamplerFields {
                    xtc_threshold: Some(0.4),
                    ..live.clone()
                },
            ),
            (
                "dry_multiplier",
                ExtraSamplerFields {
                    dry_multiplier: Some(1.6),
                    ..live.clone()
                },
            ),
            (
                "dry_base",
                ExtraSamplerFields {
                    dry_base: Some(2.0),
                    ..live.clone()
                },
            ),
            (
                "dry_allowed_length",
                ExtraSamplerFields {
                    dry_allowed_length: Some(5),
                    ..live.clone()
                },
            ),
            (
                "dry_penalty_last_n",
                ExtraSamplerFields {
                    dry_penalty_last_n: Some(64),
                    ..live.clone()
                },
            ),
            (
                "dry_sequence_breakers",
                ExtraSamplerFields {
                    dry_sequence_breakers: Some(vec!["a".to_string()]),
                    ..live.clone()
                },
            ),
            (
                "dynatemp_range",
                ExtraSamplerFields {
                    dynatemp_range: Some(0.6),
                    ..live.clone()
                },
            ),
            (
                "dynatemp_exponent",
                ExtraSamplerFields {
                    dynatemp_exponent: Some(2.0),
                    ..live.clone()
                },
            ),
        ];

        let probed: std::collections::BTreeSet<String> =
            probes.iter().map(|(name, _)| name.to_string()).collect();
        let declared: std::collections::BTreeSet<String> = serde_json::to_value(&live)
            .expect("serialises")
            .as_object()
            .expect("an object")
            .keys()
            .cloned()
            .collect();
        assert_eq!(
            probed, declared,
            "a field on the wire is not probed here, so nothing would notice \
             if the sampler stopped reading it"
        );

        for (name, fields) in probes {
            assert_ne!(
                key_of(&fields),
                baseline,
                "`{name}` is accepted on the wire and changes nothing in the \
                 resolved sampler"
            );
        }
    }

    /// The three routes that take these fields resolve them the same
    /// way, asserted through the real request types.
    ///
    /// A shared `#[serde(flatten)]` struct only helps if every route
    /// both DECLARES it and calls `apply`. `/v1/completions` once
    /// hardcoded four sampler fields the chat route read off the
    /// request; this is the assertion that would have caught it.
    #[test]
    fn every_route_resolves_the_extra_sampler_fields_the_same_way() {
        let extras = serde_json::json!({
            "typical_p": 0.9,
            "top_n_sigma": 1.5,
            "xtc_probability": 0.3,
            "xtc_threshold": 0.2,
            "dry_multiplier": 0.8,
            "dry_base": 1.5,
            "dry_allowed_length": 3,
            "dry_penalty_last_n": 128,
            "dry_sequence_breakers": ["\n"],
            "dynatemp_range": 0.3,
            "dynatemp_exponent": 1.5,
            "temperature": 0.8,
        });
        let with = |mut body: serde_json::Value| {
            for (k, v) in extras.as_object().expect("an object") {
                body[k] = v.clone();
            }
            body
        };
        let chat: crate::ChatCompletionRequest = serde_json::from_value(with(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
        })))
        .expect("chat request");
        let completions: crate::openai_extra::CompletionsRequest =
            serde_json::from_value(with(serde_json::json!({"prompt": "hi"})))
                .expect("completions request");
        let native: crate::completion::CompletionRequest =
            serde_json::from_value(with(serde_json::json!({"prompt": "hi"})))
                .expect("completion request");

        let key = |knobs: SamplingKnobs| {
            crate::response_cache::sampling_key(&knobs.resolve(tiny_model()).expect("dry"))
        };
        let chat_key = key(chat.sampling_knobs().expect("chat knobs"));
        let completions_key = key(completions.sampling_knobs().expect("completions knobs"));
        let native_key = key(native.sampling_knobs().expect("native knobs"));
        assert_eq!(chat_key, completions_key, "chat and /v1/completions differ");
        assert_eq!(chat_key, native_key, "chat and /completion differ");

        // And the values really are the ones sent, not three copies of
        // the defaults agreeing with each other.
        let resolved = chat
            .sampling_knobs()
            .expect("knobs")
            .resolve(tiny_model())
            .expect("dry");
        assert_eq!(resolved.typical_p, 0.9);
        assert_eq!(resolved.top_n_sigma, 1.5);
        assert_eq!(resolved.xtc_probability, 0.3);
        assert_eq!(resolved.xtc_threshold, 0.2);
        assert!(resolved.dry.is_enabled());
        assert_eq!(resolved.dry.multiplier(), 0.8);
        assert_eq!(resolved.dry.base(), 1.5);
        assert_eq!(resolved.dry.allowed_length(), 3);
        assert_eq!(resolved.dry.penalty_last_n(), 128);
        assert_eq!(resolved.dry.breakers().raw(), ["\n".to_string()]);
        assert_eq!(resolved.dynatemp_range, 0.3);
        assert_eq!(resolved.dynatemp_exponent, 1.5);
    }

    /// **Dynamic temperature over a greedy temperature is refused by
    /// name**, on every route: llama.cpp samples there (its chain ends
    /// in `dist` whenever `dynatemp_range` is non-zero) and frink
    /// decodes greedily before the chain. An absent temperature is this
    /// server's 0, so it is refused too.
    #[test]
    fn dynamic_temperature_over_a_greedy_temperature_is_refused() {
        for temperature in [None, Some(0.0), Some(-1.0)] {
            let knobs = SamplingKnobs {
                temperature,
                dynatemp_range: Some(0.5),
                ..SamplingKnobs::default()
            };
            let err = knobs
                .resolve(SamplerModel::absent())
                .expect_err("greedy with a range");
            let (status, body) = err.refusal("/r");
            assert_eq!(status, axum::http::StatusCode::NOT_IMPLEMENTED);
            let message = body.0["error"]["message"].as_str().unwrap_or_default();
            assert!(message.contains("dynatemp_range"), "{message}");
        }
        // A range of zero or below is off, so greedy is served, as
        // upstream's `delta > 0` test reads it.
        for range in [0.0, -0.5] {
            SamplingKnobs {
                dynatemp_range: Some(range),
                ..SamplingKnobs::default()
            }
            .resolve(SamplerModel::absent())
            .expect("off");
        }
    }

    /// A repeat penalty of 0 or less turns a banned token's `-inf` into
    /// NaN or `+inf`, so it is a 400 that names it, as llama.cpp's flag
    /// throws on it.
    ///
    /// Sabotage: drop the check in `resolve`; red.
    #[test]
    fn a_penalty_that_would_undo_a_ban_is_a_bad_request() {
        let knobs = |repeat, presence| SamplingKnobs {
            repetition_penalty: Some(repeat),
            presence_penalty: Some(presence),
            ..SamplingKnobs::default()
        };
        for (repeat, presence, names) in [
            (0.0, 0.0, "repeat_penalty"),
            (-1.0, 0.0, "repeat_penalty"),
            (f32::INFINITY, 0.0, "repeat_penalty"),
            (1.0, f32::NEG_INFINITY, "presence_penalty"),
        ] {
            let err = knobs(repeat, presence)
                .resolve(SamplerModel::absent())
                .expect_err("refused");
            let (status, body) = err.refusal("/r");
            assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
            let message = body.0["error"]["message"].as_str().unwrap_or_default();
            assert!(message.contains(names), "{message}");
        }
        assert!(knobs(0.5, -2.0).resolve(SamplerModel::absent()).is_ok());
    }

    /// A request that says nothing about the new samplers resolves to
    /// values that make each of them a NO-OP, so llama.cpp's full
    /// default chain leaves an unconfigured request exactly where it
    /// was before these four samplers existed.
    #[test]
    fn an_unconfigured_request_leaves_every_new_sampler_switched_off() {
        let resolved = SamplingKnobs::default()
            .resolve(SamplerModel::absent())
            .expect("no dry means no vocabulary is needed");
        assert_eq!(resolved.typical_p, 1.0);
        assert_eq!(resolved.top_n_sigma, -1.0);
        assert_eq!(resolved.xtc_probability, 0.0);
        assert_eq!(resolved.xtc_threshold, 0.1);
        assert!(!resolved.dry.is_enabled());
        assert!(!resolved.xtc_can_fire());
        assert!(resolved.greedy_equals_raw_argmax());
    }

    /// DRY asked for against a checkpoint with no vocabulary is a
    /// REFUSAL, not DRY with no sequence breakers.
    ///
    /// A breaker-less DRY looks like working DRY and penalises across
    /// every boundary the caller named. The refusal is reachable: it
    /// fires for exactly the models `Model::has_real_vocabulary` says
    /// have none.
    #[test]
    fn dry_without_a_vocabulary_is_refused_rather_than_run_without_breakers() {
        let mut knobs = SamplingKnobs::default();
        ExtraSamplerFields {
            dry_multiplier: Some(0.8),
            ..Default::default()
        }
        .apply(&mut knobs);
        knobs
            .resolve(SamplerModel::absent())
            .expect_err("no vocabulary, so no breakers, so no DRY");

        // The same request with the breakers explicitly emptied IS
        // served: there is nothing left to tokenise.
        let mut none = SamplingKnobs::default();
        ExtraSamplerFields {
            dry_multiplier: Some(0.8),
            dry_sequence_breakers: Some(Vec::new()),
            ..Default::default()
        }
        .apply(&mut none);
        let resolved = none
            .resolve(SamplerModel::absent())
            .expect("no breakers needs no vocabulary");
        assert!(resolved.dry.is_enabled());
        assert!(resolved.dry.breakers().is_empty());
    }
}

/// `dynatemp_range` and `dynatemp_exponent` through the real routes.
#[cfg(test)]
mod wire_tests {
    use axum::http::StatusCode;
    use serde_json::json;

    use crate::tests::{post_json_uri, streaming_test_app};

    /// Served, and echoed in `generation_settings` as resolved: the
    /// field used to be a 501.
    ///
    /// Sabotage: drop the two `knobs.dynatemp_*` lines in
    /// `ExtraSamplerFields::apply`; the echo reads 0 and 1 and this goes
    /// red.
    #[tokio::test]
    async fn dynamic_temperature_is_served_on_completion() {
        let (status, body) = post_json_uri(
            &streaming_test_app(),
            frink_api::routes::COMPLETION,
            json!({
                "prompt": "hi",
                "n_predict": 4,
                "temperature": 0.8,
                "dynatemp_range": 0.5,
                "dynatemp_exponent": 2.0,
                "seed": 7
            }),
        )
        .await;
        assert_eq!(status, StatusCode::OK, "{body}");
        let settings = &body["generation_settings"];
        assert_eq!(settings["dynatemp_range"], json!(0.5), "{settings}");
        assert_eq!(settings["dynatemp_exponent"], json!(2.0), "{settings}");
    }

    /// Without a positive temperature the request is refused naming the
    /// field, on both wires.
    #[tokio::test]
    async fn dynamic_temperature_without_a_temperature_is_refused_by_name() {
        for (route, budget) in [
            (frink_api::routes::COMPLETION, "n_predict"),
            (frink_api::routes::V1_COMPLETIONS, "max_tokens"),
        ] {
            let mut body = json!({"model": "x", "prompt": "hi", "dynatemp_range": 0.5});
            body[budget] = json!(4);
            let (status, out) = post_json_uri(&streaming_test_app(), route, body).await;
            assert_eq!(status, StatusCode::NOT_IMPLEMENTED, "{route}: {out}");
            let message = out["error"]["message"].as_str().unwrap_or_default();
            assert!(message.contains("dynatemp_range"), "{route}: {message}");
        }
    }
}
