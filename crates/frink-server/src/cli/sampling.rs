//! llama-server's sampling flags (`common/arg.cpp`, `set_sampling()`),
//! as server-wide defaults.
//!
//! Each flag sets the value a request that leaves the field out is
//! served with, as upstream's `params_base.sampling` does; a request's
//! own field still wins. They lower to `FRINK_SAMPLING_DEFAULTS`
//! (`crate::sampling_defaults`), merged over whatever that variable
//! already holds, and every check runs through
//! `SamplingDefaults::knobs`, so a flag and the variable set by hand are
//! refused for the same reasons.
//!
//! The flags llama.cpp's server takes and this one does not yet (`-s`,
//! `--ignore-eos`, `-l`, `--grammar`, `--grammar-file`, `-j`, `-jf`,
//! `--adaptive-*`) are unknown flags here, which clap refuses.

use clap::Args;
use frink_models::sampler_order::SamplerOrder;

use crate::sampling_defaults::{SamplingDefaults, ENV};

#[derive(Args, Debug, Default, PartialEq)]
pub struct SamplingFlags {
    /// Default temperature, llama.cpp's `--temp`. Below 0 is 0, as
    /// upstream. Unset, a request with no `temperature` is greedy.
    #[arg(
        long = "temp",
        visible_alias = "temperature",
        value_name = "N",
        allow_negative_numbers = true
    )]
    temp: Option<f32>,

    /// Default top-k, llama.cpp's `--top-k` (`0` or below = off).
    #[arg(long = "top-k", value_name = "N", allow_negative_numbers = true)]
    top_k: Option<i32>,

    /// Default top-p, llama.cpp's `--top-p` (`1.0` = off).
    #[arg(long = "top-p", value_name = "N", allow_negative_numbers = true)]
    top_p: Option<f32>,

    /// Default min-p, llama.cpp's `--min-p` (`0.0` = off).
    #[arg(long = "min-p", value_name = "N", allow_negative_numbers = true)]
    min_p: Option<f32>,

    /// Default top-n-sigma, llama.cpp's `--top-nsigma` (`-1` = off).
    #[arg(
        long = "top-nsigma",
        visible_alias = "top-n-sigma",
        value_name = "N",
        allow_negative_numbers = true
    )]
    top_nsigma: Option<f32>,

    /// Default XTC probability, llama.cpp's `--xtc-probability`.
    #[arg(
        long = "xtc-probability",
        value_name = "N",
        allow_negative_numbers = true
    )]
    xtc_probability: Option<f32>,

    /// Default XTC threshold, llama.cpp's `--xtc-threshold`.
    #[arg(
        long = "xtc-threshold",
        value_name = "N",
        allow_negative_numbers = true
    )]
    xtc_threshold: Option<f32>,

    /// Default locally typical p, llama.cpp's `--typical`.
    #[arg(
        long = "typical",
        visible_alias = "typical-p",
        value_name = "N",
        allow_negative_numbers = true
    )]
    typical: Option<f32>,

    /// Default penalty window, llama.cpp's `--repeat-last-n`. Below 0
    /// is refused, as upstream.
    #[arg(
        long = "repeat-last-n",
        value_name = "N",
        allow_negative_numbers = true
    )]
    repeat_last_n: Option<i32>,

    /// Default repetition penalty, llama.cpp's `--repeat-penalty`;
    /// must be finite and above 0.
    #[arg(
        long = "repeat-penalty",
        value_name = "N",
        allow_negative_numbers = true
    )]
    repeat_penalty: Option<f32>,

    /// Default presence penalty, llama.cpp's `--presence-penalty`.
    #[arg(
        long = "presence-penalty",
        value_name = "N",
        allow_negative_numbers = true
    )]
    presence_penalty: Option<f32>,

    /// Default frequency penalty, llama.cpp's `--frequency-penalty`.
    #[arg(
        long = "frequency-penalty",
        value_name = "N",
        allow_negative_numbers = true
    )]
    frequency_penalty: Option<f32>,

    /// Default DRY multiplier, llama.cpp's `--dry-multiplier`.
    #[arg(
        long = "dry-multiplier",
        value_name = "N",
        allow_negative_numbers = true
    )]
    dry_multiplier: Option<f32>,

    /// Default DRY base, llama.cpp's `--dry-base`. Below 1 is refused,
    /// where upstream keeps 1.75 without a word.
    #[arg(long = "dry-base", value_name = "N", allow_negative_numbers = true)]
    dry_base: Option<f32>,

    /// Default DRY allowed length, llama.cpp's `--dry-allowed-length`.
    #[arg(
        long = "dry-allowed-length",
        value_name = "N",
        allow_negative_numbers = true
    )]
    dry_allowed_length: Option<i32>,

    /// Default DRY window, llama.cpp's `--dry-penalty-last-n`. Below 0
    /// is refused, as upstream.
    #[arg(
        long = "dry-penalty-last-n",
        value_name = "N",
        allow_negative_numbers = true
    )]
    dry_penalty_last_n: Option<i32>,

    /// A default DRY sequence breaker, llama.cpp's
    /// `--dry-sequence-breaker`. Repeatable; any one replaces the four
    /// defaults, and `none` clears the list.
    #[arg(long = "dry-sequence-breaker", value_name = "STRING")]
    dry_sequence_breaker: Vec<String>,

    /// Default dynamic temperature range, llama.cpp's
    /// `--dynatemp-range`. Needs a positive `--temp`.
    #[arg(
        long = "dynatemp-range",
        value_name = "N",
        allow_negative_numbers = true
    )]
    dynatemp_range: Option<f32>,

    /// Default dynamic temperature exponent, llama.cpp's
    /// `--dynatemp-exp`.
    #[arg(long = "dynatemp-exp", value_name = "N", allow_negative_numbers = true)]
    dynatemp_exp: Option<f32>,

    /// Default sampler chain, `;`-separated, llama.cpp's `--samplers`.
    #[arg(
        long = "samplers",
        value_name = "SAMPLERS",
        conflicts_with = "sampler_seq"
    )]
    samplers: Option<String>,

    /// The default chain one character per sampler, llama.cpp's
    /// `--sampler-seq`.
    #[arg(
        long = "sampler-seq",
        visible_alias = "sampling-seq",
        value_name = "SEQUENCE"
    )]
    sampler_seq: Option<String>,

    /// llama.cpp's `--mirostat`. Only `0` (off) is served: Mirostat
    /// replaces the whole chain with a stateful sampler frink lacks.
    #[arg(long = "mirostat", value_name = "N", allow_negative_numbers = true)]
    mirostat: Option<i32>,

    /// llama.cpp's `--mirostat-lr`, read only by Mirostat, so inert
    /// with `--mirostat 0` here as upstream.
    #[arg(long = "mirostat-lr", value_name = "N", allow_negative_numbers = true)]
    mirostat_lr: Option<f32>,

    /// llama.cpp's `--mirostat-ent`, inert with `--mirostat 0`.
    #[arg(long = "mirostat-ent", value_name = "N", allow_negative_numbers = true)]
    mirostat_ent: Option<f32>,
}

impl SamplingFlags {
    /// `existing` (the variable's current value) with every flag given
    /// laid over it, checked, as the variable's new value. `None` when
    /// no flag set a default, so the variable is left as it was.
    pub(crate) fn lowered(&self, existing: Option<&str>) -> anyhow::Result<Option<String>> {
        let SamplingFlags {
            temp,
            top_k,
            top_p,
            min_p,
            top_nsigma,
            xtc_probability,
            xtc_threshold,
            typical,
            repeat_last_n,
            repeat_penalty,
            presence_penalty,
            frequency_penalty,
            dry_multiplier,
            dry_base,
            dry_allowed_length,
            dry_penalty_last_n,
            dry_sequence_breaker,
            dynatemp_range,
            dynatemp_exp,
            samplers,
            sampler_seq,
            mirostat,
            // Inert with Mirostat off, which `mirostat` below ensures.
            mirostat_lr: _,
            mirostat_ent: _,
        } = self;
        match mirostat {
            None | Some(0) => {}
            Some(n @ (1 | 2)) => anyhow::bail!(
                "--mirostat {n}: Mirostat is not implemented. llama.cpp replaces the whole \
                 sampler chain with a stateful Mirostat sampler for it, and running the ordinary \
                 chain instead would be a different sampler. Use --mirostat 0"
            ),
            Some(other) => {
                anyhow::bail!(
                    "--mirostat {other}: expected 0 (off), 1 (Mirostat) or 2 (Mirostat 2.0)"
                )
            }
        }
        let mut d = SamplingDefaults::from_env_value(existing).map_err(anyhow::Error::msg)?;
        let before = d.clone();
        let set = |slot: &mut Option<f32>, v: &Option<f32>| {
            if v.is_some() {
                *slot = *v;
            }
        };
        set(&mut d.temperature, temp);
        set(&mut d.top_p, top_p);
        set(&mut d.min_p, min_p);
        set(&mut d.top_n_sigma, top_nsigma);
        set(&mut d.xtc_probability, xtc_probability);
        set(&mut d.xtc_threshold, xtc_threshold);
        set(&mut d.typical_p, typical);
        set(&mut d.repeat_penalty, repeat_penalty);
        set(&mut d.presence_penalty, presence_penalty);
        set(&mut d.frequency_penalty, frequency_penalty);
        set(&mut d.dry_multiplier, dry_multiplier);
        set(&mut d.dry_base, dry_base);
        set(&mut d.dynatemp_range, dynatemp_range);
        set(&mut d.dynatemp_exponent, dynatemp_exp);
        let set_int = |slot: &mut Option<i32>, v: &Option<i32>| {
            if v.is_some() {
                *slot = *v;
            }
        };
        set_int(&mut d.top_k, top_k);
        set_int(&mut d.repeat_last_n, repeat_last_n);
        set_int(&mut d.dry_allowed_length, dry_allowed_length);
        set_int(&mut d.dry_penalty_last_n, dry_penalty_last_n);
        if !dry_sequence_breaker.is_empty() {
            // Upstream clears the defaults on the first breaker, and
            // `none` clears whatever came before it.
            let mut breakers = Vec::new();
            for b in dry_sequence_breaker {
                if b == "none" {
                    breakers.clear();
                } else {
                    breakers.push(b.clone());
                }
            }
            d.dry_sequence_breakers = Some(breakers);
        }
        if let Some(names) = samplers {
            d.samplers = Some(names.clone());
        }
        if let Some(chars) = sampler_seq {
            let order = SamplerOrder::from_chars(chars)
                .map_err(|e| anyhow::anyhow!("--sampler-seq {chars}: {e}"))?;
            d.samplers = Some(order.to_string());
        }
        if d == before {
            return Ok(None);
        }
        d.knobs()
            .map_err(|why| anyhow::anyhow!("{why} (from the sampling flags and {ENV})"))?;
        Ok(Some(serde_json::to_string(&d)?))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cli::ServerArgs;
    use clap::Parser;

    fn lowered(argv: &[&str]) -> anyhow::Result<Option<SamplingDefaults>> {
        let args =
            ServerArgs::try_parse_from(std::iter::once("frink-server").chain(argv.iter().copied()))
                .map_err(|e| anyhow::anyhow!("{e}"))?;
        Ok(args
            .sampling
            .lowered(None)?
            .map(|json| serde_json::from_str(&json).expect("round trips")))
    }

    /// Every flag lands in the field of the same meaning.
    #[test]
    fn each_flag_sets_its_default() {
        let d = lowered(&[
            "--temp",
            "0.7",
            "--top-k",
            "20",
            "--top-p",
            "0.9",
            "--min-p",
            "0.1",
            "--top-nsigma",
            "1.5",
            "--xtc-probability",
            "0.2",
            "--xtc-threshold",
            "0.3",
            "--typical",
            "0.95",
            "--repeat-last-n",
            "32",
            "--repeat-penalty",
            "1.1",
            "--presence-penalty",
            "-0.5",
            "--frequency-penalty",
            "0.25",
            "--dry-multiplier",
            "0.8",
            "--dry-base",
            "1.5",
            "--dry-allowed-length",
            "3",
            "--dry-penalty-last-n",
            "16",
            "--dynatemp-range",
            "0.4",
            "--dynatemp-exp",
            "2",
            "--samplers",
            "top_k;temperature",
            "--mirostat",
            "0",
            "--mirostat-lr",
            "0.2",
            "--mirostat-ent",
            "4",
        ])
        .expect("parses")
        .expect("something set");
        assert_eq!(
            d,
            SamplingDefaults {
                temperature: Some(0.7),
                top_k: Some(20),
                top_p: Some(0.9),
                min_p: Some(0.1),
                top_n_sigma: Some(1.5),
                xtc_probability: Some(0.2),
                xtc_threshold: Some(0.3),
                typical_p: Some(0.95),
                repeat_last_n: Some(32),
                repeat_penalty: Some(1.1),
                presence_penalty: Some(-0.5),
                frequency_penalty: Some(0.25),
                dry_multiplier: Some(0.8),
                dry_base: Some(1.5),
                dry_allowed_length: Some(3),
                dry_penalty_last_n: Some(16),
                dry_sequence_breakers: None,
                dynatemp_range: Some(0.4),
                dynatemp_exponent: Some(2.0),
                samplers: Some("top_k;temperature".to_string()),
            }
        );
    }

    /// No sampling flag, no variable written: `FRINK_SAMPLING_DEFAULTS`
    /// set by hand stays as it was.
    #[test]
    fn no_flag_leaves_the_variable_alone() {
        assert_eq!(lowered(&[]).expect("parses"), None);
        // `--mirostat 0` and its two parameters set nothing either.
        assert_eq!(
            lowered(&["--mirostat", "0", "--mirostat-lr", "0.3"]).expect("parses"),
            None
        );
    }

    /// A flag wins over the variable for its own field and keeps the
    /// rest, as a `LLAMA_ARG_*` variable wins over the `FRINK_*` one.
    #[test]
    fn a_flag_lays_over_the_variable() {
        let args = ServerArgs::try_parse_from(["frink-server", "--top-k", "5"]).expect("parses");
        let json = args
            .sampling
            .lowered(Some(r#"{"temperature": 0.6, "top_k": 50}"#))
            .expect("valid")
            .expect("set");
        let d: SamplingDefaults = serde_json::from_str(&json).expect("parses");
        assert_eq!((d.temperature, d.top_k), (Some(0.6), Some(5)));
    }

    /// `--dry-sequence-breaker` replaces the defaults, and `none`
    /// clears what came before it.
    #[test]
    fn dry_sequence_breakers_follow_upstreams_rules() {
        let breakers = |argv: &[&str]| {
            lowered(argv)
                .expect("parses")
                .expect("set")
                .dry_sequence_breakers
        };
        assert_eq!(
            breakers(&["--dry-sequence-breaker", "a", "--dry-sequence-breaker", "b"]),
            Some(vec!["a".to_string(), "b".to_string()])
        );
        assert_eq!(
            breakers(&[
                "--dry-sequence-breaker",
                "a",
                "--dry-sequence-breaker",
                "none"
            ]),
            Some(Vec::new())
        );
    }

    /// `--sampler-seq` is the same chain as `--samplers`, by name.
    #[test]
    fn sampler_seq_lowers_to_the_named_chain() {
        let d = lowered(&["--sampler-seq", "kt"])
            .expect("parses")
            .expect("set");
        assert_eq!(d.samplers.as_deref(), Some("top_k;temperature"));
    }

    /// What upstream throws on, Mirostat, and what frink cannot run as
    /// upstream would, refused by name at startup.
    #[test]
    fn what_cannot_be_served_is_refused_by_name() {
        for (argv, names) in [
            (&["--mirostat", "2"][..], "--mirostat"),
            (&["--mirostat", "3"][..], "--mirostat"),
            (&["--repeat-penalty", "0"][..], "repeat_penalty"),
            (&["--repeat-last-n", "-1"][..], "repeat_last_n"),
            (&["--dry-penalty-last-n", "-1"][..], "dry_penalty_last_n"),
            (&["--dry-base", "0.5"][..], "dry_base"),
            (&["--dynatemp-range", "0.5"][..], "dynatemp_range"),
            (
                &["--temp", "0", "--dynatemp-range", "0.5"][..],
                "dynatemp_range",
            ),
            (&["--samplers", "mirostat"][..], "samplers"),
            (&["--sampler-seq", "kq"][..], "--sampler-seq"),
        ] {
            let err = lowered(argv).expect_err("refused").to_string();
            assert!(err.contains(names), "{argv:?}: {err}");
        }
    }

    /// Negative values parse, as upstream's `--top-nsigma -1` and
    /// `--presence-penalty -0.5` need.
    #[test]
    fn negative_values_parse() {
        let d = lowered(&["--top-nsigma", "-1", "--temp", "-1"])
            .expect("parses")
            .expect("set");
        assert_eq!(d.top_n_sigma, Some(-1.0));
        assert_eq!(
            d.temperature,
            Some(-1.0),
            "clamped when resolved, as upstream"
        );
    }
}
