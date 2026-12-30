//! llama-server's sampling flags (`common/arg.cpp`, `set_sampling()`),
//! as server-wide defaults.
//!
//! Each flag sets the value a request that leaves the field out is
//! served with, as upstream's `params_base.sampling` does; a request's
//! own field still wins. They lower to `FRINK_SAMPLING_DEFAULTS`
//! (`crate::sampling_defaults`), merged over whatever that variable
//! already holds, and every check runs through
//! `SamplingDefaults::knobs` and `RequestDefaults::from_defaults`, so a
//! flag and the variable set by hand are refused for the same reasons.
//!
//! Every sampling flag llama-server takes is accepted here. A GGUF's own
//! `general.sampling.*` keys sit under them (`crate::sampling_defaults`).

use clap::Args;
use frink_models::sampler_order::SamplerOrder;
use frink_models::sampling::logit_bias_arg::parse_entry;

use crate::request_defaults::RequestDefaults;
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

    /// llama.cpp's `--adaptive-target`. Read only by the `adaptive_p`
    /// sampler, which runs only when a chain names it; frink refuses
    /// that name, so this is inert, as upstream's is without it.
    #[arg(
        long = "adaptive-target",
        value_name = "N",
        allow_negative_numbers = true
    )]
    adaptive_target: Option<f32>,

    /// llama.cpp's `--adaptive-decay`, inert as `--adaptive-target` is.
    #[arg(
        long = "adaptive-decay",
        value_name = "N",
        allow_negative_numbers = true
    )]
    adaptive_decay: Option<f32>,

    /// Default RNG seed, llama.cpp's `-s` / `--seed`. `-1` (or
    /// 4294967295) is a fresh seed per request, the default. A request's
    /// `seed` wins.
    #[arg(
        short = 's',
        long = "seed",
        value_name = "SEED",
        allow_negative_numbers = true
    )]
    seed: Option<i64>,

    /// llama.cpp's `--ignore-eos`: run past the end-of-generation tokens
    /// and bias each to `-inf`, for a request that does not say. A
    /// request's own `logit_bias` replaces those biases, as upstream.
    #[arg(long = "ignore-eos")]
    ignore_eos: bool,

    /// Write special tokens, llama.cpp's `-sp`: control tokens on a raw
    /// completion, and on every route the token that ends the answer. A
    /// request's `skip_special_tokens` wins.
    #[arg(long = "special", visible_alias = "sp")]
    special: bool,

    /// A default logit bias, llama.cpp's `-l` / `--logit-bias
    /// TOKEN_ID(+/-)BIAS`. Repeatable. A request that carries
    /// `logit_bias` replaces the whole list, as upstream.
    #[arg(
        short = 'l',
        long = "logit-bias",
        value_name = "TOKEN_ID(+/-)BIAS",
        allow_hyphen_values = true,
        value_parser = |s: &str| parse_entry(s).map(|_| s.to_string())
    )]
    logit_bias: Vec<String>,

    /// A default GBNF grammar, llama.cpp's `--grammar`.
    #[arg(long = "grammar", value_name = "GRAMMAR", group = "default_grammar")]
    grammar: Option<String>,

    /// The default grammar read from a file, llama.cpp's
    /// `--grammar-file`.
    #[arg(long = "grammar-file", value_name = "FNAME", group = "default_grammar")]
    grammar_file: Option<String>,

    /// A default JSON Schema, converted to a grammar, llama.cpp's `-j` /
    /// `--json-schema`.
    #[arg(
        short = 'j',
        long = "json-schema",
        value_name = "SCHEMA",
        group = "default_grammar"
    )]
    json_schema: Option<String>,

    /// The default JSON Schema read from a file, llama.cpp's `-jf` /
    /// `--json-schema-file`.
    #[arg(
        long = "json-schema-file",
        visible_alias = "jf",
        value_name = "FILE",
        group = "default_grammar"
    )]
    json_schema_file: Option<String>,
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
            // Inert without `adaptive_p` in the chain, which no chain
            // here can name.
            adaptive_target: _,
            adaptive_decay: _,
            seed,
            ignore_eos,
            special,
            logit_bias,
            grammar,
            grammar_file,
            json_schema,
            json_schema_file,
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
        // The two spellings of the chain stay apart: a GGUF's sequence
        // replaces `--sampler-seq` and not `--samplers`
        // (`SamplingDefaults::over_file`).
        if let Some(names) = samplers {
            d.samplers = Some(names.clone());
            d.sampler_seq = None;
        }
        if let Some(chars) = sampler_seq {
            SamplerOrder::from_chars(chars)
                .map_err(|e| anyhow::anyhow!("--sampler-seq {chars}: {e}"))?;
            d.sampler_seq = Some(chars.clone());
            d.samplers = None;
        }
        // `--mirostat 0` is kept: it masks a GGUF's
        // `general.sampling.mirostat`, as upstream's flag does.
        set_int(&mut d.mirostat, mirostat);
        if let Some(seed) = seed {
            d.seed = Some(*seed);
        }
        if *ignore_eos {
            d.ignore_eos = Some(true);
        }
        if *special {
            d.special = Some(true);
        }
        if !logit_bias.is_empty() {
            d.logit_bias = Some(logit_bias.clone());
        }
        // One default grammar: a flag replaces whichever the variable
        // held, as the last of upstream's grammar flags wins.
        let grammar_flag = [grammar, grammar_file, json_schema, json_schema_file]
            .into_iter()
            .any(Option::is_some);
        if grammar_flag {
            d.grammar = grammar.clone();
            d.grammar_file = grammar_file.clone();
            d.json_schema = json_schema.clone();
            d.json_schema_file = json_schema_file.clone();
        }
        if d == before {
            return Ok(None);
        }
        let context = |why: String| anyhow::anyhow!("{why} (from the sampling flags and {ENV})");
        d.knobs().map_err(context)?;
        RequestDefaults::from_defaults(&d).map_err(context)?;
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
                // Kept: it masks a GGUF's `general.sampling.mirostat`.
                mirostat: Some(0),
                ..SamplingDefaults::default()
            }
        );
    }

    /// The request defaults' flags land in their fields too, `-l`
    /// repeatable and in order.
    #[test]
    fn each_request_default_flag_sets_its_field() {
        let d = lowered(&[
            "-s",
            "42",
            "--ignore-eos",
            "--special",
            "-l",
            "15043+1",
            "--logit-bias",
            "2-inf",
            "-j",
            r#"{"type": "boolean"}"#,
        ])
        .expect("parses")
        .expect("set");
        assert_eq!(
            d,
            SamplingDefaults {
                seed: Some(42),
                ignore_eos: Some(true),
                special: Some(true),
                logit_bias: Some(vec!["15043+1".to_string(), "2-inf".to_string()]),
                json_schema: Some(r#"{"type": "boolean"}"#.to_string()),
                ..SamplingDefaults::default()
            }
        );
        let g = lowered(&["--grammar", "root ::= \"a\""])
            .expect("parses")
            .expect("set");
        assert_eq!(g.grammar.as_deref(), Some("root ::= \"a\""));
        let files = lowered(&["--grammar-file", "g.gbnf"]);
        assert!(
            files
                .unwrap_err()
                .to_string()
                .contains("--grammar-file g.gbnf"),
            "the file is read when the flags are checked"
        );
        let jf = ServerArgs::parse_llama_style(["frink-server", "-jf", "s.json"].map(String::from));
        assert_eq!(jf.sampling.json_schema_file.as_deref(), Some("s.json"));
    }

    /// A grammar flag replaces whichever default grammar the variable
    /// held: one constraint, as upstream's last grammar flag wins.
    #[test]
    fn a_grammar_flag_replaces_the_variables_grammar() {
        let args = ServerArgs::try_parse_from(["frink-server", "--grammar", "root ::= \"a\""])
            .expect("parses");
        let json = args
            .sampling
            .lowered(Some(r#"{"json_schema": "{}"}"#))
            .expect("valid")
            .expect("set");
        let d: SamplingDefaults = serde_json::from_str(&json).expect("parses");
        assert_eq!((d.grammar.is_some(), d.json_schema), (true, None));
    }

    /// No sampling flag, no variable written: `FRINK_SAMPLING_DEFAULTS`
    /// set by hand stays as it was. `--adaptive-*` and Mirostat's two
    /// parameters are inert and set nothing either.
    #[test]
    fn no_flag_leaves_the_variable_alone() {
        assert_eq!(lowered(&[]).expect("parses"), None);
        assert_eq!(
            lowered(&[
                "--mirostat-lr",
                "0.3",
                "--adaptive-target",
                "0.5",
                "--adaptive-decay",
                "0.9"
            ])
            .expect("parses"),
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

    /// `--sampler-seq` is the same chain as `--samplers`, by name, kept
    /// apart so a GGUF's sequence can replace it as upstream's does.
    #[test]
    fn sampler_seq_lowers_to_the_named_chain() {
        let d = lowered(&["--sampler-seq", "kt"])
            .expect("parses")
            .expect("set");
        assert_eq!(d.sampler_seq.as_deref(), Some("kt"));
        assert_eq!(d.samplers, None);
        let order = d.knobs().expect("valid").sampler_order.expect("a chain");
        assert_eq!(order.to_string(), "top_k;temperature");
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
            (&["-s", "-2"][..], "seed"),
            (&["--seed", "4294967296"][..], "seed"),
            (&["--grammar", "root ::= \"a"][..], "--grammar"),
            (&["-j", "{"][..], "--json-schema"),
        ] {
            let err = lowered(argv).expect_err("refused").to_string();
            assert!(err.contains(names), "{argv:?}: {err}");
        }
        // clap refuses these before lowering: a malformed `-l` (upstream
        // throws on it) and two grammar flags at once.
        for argv in [
            &["-l", "15043"][..],
            &["--grammar", "root ::= \"a\"", "-j", "{}"][..],
        ] {
            assert!(lowered(argv).is_err(), "{argv:?} parsed");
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
