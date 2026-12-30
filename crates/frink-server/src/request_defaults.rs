//! llama-server's flags that set a request's defaults without being
//! sampler knobs: `-s` / `--seed`, `--ignore-eos`, `--special`, `-l` /
//! `--logit-bias`, and the grammar flags `--grammar`, `--grammar-file`,
//! `-j` / `--json-schema` and `-jf` / `--json-schema-file`.
//!
//! Upstream writes all of them into `params_base.sampling`, which every
//! request starts from (`eval_llama_cmpl_schema`, `server-schema.cpp`),
//! so each is what a request that leaves its field out is served with.
//! What "leaves its field out" means differs per field, and is upstream's
//! in every case:
//!
//! - **seed**: a request `seed` wins; `-1` (on `/completion`) asks for a
//!   fresh one even under `-s`, as upstream's `-1` is
//!   `LLAMA_DEFAULT_SEED`.
//! - **ignore_eos**: a request `ignore_eos` wins, either way.
//! - **special**: a request `skip_special_tokens` wins, either way. The
//!   field is vLLM's; upstream has only the flag.
//! - **logit_bias**: a request that carries `logit_bias` at all, `null`
//!   and `{}` included, REPLACES the `-l` list (the handler clears it
//!   first). `--ignore-eos` adds a `-inf` bias on every
//!   end-of-generation token to that list at startup
//!   (`common_init_result`), so a request's own `logit_bias` clears
//!   those too, while a request `ignore_eos: true` appends them again.
//! - **grammar**: a request's own constraint replaces the default. On
//!   `/completion` and `/v1/completions` that is a non-empty `grammar`
//!   or a `json_schema`; on the chat routes a `grammar`, a
//!   `response_format`, or tools in use, whose own grammar the template
//!   builds upstream (`oaicompat_chat_params_parse`).
//!
//! The values come from `FRINK_SAMPLING_DEFAULTS`
//! ([`crate::sampling_defaults`]), which the flags lower to, and are
//! checked once at startup: a grammar that does not compile, a schema
//! with no grammar, a file that cannot be read or a `-l` entry upstream
//! throws on stops the server rather than a request.

use std::sync::Arc;

use frink_models::grammar::{json_schema_to_grammar_value, Grammar};
use frink_models::sampling::logit_bias_arg::{parse_entry, BiasEntry};

use crate::grammar_request::GrammarType;
use crate::logit_bias::LogitBias;
use crate::sampling_defaults::SamplingDefaults;
use crate::ApiError;

/// `LLAMA_DEFAULT_SEED`: the seed that means "pick one".
const LLAMA_DEFAULT_SEED: i64 = 0xFFFF_FFFF;

/// A default grammar, compiled once.
#[derive(Clone)]
pub(crate) struct DefaultGrammar {
    /// What `/completion` and `/v1/completions` run under.
    completion: Arc<Grammar>,
    /// What the chat routes run under. The same grammar, except for the
    /// empty schema `-j '{}'`: upstream's chat parser reads an empty
    /// schema as "any object", and its completion path compiles it as
    /// it is, any JSON value.
    chat: Arc<Grammar>,
    /// `--grammar` is the user's GBNF; `-j` is an output format, which
    /// waits for a reasoning block to close
    /// ([`crate::grammar_request::GrammarType`]).
    kind: GrammarType,
}

/// The request defaults the command line set. `Default` is none set.
#[derive(Default)]
pub(crate) struct RequestDefaults {
    /// `-s`, or `None` for a fresh seed per request.
    seed: Option<u64>,
    ignore_eos: bool,
    /// `--special`.
    special: bool,
    /// `-l`, in the order given.
    logit_bias: Vec<BiasEntry>,
    grammar: Option<DefaultGrammar>,
}

/// No flag given: every request decides for itself. For tests; a
/// served model carries the server's (`ActiveModel::sampling`).
#[cfg(test)]
pub(crate) static NONE: RequestDefaults = RequestDefaults {
    seed: None,
    ignore_eos: false,
    special: false,
    logit_bias: Vec::new(),
    grammar: None,
};

/// A fresh seed, for a request that names none under no `-s`.
pub(crate) fn random_seed() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_nanos() as u64)
        .unwrap_or(0xDEFA017)
}

impl RequestDefaults {
    /// The request defaults in `d`, checked.
    ///
    /// **Exhaustive destructure, no `..`**, for the reason
    /// [`SamplingDefaults::knobs`] has one; the knob fields it lowers are
    /// bound to `_` here.
    pub(crate) fn from_defaults(d: &SamplingDefaults) -> Result<Self, String> {
        let SamplingDefaults {
            seed,
            ignore_eos,
            special,
            logit_bias,
            grammar,
            grammar_file,
            json_schema,
            json_schema_file,
            // Sampler knobs: `SamplingDefaults::knobs` lowers these.
            temperature: _,
            top_k: _,
            top_p: _,
            min_p: _,
            top_n_sigma: _,
            xtc_probability: _,
            xtc_threshold: _,
            typical_p: _,
            repeat_last_n: _,
            repeat_penalty: _,
            presence_penalty: _,
            frequency_penalty: _,
            dry_multiplier: _,
            dry_base: _,
            dry_allowed_length: _,
            dry_penalty_last_n: _,
            dry_sequence_breakers: _,
            dynatemp_range: _,
            dynatemp_exponent: _,
            samplers: _,
            sampler_seq: _,
            mirostat: _,
        } = d;
        let seed = match *seed {
            None | Some(-1) | Some(LLAMA_DEFAULT_SEED) => None,
            Some(s) if (0..LLAMA_DEFAULT_SEED).contains(&s) => Some(s as u64),
            Some(s) => {
                return Err(format!(
                    "the default seed {s} is outside llama.cpp's seeds: 0 to 4294967294, or -1 \
                     for a fresh seed per request"
                ))
            }
        };
        let logit_bias = logit_bias
            .iter()
            .flatten()
            .map(|e| parse_entry(e).map_err(|why| format!("--logit-bias {why}")))
            .collect::<Result<Vec<_>, _>>()?;
        let given = [grammar, grammar_file, json_schema, json_schema_file]
            .iter()
            .filter(|g| g.is_some())
            .count();
        if given > 1 {
            return Err(
                "--grammar, --grammar-file, --json-schema and --json-schema-file are mutually \
                 exclusive; pass one"
                    .to_string(),
            );
        }
        let read = |flag: &str, path: &str| {
            std::fs::read_to_string(path).map_err(|e| format!("{flag} {path}: {e}"))
        };
        let grammar = if let Some(src) = grammar {
            Some(Self::user_grammar("--grammar", src)?)
        } else if let Some(path) = grammar_file {
            Some(Self::user_grammar(
                "--grammar-file",
                &read("--grammar-file", path)?,
            )?)
        } else if let Some(text) = json_schema {
            Some(Self::schema_grammar("--json-schema", text)?)
        } else if let Some(path) = json_schema_file {
            Some(Self::schema_grammar(
                "--json-schema-file",
                &read("--json-schema-file", path)?,
            )?)
        } else {
            None
        };
        Ok(RequestDefaults {
            seed,
            ignore_eos: ignore_eos.unwrap_or(false),
            special: special.unwrap_or(false),
            logit_bias,
            grammar,
        })
    }

    fn compile(flag: &str, gbnf: &str) -> Result<Arc<Grammar>, String> {
        Grammar::from_str_with_root(gbnf, "root")
            .map(Arc::new)
            .map_err(|e| format!("{flag}: {e}"))
    }

    fn user_grammar(flag: &str, gbnf: &str) -> Result<DefaultGrammar, String> {
        let grammar = Self::compile(flag, gbnf)?;
        Ok(DefaultGrammar {
            completion: Arc::clone(&grammar),
            chat: grammar,
            kind: GrammarType::User,
        })
    }

    fn schema_grammar(flag: &str, text: &str) -> Result<DefaultGrammar, String> {
        let schema: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("{flag}: {e}"))?;
        let compile = |schema: &serde_json::Value| {
            let gbnf = json_schema_to_grammar_value(schema).map_err(|e| format!("{flag}: {e}"))?;
            Self::compile(flag, &gbnf)
        };
        let completion = compile(&schema)?;
        let chat = if schema.as_object().is_some_and(|o| o.is_empty()) {
            compile(&serde_json::json!({"type": "object"}))?
        } else {
            Arc::clone(&completion)
        };
        Ok(DefaultGrammar {
            completion,
            chat,
            kind: GrammarType::OutputFormat,
        })
    }

    /// The seed a request runs under: its own, else `-s`, else fresh.
    pub(crate) fn seed(&self, request: Option<u64>) -> u64 {
        self.fixed_seed(request).unwrap_or_else(random_seed)
    }

    /// The seed when one is fixed, by the request or by `-s`: what makes
    /// a sampled answer reproducible, and so cacheable.
    pub(crate) fn fixed_seed(&self, request: Option<u64>) -> Option<u64> {
        request.or(self.seed)
    }

    pub(crate) fn ignore_eos(&self, request: Option<bool>) -> bool {
        request.unwrap_or(self.ignore_eos)
    }

    /// Whether special tokens are written: the request's
    /// `skip_special_tokens`, else `--special`.
    pub(crate) fn keep_special_tokens(&self, skip: Option<bool>) -> bool {
        skip.map_or(self.special, |skip| !skip)
    }

    /// The biases a request runs under (see the module doc): its own
    /// `logit_bias` when it carries one, else `-l` plus the
    /// end-of-generation bans `--ignore-eos` adds, and the bans again
    /// for a request `ignore_eos: true`.
    ///
    /// `request` is `Some` whenever the body carried the field, `null`
    /// included ([`crate::logit_bias::present`]).
    pub(crate) fn logit_bias(
        &self,
        request: Option<&serde_json::Value>,
        request_ignore_eos: Option<bool>,
        route: &str,
    ) -> Result<LogitBias, ApiError> {
        let mut bias = match request {
            Some(value) => LogitBias::parse(Some(value), route)?,
            None => {
                let mut bias = LogitBias::from_flag(&self.logit_bias);
                if self.ignore_eos {
                    bias.ban_end_of_generation();
                }
                bias
            }
        };
        if request_ignore_eos == Some(true) {
            bias.ban_end_of_generation();
        }
        Ok(bias)
    }

    /// The default grammar for `/completion` and `/v1/completions`, for
    /// a request that stated no constraint of its own.
    pub(crate) fn completion_grammar(&self) -> Option<(Arc<Grammar>, GrammarType)> {
        self.grammar
            .as_ref()
            .map(|g| (Arc::clone(&g.completion), g.kind))
    }

    /// The default grammar for a chat request that stated no constraint
    /// of its own. Tools in use replace it upstream with the grammar the
    /// template builds for them, so it is `None` then.
    pub(crate) fn chat_grammar(&self, tools_active: bool) -> Option<(Arc<Grammar>, GrammarType)> {
        if tools_active {
            return None;
        }
        self.grammar.as_ref().map(|g| (Arc::clone(&g.chat), g.kind))
    }
}

#[cfg(test)]
mod wire_tests;

#[cfg(test)]
mod tests {
    use super::*;

    fn defaults(json: &str) -> Result<RequestDefaults, String> {
        RequestDefaults::from_defaults(&SamplingDefaults::from_env_value(Some(json))?)
    }

    /// `-s N` fixes the seed of a request that names none; the request's
    /// own wins; `-1` and `LLAMA_DEFAULT_SEED` are a fresh one.
    #[test]
    fn the_default_seed_fills_only_a_silent_request() {
        let d = defaults(r#"{"seed": 42}"#).expect("valid");
        assert_eq!(d.seed(None), 42);
        assert_eq!(d.seed(Some(7)), 7);
        assert_eq!(d.fixed_seed(None), Some(42));
        for fresh in [r#"{"seed": -1}"#, r#"{"seed": 4294967295}"#, "{}"] {
            let d = defaults(fresh).expect("valid");
            assert_eq!(d.fixed_seed(None), None, "{fresh}");
        }
        for bad in [r#"{"seed": -2}"#, r#"{"seed": 4294967296}"#] {
            assert!(defaults(bad).is_err(), "{bad} was accepted");
        }
    }

    #[test]
    fn ignore_eos_is_a_default_the_request_overrides() {
        let d = defaults(r#"{"ignore_eos": true}"#).expect("valid");
        assert!(d.ignore_eos(None));
        assert!(!d.ignore_eos(Some(false)));
        assert!(!NONE.ignore_eos(None));
        assert!(NONE.ignore_eos(Some(true)));
    }

    /// Upstream's list arithmetic: `-l` is the list a silent request
    /// gets, `--ignore-eos` adds the end-of-generation bans to it, a
    /// request's own `logit_bias` (even `null`) replaces both, and a
    /// request `ignore_eos: true` appends the bans again.
    #[test]
    fn a_request_logit_bias_replaces_the_default_list() {
        let d = defaults(r#"{"logit_bias": ["1+5", "2-inf"], "ignore_eos": true}"#).expect("valid");
        let resolve = |b: LogitBias| {
            let mut scores = vec![0.0f32; 4];
            let entries = b.resolve(|_| Vec::new(), &[3]);
            frink_models::sampling::logit_bias_arg::apply(&entries, &mut scores);
            scores
        };
        let silent = resolve(d.logit_bias(None, None, "/completion").expect("ok"));
        assert_eq!(silent, vec![0.0, 5.0, f32::NEG_INFINITY, f32::NEG_INFINITY]);
        let own = serde_json::json!({"0": 1.0});
        let replaced = resolve(d.logit_bias(Some(&own), None, "/completion").expect("ok"));
        assert_eq!(
            replaced,
            vec![1.0, 0.0, 0.0, 0.0],
            "the request's list only"
        );
        let null = serde_json::Value::Null;
        let cleared = resolve(d.logit_bias(Some(&null), None, "/completion").expect("ok"));
        assert_eq!(cleared, vec![0.0; 4]);
        let banned = resolve(
            d.logit_bias(Some(&null), Some(true), "/completion")
                .expect("ok"),
        );
        assert_eq!(banned, vec![0.0, 0.0, 0.0, f32::NEG_INFINITY]);
        // No flag: a request's ignore_eos still bans them, as upstream's
        // request field does.
        let own = resolve(
            NONE.logit_bias(None, Some(true), "/completion")
                .expect("ok"),
        );
        assert_eq!(own, vec![0.0, 0.0, 0.0, f32::NEG_INFINITY]);
    }

    /// Each grammar flag compiles to its kind; an empty `-j` schema is
    /// any object on the chat routes; tools in use replace it there.
    #[test]
    fn the_grammar_flags_compile_once_with_their_kind() {
        let g = defaults(r#"{"grammar": "root ::= \"a\""}"#).expect("valid");
        assert_eq!(g.completion_grammar().expect("set").1, GrammarType::User);
        assert!(g.chat_grammar(true).is_none());
        let j = defaults(r#"{"json_schema": "{}"}"#).expect("valid");
        let (completion, kind) = j.completion_grammar().expect("set");
        let (chat, _) = j.chat_grammar(false).expect("set");
        assert_eq!(kind, GrammarType::OutputFormat);
        assert!(!Arc::ptr_eq(&completion, &chat), "{{}} is two grammars");
        let typed = defaults(r#"{"json_schema": "{\"type\": \"boolean\"}"}"#).expect("valid");
        let (completion, _) = typed.completion_grammar().expect("set");
        let (chat, _) = typed.chat_grammar(false).expect("set");
        assert!(Arc::ptr_eq(&completion, &chat));
        assert!(NONE.completion_grammar().is_none());
    }

    /// The file flags read their file at startup.
    #[test]
    fn the_file_flags_read_their_file() {
        let dir = std::env::temp_dir().join(format!("frink-404c-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("dir");
        let gbnf = dir.join("g.gbnf");
        std::fs::write(&gbnf, "root ::= \"x\"").expect("write");
        let schema = dir.join("s.json");
        std::fs::write(&schema, r#"{"type": "integer"}"#).expect("write");
        let json = |key: &str, path: &std::path::Path| {
            serde_json::json!({ key: path.to_str().expect("utf-8") }).to_string()
        };
        let g = defaults(&json("grammar_file", &gbnf)).expect("valid");
        assert_eq!(g.completion_grammar().expect("set").1, GrammarType::User);
        let j = defaults(&json("json_schema_file", &schema)).expect("valid");
        assert_eq!(
            j.completion_grammar().expect("set").1,
            GrammarType::OutputFormat
        );
        let missing = defaults(&json("grammar_file", &dir.join("absent")));
        assert!(missing.err().expect("refused").contains("--grammar-file"));
        std::fs::remove_dir_all(&dir).ok();
    }

    /// What upstream throws on, and two grammars at once, stop the
    /// server by name.
    #[test]
    fn what_cannot_be_served_is_refused_by_name() {
        for (json, name) in [
            (r#"{"grammar": "root ::= \"a"}"#, "--grammar"),
            (r#"{"json_schema": "not json"}"#, "--json-schema"),
            (
                r#"{"json_schema": "{\"type\": \"object\", \"patternProperties\": {\"^a\": {}}}"}"#,
                "--json-schema",
            ),
            (r#"{"logit_bias": ["15043"]}"#, "--logit-bias"),
            (
                r#"{"grammar": "root ::= \"a\"", "json_schema": "{}"}"#,
                "mutually exclusive",
            ),
        ] {
            let err = defaults(json).err().unwrap_or_else(|| panic!("{json}"));
            assert!(err.contains(name), "{json}: {err}");
        }
    }
}
