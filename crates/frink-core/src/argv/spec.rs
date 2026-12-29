//! llama.cpp's `--spec-type` and `--spec-ngram-*`, one definition for both
//! front ends. What they mean is `frink_models::ngram_draft::choice`'s.

use clap::{ArgAction, Args};

#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct SpecArgs {
    /// Types of speculative decoding to use, comma-separated, llama.cpp's
    /// `--spec-type`: `ngram-simple`, `ngram-map-k`, `ngram-map-k4v`,
    /// `ngram-mod` and `ngram-cache` draft from the prompt and the answer;
    /// `draft-mtp` drafts with the MTP head in the model's own file;
    /// `draft-simple` and `draft-dflash` draft with the `-md` model, and are
    /// read from its file when no type is given; `none` drafts nothing.
    /// Given several, the first with a draft wins, n-gram types first.
    #[arg(long = "spec-type", value_name = "TYPE,...", action = ArgAction::Append)]
    pub spec_type: Vec<String>,

    /// `--spec-type ngram-mod` at its default sizes, llama.cpp's
    /// `--spec-default`.
    #[arg(long = "spec-default")]
    pub spec_default: bool,

    /// `--spec-type draft-mtp`, llama.cpp's `--mtp`.
    #[arg(long = "mtp")]
    pub mtp: bool,

    /// Tokens `ngram-simple` looks up (default 12).
    #[arg(long = "spec-ngram-simple-size-n", value_name = "N")]
    simple_n: Option<usize>,
    /// Tokens `ngram-simple` drafts (default 48).
    #[arg(long = "spec-ngram-simple-size-m", value_name = "N")]
    simple_m: Option<usize>,
    /// Accepted as llama.cpp accepts it: `ngram-simple` does not count hits
    /// there either.
    #[arg(long = "spec-ngram-simple-min-hits", value_name = "N")]
    simple_hits: Option<usize>,

    /// Tokens `ngram-map-k` looks up (default 12).
    #[arg(long = "spec-ngram-map-k-size-n", value_name = "N")]
    map_k_n: Option<usize>,
    /// Tokens `ngram-map-k` drafts (default 48).
    #[arg(long = "spec-ngram-map-k-size-m", value_name = "N")]
    map_k_m: Option<usize>,
    /// Accepted as llama.cpp accepts it: `ngram-map-k` does not count hits
    /// there either.
    #[arg(long = "spec-ngram-map-k-min-hits", value_name = "N")]
    map_k_hits: Option<usize>,

    /// Tokens `ngram-map-k4v` looks up (default 12).
    #[arg(long = "spec-ngram-map-k4v-size-n", value_name = "N")]
    map_k4v_n: Option<usize>,
    /// Tokens `ngram-map-k4v` drafts (default 48).
    #[arg(long = "spec-ngram-map-k4v-size-m", value_name = "N")]
    map_k4v_m: Option<usize>,
    /// How often `ngram-map-k4v` must have met a key to draft (default 1).
    #[arg(long = "spec-ngram-map-k4v-min-hits", value_name = "N")]
    map_k4v_hits: Option<usize>,

    /// Tokens `ngram-mod` looks up (default 24).
    #[arg(long = "spec-ngram-mod-n-match", value_name = "N")]
    mod_match: Option<usize>,
    /// Fewest tokens `ngram-mod` drafts (default 48).
    #[arg(long = "spec-ngram-mod-n-min", value_name = "N")]
    mod_min: Option<usize>,
    /// Most tokens `ngram-mod` drafts (default 64).
    #[arg(long = "spec-ngram-mod-n-max", value_name = "N")]
    mod_max: Option<usize>,
}

impl SpecArgs {
    /// Every type named, comma-separated; `None` when none was.
    pub fn types(&self) -> Option<String> {
        let mut types = self.spec_type.clone();
        if self.spec_default {
            types.push("ngram-mod".to_string());
        }
        if self.mtp {
            types.push("draft-mtp".to_string());
        }
        (!types.is_empty()).then(|| types.join(","))
    }

    /// The sizes given, as `mod-n-max=32,simple-size-n=4`: the flags' names
    /// without `--spec-ngram-`.
    pub fn sizes(&self) -> Option<String> {
        let given: Vec<String> = [
            ("simple-size-n", self.simple_n),
            ("simple-size-m", self.simple_m),
            ("simple-min-hits", self.simple_hits),
            ("map-k-size-n", self.map_k_n),
            ("map-k-size-m", self.map_k_m),
            ("map-k-min-hits", self.map_k_hits),
            ("map-k4v-size-n", self.map_k4v_n),
            ("map-k4v-size-m", self.map_k4v_m),
            ("map-k4v-min-hits", self.map_k4v_hits),
            ("mod-n-match", self.mod_match),
            ("mod-n-min", self.mod_min),
            ("mod-n-max", self.mod_max),
        ]
        .into_iter()
        .filter_map(|(name, value)| value.map(|value| format!("{name}={value}")))
        .collect();
        (!given.is_empty()).then(|| given.join(","))
    }
}
