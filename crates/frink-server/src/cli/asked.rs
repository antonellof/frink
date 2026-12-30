//! What a `serve` command line asks for, to a program that starts the
//! server for its user (`frink start`).

use std::net::IpAddr;

use frink_models::engine_factory::{select_engine_kind, SelectedEngineKind};

use super::ServerArgs;

/// The parts of a [`ServerArgs`] that decide which server is meant.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct Asked {
    /// `-m`.
    pub model: Option<String>,
    /// `-hf`, and `-hff`.
    pub repo: Option<(String, Option<String>)>,
    pub offline: bool,
    pub host: Option<IpAddr>,
    pub port: Option<u16>,
    pub alias: Option<String>,
    /// The keys of `--api-key` and `--api-key-file`, as `FRINK_API_KEY`
    /// takes them.
    pub keys: Option<String>,
    pub hf_token: Option<String>,
    pub https: bool,
    /// `-np`, `-cb`, a draft or speculative decoding: each has its own
    /// way with the conversations the server keeps.
    own_decode: bool,
}

/// Settings of the server that hold a conversation's KV in another way,
/// or a draft that needs it all. Any of them excludes the prefix cache,
/// or has the server refuse it.
const OTHER_KV: &[&str] = &[
    "FRINK_CONTINUOUS_BATCHING",
    "FRINK_KV_POOL_BLOCKS",
    "FRINK_KV_BYTE_BUDGET",
    "FRINK_PAGED_KV_BLOCKS",
    crate::server_draft::DRAFT_ENV,
    crate::server_draft::SPEC_TYPE_ENV,
];

impl ServerArgs {
    pub fn asked(&self) -> anyhow::Result<Asked> {
        Ok(Asked {
            model: self.model.clone(),
            repo: self.hf_repo.clone().map(|r| (r, self.hf_file.clone())),
            offline: self.offline,
            host: self.host,
            port: self.port,
            alias: self.alias.clone(),
            keys: super::api_key_row(&self.api_key, &self.api_key_file)?,
            hf_token: self.hf_token.clone(),
            https: self.ssl_key_file.is_some() || self.ssl_cert_file.is_some(),
            own_decode: self.parallel.is_some()
                || self.cont_batching
                || self.model_draft.is_some()
                || self.spec != Default::default(),
        })
    }
}

impl Asked {
    /// Whether a server for a model of `arch` takes
    /// `FRINK_PREFIX_CACHE_ENTRIES` with the rest that was asked for. It
    /// refuses to start with a combination it cannot honour, so a default
    /// may only be added where this says so.
    pub fn can_keep_prefixes(
        &self,
        arch: Option<&str>,
        env: impl Fn(&str) -> Option<String>,
    ) -> bool {
        let generic = arch.is_some_and(|arch| {
            matches!(
                select_engine_kind(arch),
                Ok(SelectedEngineKind::GenericDecoder)
            )
        });
        generic && !self.own_decode && OTHER_KV.iter().all(|name| env(name).is_none())
    }
}

/// The first key of a `FRINK_API_KEY` value.
pub fn first_key(row: &str) -> Option<String> {
    frink_core::argv::parse_csv_row(row)
        .into_iter()
        .find(|key| !key.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn asked(argv: &[&str]) -> Asked {
        let argv = std::iter::once("frink-server").chain(argv.iter().copied());
        ServerArgs::parse_llama_style(argv.map(str::to_string))
            .asked()
            .unwrap()
    }

    #[test]
    fn prefixes_are_kept_only_where_the_server_would_start_with_them() {
        let none = |_: &str| None;
        assert!(asked(&[]).can_keep_prefixes(Some("llama"), none));
        assert!(!asked(&[]).can_keep_prefixes(Some("deepseek2"), none));
        assert!(!asked(&[]).can_keep_prefixes(None, none));
        for own in [&["-np", "2"][..], &["-cb"], &["-md", "d.gguf"], &["--mtp"]] {
            assert!(
                !asked(own).can_keep_prefixes(Some("llama"), none),
                "{own:?}"
            );
        }
        for name in OTHER_KV {
            let set = |asked: &str| (asked == *name).then(|| "1".to_string());
            assert!(!asked(&[]).can_keep_prefixes(Some("llama"), set), "{name}");
        }
    }

    #[test]
    fn a_key_file_and_a_key_are_one_row_and_the_first_is_used() {
        assert_eq!(asked(&["--api-key", "a,b"]).keys.as_deref(), Some("a,b"));
        assert_eq!(first_key("a,b").as_deref(), Some("a"));
        assert_eq!(first_key(r#""x,y",z"#).as_deref(), Some("x,y"));
        assert_eq!(first_key(""), None);
    }
}
