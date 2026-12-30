//! The API keys a server accepts, and the highest request `priority`
//! each one may ask for (#880).
//!
//! The keys are llama-server's (`common/arg.cpp`, `--api-key` and
//! `--api-key-file`): a comma-separated list, a file with one key per
//! line, or both. [`cli`](crate::cli) joins the two into `FRINK_API_KEY`,
//! which is split here as upstream splits the flag.
//!
//! The limits are frink's own, since llama-server has no `priority`.
//! `FRINK_API_KEY_MAX_PRIORITY` holds one entry per key, in the keys'
//! order, so that no key is written twice.

use crate::ApiError;
use frink_core::argv::parse_csv_row;
use std::sync::{Arc, Mutex, MutexGuard};

/// The highest `priority` a request may ask for, from the key it came
/// with. No limit on a server without keys, or for a key without one.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct PriorityCap(Option<i32>);

impl PriorityCap {
    pub(crate) const NONE: Self = PriorityCap(None);

    #[cfg(test)]
    pub(crate) fn at(max: i32) -> Self {
        PriorityCap(Some(max))
    }

    /// The priority a request is scheduled at. One above the limit is
    /// refused (ADR 0002). One that names none runs at 0, or at the
    /// limit when that is below 0: otherwise leaving the field out would
    /// beat the limit.
    pub(crate) fn admit(self, asked: Option<i32>) -> Result<Option<i32>, ApiError> {
        match (self.0, asked) {
            (Some(max), Some(p)) if p > max => Err(crate::invalid_request(
                &format!("`priority` is {p}; this API key may ask for at most {max}"),
                "priority",
            )),
            (Some(max), None) if max < 0 => Ok(Some(max)),
            _ => Ok(asked),
        }
    }
}

/// Every key the server accepts. Never empty: a server with no keys has
/// no ring.
pub(crate) struct KeyRing {
    keys: Vec<(String, PriorityCap)>,
    guests: Mutex<Vec<String>>,
}

/// A word that opens the routes a coding agent's model needs
/// ([`crate::limits::require_api_key`]) for as long as this is held.
pub(crate) struct Guest {
    ring: Arc<KeyRing>,
    word: String,
}

impl Guest {
    pub(crate) fn word(&self) -> &str {
        &self.word
    }
}

impl Drop for Guest {
    fn drop(&mut self) {
        self.ring.guests().retain(|word| *word != self.word);
    }
}

/// Keys stay out of logs and panics.
impl std::fmt::Debug for KeyRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "KeyRing({} keys)", self.keys.len())
    }
}

impl KeyRing {
    /// `FRINK_API_KEY` and `FRINK_API_KEY_MAX_PRIORITY`.
    pub(crate) fn from_env() -> Result<Option<Self>, String> {
        let var = |name| match std::env::var(name) {
            Ok(v) => Ok(Some(v)),
            Err(std::env::VarError::NotPresent) => Ok(None),
            Err(e) => Err(format!("{name}: {e}")),
        };
        Self::parse(
            var("FRINK_API_KEY")?.as_deref(),
            var("FRINK_API_KEY_MAX_PRIORITY")?.as_deref(),
        )
    }

    pub(crate) fn parse(keys: Option<&str>, caps: Option<&str>) -> Result<Option<Self>, String> {
        let Some(keys) = keys else {
            return match caps {
                None => Ok(None),
                Some(_) => Err("FRINK_API_KEY_MAX_PRIORITY is set without FRINK_API_KEY".into()),
            };
        };
        let keys: Vec<String> = parse_csv_row(keys)
            .into_iter()
            .filter(|k| !k.is_empty())
            .collect();
        if keys.is_empty() {
            return Err(
                "FRINK_API_KEY holds no key, which would leave every route open. \
                        Unset it to serve without one"
                    .into(),
            );
        }
        let caps = match caps {
            None => vec![PriorityCap::NONE; keys.len()],
            Some(spec) => spec
                .split(',')
                .map(|entry| match entry.trim() {
                    "" => Ok(PriorityCap::NONE),
                    n => n.parse().map(|n| PriorityCap(Some(n))).map_err(|_| {
                        format!("FRINK_API_KEY_MAX_PRIORITY: {n:?} is not a 32-bit signed integer")
                    }),
                })
                .collect::<Result<_, _>>()?,
        };
        if caps.len() != keys.len() {
            return Err(format!(
                "FRINK_API_KEY_MAX_PRIORITY holds {} entries for {} API keys. Give one per key, \
                 in the same order, and leave an entry empty for no limit",
                caps.len(),
                keys.len()
            ));
        }
        let ring = KeyRing {
            keys: keys.into_iter().zip(caps).collect(),
            guests: Mutex::default(),
        };
        for (i, (key, cap)) in ring.keys.iter().enumerate() {
            if ring.keys[..i].iter().any(|(k, c)| k == key && c != cap) {
                return Err(format!(
                    "API key number {} is listed twice with different priority limits",
                    i + 1
                ));
            }
        }
        Ok(Some(ring))
    }

    /// The limit of `presented`, or `None` when the server does not
    /// accept it.
    pub(crate) fn cap_of(&self, presented: &str) -> Option<PriorityCap> {
        self.keys
            .iter()
            .find(|(k, _)| k == presented)
            .map(|(_, c)| *c)
    }

    /// The limit of a request that is let in with `presented`. A guest gets
    /// the lowest that any key has, and 0 when none has one. So does a word
    /// that is no key: a guest may leave while its request is on the way.
    pub(crate) fn limit_of(&self, presented: Option<&str>) -> PriorityCap {
        let own = presented.and_then(|key| self.cap_of(key));
        own.unwrap_or_else(|| {
            let lowest = self.keys.iter().filter_map(|(_, cap)| cap.0).min();
            PriorityCap(Some(lowest.unwrap_or(0)))
        })
    }

    pub(crate) fn len(&self) -> usize {
        self.keys.len()
    }

    fn guests(&self) -> MutexGuard<'_, Vec<String>> {
        self.guests.lock().unwrap_or_else(|p| p.into_inner())
    }

    /// Accepts `word`, which nobody else can know, until the guest is
    /// dropped.
    pub(crate) fn admit_guest(self: &Arc<Self>, word: String) -> Guest {
        self.guests().push(word.clone());
        Guest {
            ring: Arc::clone(self),
            word,
        }
    }

    pub(crate) fn is_guest(&self, presented: &str) -> bool {
        self.guests().iter().any(|word| word == presented)
    }
}

/// The keys of an `--api-key-file` as a value for the variable: one per
/// line, blank lines and lines starting with `#` skipped, as upstream.
pub(crate) fn row_from_file(text: &str) -> String {
    text.lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|key| format!("\"{}\"", key.replace('"', "\"\"")))
        .collect::<Vec<_>>()
        .join(",")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ring(keys: &str, caps: Option<&str>) -> KeyRing {
        KeyRing::parse(Some(keys), caps).unwrap().unwrap()
    }

    #[test]
    fn keys_split_as_llama_server_splits_them() {
        let one = ring("sk-one", None);
        assert_eq!(
            (one.len(), one.cap_of("sk-one")),
            (1, Some(PriorityCap::NONE))
        );
        let many = ring(r#"a,,"b,c",d"#, None);
        assert_eq!(many.len(), 3);
        for key in ["a", "b,c", "d"] {
            assert!(many.cap_of(key).is_some(), "{key}");
        }
        for key in ["", "b", "c", "a,", "A"] {
            assert!(many.cap_of(key).is_none(), "{key:?} was accepted");
        }
    }

    /// A file's keys survive the trip through the variable, whatever
    /// characters they hold.
    #[test]
    fn a_key_file_skips_comments_and_blanks_and_keeps_odd_keys() {
        let row = row_from_file("# ours\n\nplain\r\nwith,comma\n\"quoted\"\nin#side\n");
        let ring = ring(&row, None);
        assert_eq!(ring.len(), 4);
        for key in ["plain", "with,comma", "\"quoted\"", "in#side"] {
            assert!(ring.cap_of(key).is_some(), "{key}");
        }
        assert_eq!(row_from_file("# only a comment\n"), "");
    }

    #[test]
    fn a_guest_never_gets_ahead_of_a_key() {
        for (caps, most) in [
            (None, 0),
            (Some(","), 0),
            (Some("5,"), 5),
            (Some("7,-3"), -3),
        ] {
            let ring = Arc::new(ring("a,b", caps));
            let guest = ring.admit_guest("word".into());
            let limit = ring.limit_of(Some(guest.word()));
            assert_eq!(limit, PriorityCap::at(most), "{caps:?}");
            assert!(limit.admit(Some(999_999)).is_err());
            drop(guest);
            assert_eq!(ring.limit_of(Some("word")), limit, "it has just left");
        }
        let ring = ring("a,b", Some("5,"));
        assert_eq!(ring.limit_of(Some("a")), PriorityCap::at(5));
        assert_eq!(ring.limit_of(Some("b")), PriorityCap::NONE);
    }

    #[test]
    fn limits_follow_the_keys_order() {
        let ring = ring("a,b,c", Some("5, ,-3"));
        assert_eq!(ring.cap_of("a"), Some(PriorityCap::at(5)));
        assert_eq!(ring.cap_of("b"), Some(PriorityCap::NONE));
        assert_eq!(ring.cap_of("c"), Some(PriorityCap::at(-3)));
    }

    #[test]
    fn what_cannot_be_honoured_is_refused_at_startup() {
        assert!(KeyRing::parse(None, None).unwrap().is_none());
        for (keys, caps, why) in [
            (Some(""), None, "holds no key"),
            (Some(","), None, "holds no key"),
            (None, Some("1"), "without FRINK_API_KEY"),
            (Some("a,b"), Some("1"), "1 entries for 2"),
            (Some("a"), Some("high"), "not a 32-bit"),
            (Some("a"), Some("2147483648"), "not a 32-bit"),
            (Some("a,a"), Some("1,2"), "listed twice"),
        ] {
            let err = KeyRing::parse(keys, caps).unwrap_err();
            assert!(err.contains(why), "{keys:?} {caps:?}: {err}");
        }
        let secret = format!("{:?}", ring("sk-secret", None));
        assert!(!secret.contains("sk-secret"), "{secret}");
    }

    #[test]
    fn a_priority_above_the_limit_is_refused_and_never_lowered() {
        assert_eq!(
            PriorityCap::NONE.admit(Some(i32::MAX)).unwrap(),
            Some(i32::MAX)
        );
        assert_eq!(PriorityCap::NONE.admit(None).unwrap(), None);
        let cap = PriorityCap::at(3);
        assert_eq!(cap.admit(Some(3)).unwrap(), Some(3));
        assert_eq!(cap.admit(None).unwrap(), None);
        let (status, body) = cap.admit(Some(4)).unwrap_err();
        assert_eq!(status, axum::http::StatusCode::BAD_REQUEST);
        assert_eq!(body.0["error"]["param"], "priority");
        assert_eq!(PriorityCap::at(-2).admit(None).unwrap(), Some(-2));
        assert!(PriorityCap::at(-2).admit(Some(0)).is_err());
    }

    /// A server holding `keys`, its routes behind the real auth layer.
    fn app(keys: &str, caps: &str) -> axum::Router {
        use std::sync::Arc;
        let ring = Arc::new(ring(keys, Some(caps)));
        let mut state = crate::tests::test_state(
            crate::tests::test_model_full_byte_vocab(),
            crate::ResponseCache::new(8, std::time::Duration::from_secs(60)),
        );
        state.api_keys = Some(Arc::clone(&ring));
        crate::tests::test_app_with_state(Arc::new(state)).layer(
            axum::middleware::from_fn_with_state(ring, crate::limits::require_api_key),
        )
    }

    /// Every wire with a `priority`, buffered and streamed, holds a key
    /// to its own limit, whichever header carries the key.
    #[tokio::test]
    async fn every_route_refuses_a_priority_above_the_keys_limit() {
        use crate::tests::post_json_with_headers as post;
        use frink_api::routes;
        let app = app("low,high", "1,9");
        let chat = serde_json::json!({"model": "x", "max_tokens": 2,
            "messages": [{"role": "user", "content": "hi"}]});
        let wires = [
            (routes::V1_CHAT_COMPLETIONS, chat, true),
            (
                routes::V1_COMPLETIONS,
                serde_json::json!({"prompt": "hi", "max_tokens": 2}),
                false,
            ),
            (
                routes::COMPLETION,
                serde_json::json!({"prompt": "hi", "n_predict": 2}),
                true,
            ),
        ];
        for (uri, base, streams) in wires {
            for stream in [false, true] {
                if stream && !streams {
                    continue;
                }
                let ask = |priority: i32| {
                    let mut body = base.clone();
                    body["stream"] = stream.into();
                    body["priority"] = priority.into();
                    body
                };
                for header in [("authorization", "Bearer low"), ("x-api-key", "low")] {
                    let (status, answer) = post(&app, uri, ask(5), &[header]).await;
                    assert_eq!(status, 400, "{uri} stream={stream}: {answer}");
                    let message = answer["error"]["message"].as_str().unwrap_or_default();
                    assert!(message.contains("`priority` is 5"), "{uri}: {answer}");
                    assert!(message.contains("at most 1"), "{uri}: {answer}");
                    let (status, answer) = post(&app, uri, ask(1), &[header]).await;
                    assert_eq!(status, 200, "{uri} at the limit: {answer}");
                }
                let high = [("x-api-key", "high")];
                let (status, answer) = post(&app, uri, ask(5), &high).await;
                assert_eq!(status, 200, "{uri} with the other key: {answer}");
                let (status, _) = post(&app, uri, ask(1), &[("x-api-key", "low,high")]).await;
                assert_eq!(status, 401, "{uri}: the whole list is not a key");
            }
        }
    }
}
