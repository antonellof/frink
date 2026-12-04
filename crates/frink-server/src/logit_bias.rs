//! `logit_bias`: a per-token additive shift, applied before every mask.
//!
//! OpenAI's field, and the last sampler knob this server refused. The
//! refusal named three blockers and all three are closed now, which is
//! why this is a row rather than a note:
//!
//! - the whole-response cache keys on the sampler settings, and a bias
//!   outside that key means two requests differing only in their bias
//!   share one answer. `GenerationKey` carries it, as it carries
//!   `crate::token_mask`;
//! - the continuous-batching worker samples through its own call site,
//!   so a bias wired into the private decode loop alone would be
//!   honoured or ignored depending on `FRINK_CONTINUOUS_BATCHING`.
//!   Both loops go through `crate::sample_step::sample_next` now;
//! - on Metal at `temperature <= 0` the decoder folds `lm_head` and
//!   argmax into the GPU stack and returns a ONE-element vector
//!   holding the chosen id, with no vocabulary left to bias.
//!   `GenerationParams::needs_vocab_logits` answers true for a biased
//!   request, which is what refuses the fold.
//!
//! # The two wire forms
//!
//! llama.cpp's server reads the field in `server-schema.cpp` (the
//! `logit_bias` handler) and takes more than OpenAI's object:
//!
//! - an OBJECT, `{"<key>": <bias>}`, where a key that `strtol` reads in
//!   full is a token id and any other key is TEXT, tokenized without
//!   BOS or special-token parsing and biased token by token;
//! - an ARRAY of `[key, bias]` pairs, where the key is an integer id or
//!   a string tokenized the same way;
//! - a bias of `false` bans the token (`-inf`).
//!
//! Every entry is applied in the order the request wrote it, each as
//! its own `+=`, which is what `llama_sampler_logit_bias_apply` does: a
//! token named twice gets both shifts, in that order, and summing them
//! first would round differently. Text keys are resolved where the
//! tokenizer is (`run_generation_emit`), in place, so the order holds.
//!
//! Where upstream SKIPS an entry silently (a `true` or string bias, a
//! pair that is not two elements long, a non-integer number as a key),
//! this server answers 400 naming it: a skipped entry is a shift the
//! caller asked for and did not get. A negative id is skipped, as
//! upstream skips it, and so is an id past the vocabulary.
//!
//! # A constraint always wins, and the ORDER is not what makes it so
//!
//! A mask writes `-f32::INFINITY`; a bias is finite (clamped to `+-100`)
//! or itself `-inf`. So `-inf + 100.0` is still `-inf` and `x + 100.0`
//! is still masked afterwards: the intersection is the same whichever
//! runs first, which is the property the whole mask closure already
//! rests on ("no mask here ever clears a `-inf`").
//!
//! That is worth writing down because the obvious claim -- "the bias
//! must run first or `+100` beats a grammar" -- is FALSE, and was in
//! this file until a sabotage that moved the bias after the masks
//! left every test green. The bias runs first because llama.cpp
//! applies it first, not because anything here depends on it.
//!
//! What a test CAN pin, and does, is the intersection itself: a token
//! forced by a bias and forbidden by `allowed_token_ids` does not come
//! back.
//!
//! # The server's list
//!
//! A request with no `logit_bias` runs under the server's: `-l`'s
//! entries, and `--ignore-eos`'s `-inf` on every end-of-generation token
//! (`crate::request_defaults`). Which tokens those are is the model's to
//! say, so the ban is one entry until the same seam that tokenizes a text
//! key lists them.

use frink_models::sampling::logit_bias_arg::BiasEntry;
use serde_json::Value;

use crate::ApiError;

/// OpenAI's range. llama.cpp has none; a value outside it is a 400
/// here rather than a clamp: clamping answers a question the caller
/// did not ask, and `1e9` is far more likely to be a units mistake than
/// an intent. `false` (a ban) is the one way past it.
const LIMIT: f32 = 100.0;

/// One shift, in the order the request wrote it.
#[derive(Debug, Clone, PartialEq)]
enum Entry {
    /// A token id and its bias.
    Id(usize, f32),
    /// Text not yet tokenized, and the bias every one of its tokens
    /// gets.
    Text(String, f32),
    /// `-inf` on every end-of-generation token of the model, which only
    /// the model can list: what `ignore_eos` adds upstream
    /// (`logit_bias_eog`, every token `llama_vocab_is_eog` names).
    EndOfGeneration,
}

/// `#[serde(deserialize_with)]` for a request's `logit_bias`: `Some`
/// whenever the body carries the field, `null` included. Upstream's
/// handler runs for any value present, clearing the `-l` list first, so
/// `"logit_bias": null` is a request for no biases at all, and serde's
/// own `Option` would read it as absent.
pub(crate) fn present<'de, D>(deserializer: D) -> Result<Option<Value>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    <Value as serde::Deserialize>::deserialize(deserializer).map(Some)
}

/// Per-token additive shifts for one request.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct LogitBias {
    entries: Vec<Entry>,
}

impl Eq for LogitBias {}

impl std::hash::Hash for LogitBias {
    /// By the BITS of each bias, because two requests that name the
    /// same shift must key the same and `f32` is not `Hash`. `NaN`
    /// cannot reach here -- [`Self::parse`] refuses it -- so there is
    /// no `NaN != NaN` case for the key to disagree with `PartialEq`
    /// about.
    fn hash<H: std::hash::Hasher>(&self, state: &mut H) {
        for entry in &self.entries {
            match entry {
                Entry::Id(id, bias) => {
                    0u8.hash(state);
                    id.hash(state);
                    bias.to_bits().hash(state);
                }
                Entry::Text(text, bias) => {
                    1u8.hash(state);
                    text.hash(state);
                    bias.to_bits().hash(state);
                }
                Entry::EndOfGeneration => 2u8.hash(state),
            }
        }
    }
}

/// `strtol(key, &end, 10)` with `*end == 0`: the key read as a whole
/// integer, or `None` when it is text.
///
/// Upstream's test, reproduced rather than approximated by Rust's
/// `parse`: `strtol` skips leading C whitespace and takes one sign, and
/// an EMPTY key consumes nothing and leaves `*end == 0`, so `""` is
/// token 0. `Some(None)` is a whole integer outside `i32`, which
/// upstream truncates into some other id and this server refuses.
fn whole_integer(key: &str) -> Option<Option<i64>> {
    if key.is_empty() {
        return Some(Some(0));
    }
    let rest = key.trim_start_matches([' ', '\t', '\n', '\x0b', '\x0c', '\r']);
    let digits = rest.strip_prefix(['+', '-']).unwrap_or(rest);
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    Some(
        rest.parse::<i64>()
            .ok()
            .filter(|v| i32::try_from(*v).is_ok()),
    )
}

impl LogitBias {
    /// Either wire form (see the module doc).
    ///
    /// `null`, `{}` and `[]` are the empty bias, which several clients
    /// send on every request as a default. Refusing those would be a
    /// false refusal: there is no token whose logit they would have
    /// moved.
    pub(crate) fn parse(value: Option<&Value>, route: &str) -> Result<Self, ApiError> {
        let mut entries = Vec::new();
        match value {
            None | Some(Value::Null) => {}
            Some(Value::Object(map)) => {
                for (key, raw) in map {
                    let bias = Self::bias(raw, &format!("logit_bias[{key:?}]"))?;
                    match whole_integer(key) {
                        Some(id) => Self::push_id(&mut entries, id, bias, key)?,
                        None => entries.push(Entry::Text(key.clone(), bias)),
                    }
                }
            }
            Some(Value::Array(pairs)) => {
                for (i, pair) in pairs.iter().enumerate() {
                    let at = format!("logit_bias[{i}]");
                    let [key, raw] = pair.as_array().map(Vec::as_slice).unwrap_or_default() else {
                        return Err(crate::invalid_request(
                            &format!("`{at}` must be a [token, bias] pair, not {pair}"),
                            "logit_bias",
                        ));
                    };
                    let bias = Self::bias(raw, &at)?;
                    match key {
                        Value::String(text) => entries.push(Entry::Text(text.clone(), bias)),
                        Value::Number(n) if n.is_i64() || n.is_u64() => {
                            let id = n.as_i64().filter(|v| i32::try_from(*v).is_ok());
                            Self::push_id(&mut entries, id, bias, &n.to_string())?;
                        }
                        other => {
                            return Err(crate::invalid_request(
                                &format!(
                                    "`{at}`'s token must be an integer id or a string, not \
                                     {other}"
                                ),
                                "logit_bias",
                            ))
                        }
                    }
                }
            }
            Some(other) => {
                return Err(crate::invalid_request(
                    &format!(
                        "`logit_bias` on {route} must be an object of token to bias or an array \
                         of [token, bias] pairs, not {other}"
                    ),
                    "logit_bias",
                ))
            }
        }
        Ok(LogitBias { entries })
    }

    /// A negative id is skipped, as upstream skips it (`tok >= 0`).
    fn push_id(
        entries: &mut Vec<Entry>,
        id: Option<i64>,
        bias: f32,
        spelled: &str,
    ) -> Result<(), ApiError> {
        let Some(id) = id else {
            return Err(crate::invalid_request(
                &format!("`logit_bias` token {spelled} is not a token id"),
                "logit_bias",
            ));
        };
        if let Ok(id) = usize::try_from(id) {
            entries.push(Entry::Id(id, bias));
        }
        Ok(())
    }

    /// A number in `-LIMIT..=LIMIT`, or `false` for a ban.
    fn bias(raw: &Value, at: &str) -> Result<f32, ApiError> {
        if raw.as_bool() == Some(false) {
            return Ok(f32::NEG_INFINITY);
        }
        let bias = raw.as_f64().ok_or_else(|| {
            crate::invalid_request(
                &format!("`{at}` must be a number, or false to ban the token; got {raw}"),
                "logit_bias",
            )
        })?;
        if !bias.is_finite() || bias.abs() > LIMIT as f64 {
            return Err(crate::invalid_request(
                &format!(
                    "`{at}` is {bias}, outside the range -{LIMIT} to {LIMIT} (send false to \
                     ban a token)"
                ),
                "logit_bias",
            ));
        }
        Ok(bias as f32)
    }

    /// `-l`'s entries, as the server-wide default list. A negative id is
    /// skipped, as applying it upstream finds no candidate; an id past
    /// the vocabulary is skipped by [`Self::apply`].
    pub(crate) fn from_flag(entries: &[BiasEntry]) -> Self {
        LogitBias {
            entries: entries
                .iter()
                .filter_map(|e| {
                    usize::try_from(e.token)
                        .ok()
                        .map(|id| Entry::Id(id, e.bias))
                })
                .collect(),
        }
    }

    /// Ban every end-of-generation token, as `ignore_eos` does upstream.
    /// Which tokens those are is the model's to say, so they are listed
    /// where the model is ([`Self::resolve`]).
    pub(crate) fn ban_end_of_generation(&mut self) {
        self.entries.push(Entry::EndOfGeneration);
    }

    /// Tokenizes every text key in place, so the order the request
    /// wrote is the order the shifts are applied in, and lists the
    /// model's end-of-generation tokens where a ban on them was asked
    /// for.
    ///
    /// `encode` must be llama.cpp's `common_tokenize(vocab, text,
    /// false)`: no BOS, special tokens read as text.
    pub(crate) fn resolve(
        &mut self,
        encode: impl Fn(&str) -> Vec<usize>,
        end_of_generation: &[usize],
    ) {
        if self.unresolved().is_none() {
            return;
        }
        self.entries = std::mem::take(&mut self.entries)
            .into_iter()
            .flat_map(|entry| match entry {
                Entry::Id(..) => vec![entry],
                Entry::Text(text, bias) => encode(&text)
                    .into_iter()
                    .map(|id| Entry::Id(id, bias))
                    .collect(),
                Entry::EndOfGeneration => end_of_generation
                    .iter()
                    .map(|&id| Entry::Id(id, f32::NEG_INFINITY))
                    .collect(),
            })
            .collect();
    }

    /// The first entry no model has resolved: a text key, or the
    /// end-of-generation ban. A generation must STOP on this rather
    /// than answer unbiased.
    pub(crate) fn unresolved(&self) -> Option<&str> {
        self.entries.iter().find_map(|e| match e {
            Entry::Text(text, _) => Some(text.as_str()),
            Entry::EndOfGeneration => Some("the end-of-generation tokens `ignore_eos` bans"),
            Entry::Id(..) => None,
        })
    }

    /// Whether this request has anything to shift.
    ///
    /// Read by `GenerationParams::needs_vocab_logits`: a backend that
    /// folded `lm_head + argmax` onto the device returns a token id
    /// rather than a vocabulary, and there would be nothing to bias.
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Adds each named bias to its token's logit, one `+=` per entry
    /// in request order.
    ///
    /// An id past the end of the vocabulary is skipped rather than a
    /// panic: the ids come from a caller and the logits from a
    /// checkpoint, and a mismatch is a refusal's job, not an index's.
    pub(crate) fn apply(&self, scores: &mut [f32]) {
        for entry in &self.entries {
            if let Entry::Id(id, bias) = entry {
                if let Some(score) = scores.get_mut(*id) {
                    *score += *bias;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn parse(v: serde_json::Value) -> LogitBias {
        LogitBias::parse(Some(&v), "/t").expect("valid")
    }

    fn applied(bias: &LogitBias, n: usize) -> Vec<f32> {
        let mut scores = vec![0.0f32; n];
        bias.apply(&mut scores);
        scores
    }

    #[test]
    fn a_bias_shifts_only_the_named_tokens() {
        let bias = parse(json!({"1": 5.0, "3": -2.5}));
        assert_eq!(applied(&bias, 4), vec![0.0, 5.0, 0.0, -2.5]);
    }

    /// llama.cpp's array form is the same shift as the object form.
    #[test]
    fn the_array_form_is_the_object_form() {
        let object = parse(json!({"1": 5.0, "3": -2.5}));
        let array = parse(json!([[1, 5.0], [3, -2.5]]));
        assert_eq!(applied(&array, 4), applied(&object, 4));
    }

    /// `false` bans the token, in both forms, past the numeric range.
    #[test]
    fn false_bans_the_token() {
        for v in [json!({"2": false}), json!([[2, false]])] {
            let scores = applied(&parse(v.clone()), 4);
            assert_eq!(scores[2], f32::NEG_INFINITY, "{v}");
            assert_eq!(scores[1], 0.0, "{v}");
        }
    }

    /// A token named twice gets both shifts, one `+=` each in request
    /// order, as `llama_sampler_logit_bias_apply` does. The values are
    /// chosen so that summing first rounds differently: in f32
    /// `(1e-6 + 100) - 100` is 0 and `1e-6 + (100 - 100)` is `1e-6`.
    #[test]
    fn a_token_named_twice_gets_both_shifts_in_order() {
        let bias = parse(json!([[0, 100.0], [0, -100.0]]));
        let mut scores = vec![1e-6f32];
        bias.apply(&mut scores);
        let in_order = (1e-6f32 + 100.0) + -100.0;
        assert_eq!(scores[0].to_bits(), in_order.to_bits());
        assert_ne!(
            in_order.to_bits(),
            1e-6f32.to_bits(),
            "summing first would give the same answer; the case proves nothing"
        );
    }

    /// A text key waits for the tokenizer and then biases each of its
    /// tokens, in the place the request wrote it.
    #[test]
    fn a_text_key_is_tokenized_in_place() {
        let mut bias = parse(json!({"1": 2.0, "ab": 3.0, "-": 1.0}));
        assert_eq!(bias.unresolved(), Some("ab"));
        assert!(!bias.is_empty());
        bias.resolve(
            |text| {
                text.bytes()
                    .map(|b| match b {
                        b'a' => 2,
                        b'b' => 3,
                        _ => 1000,
                    })
                    .collect()
            },
            &[],
        );
        assert_eq!(bias.unresolved(), None);
        // "ab" -> [2, 3]; "-" -> one id far past this vocabulary.
        assert_eq!(applied(&bias, 4), vec![0.0, 2.0, 3.0, 3.0]);
    }

    /// `strtol`'s reading of a key, including the spellings Rust's
    /// `parse` disagrees with.
    #[test]
    fn a_key_is_an_id_exactly_when_strtol_reads_all_of_it() {
        for (key, expected) in [
            ("12", Some(Some(12))),
            (" 12", Some(Some(12))),
            ("+12", Some(Some(12))),
            ("-3", Some(Some(-3))),
            ("", Some(Some(0))),
            ("12 ", None),
            ("1a", None),
            ("-", None),
            ("hello", None),
            ("99999999999", Some(None)),
        ] {
            assert_eq!(whole_integer(key), expected, "{key:?}");
        }
    }

    /// A negative id is skipped, as upstream skips it.
    #[test]
    fn a_negative_id_is_skipped() {
        for v in [json!({"-1": 5.0}), json!([[-1, 5.0]])] {
            assert!(parse(v).is_empty());
        }
    }

    /// **`-inf + 100` is still `-inf`.**
    ///
    /// The arithmetic that makes a constraint win regardless of which
    /// runs first. Pinned on its own because the module's first draft
    /// claimed the ORDER was what made it so, and it is not.
    #[test]
    fn a_bias_cannot_lift_a_masked_token() {
        let bias = parse(json!({"0": 100.0}));
        let mut scores = vec![f32::NEG_INFINITY, 0.0];
        bias.apply(&mut scores);
        assert_eq!(scores[0], f32::NEG_INFINITY, "a mask was lifted by a bias");
    }

    /// The empty forms several clients send on every request, which
    /// must not be refused: there is no token they would have moved.
    #[test]
    fn the_empty_forms_are_accepted_and_change_nothing() {
        for v in [json!({}), json!([]), serde_json::Value::Null] {
            let bias = LogitBias::parse(Some(&v), "/t").expect("accepted");
            assert!(bias.is_empty());
        }
        assert!(LogitBias::parse(None, "/t").expect("accepted").is_empty());
    }

    /// Out of range is a 400 rather than a clamp, and so is every entry
    /// upstream would skip without a word.
    #[test]
    fn a_shift_this_server_cannot_apply_as_asked_is_a_bad_request() {
        for v in [
            json!({"1": 101.0}),
            json!({"1": -100.5}),
            json!({"1": true}),
            json!({"1": "2"}),
            json!([[1, 2.0, 3.0]]),
            json!([1]),
            json!([[1.5, 2.0]]),
            json!([[null, 2.0]]),
            json!({"99999999999": 1.0}),
            json!("x"),
        ] {
            let err = LogitBias::parse(Some(&v), "/t").expect_err("refused");
            assert_eq!(err.0, axum::http::StatusCode::BAD_REQUEST, "{v}");
        }
    }

    /// An id past the vocabulary is skipped rather than panicking.
    #[test]
    fn an_out_of_range_id_does_not_panic() {
        let bias = parse(json!({"99": 10.0}));
        assert_eq!(applied(&bias, 4), vec![0.0; 4]);
    }
}

/// llama.cpp's forms through the real routes, on a byte-tokenizer
/// model where a token id IS a byte (`'A'` is 65).
#[cfg(test)]
mod wire_tests {
    use axum::http::StatusCode;
    use serde_json::json;

    use crate::tests::{post_json_uri, streaming_test_app};

    async fn greedy_text(route: &str, bias: Option<serde_json::Value>) -> String {
        let app = streaming_test_app();
        let mut body = json!({"model": "x", "prompt": "hi", "temperature": 0});
        if route == frink_api::routes::COMPLETION {
            body["n_predict"] = json!(8);
        } else {
            body["max_tokens"] = json!(8);
        }
        if let Some(b) = bias {
            body["logit_bias"] = b;
        }
        let (status, out) = post_json_uri(&app, route, body).await;
        assert_eq!(status, StatusCode::OK, "{out}");
        out["content"]
            .as_str()
            .or_else(|| out["choices"][0]["text"].as_str())
            .expect("text")
            .to_string()
    }

    /// The array form, a text key and a text pair each force `A`, on
    /// llama.cpp's own route and on OpenAI's.
    ///
    /// Sabotage: drop the `logit_bias.resolve` call at the
    /// `run_generation_emit` seam; the text forms answer a 501 from the
    /// sampler and this goes red.
    #[tokio::test]
    async fn every_upstream_form_forces_the_token() {
        let free = greedy_text(frink_api::routes::COMPLETION, None).await;
        assert!(
            !free.chars().all(|c| c == 'A'),
            "the unbiased answer was already all As, so this proves nothing: {free:?}"
        );
        for route in [
            frink_api::routes::COMPLETION,
            frink_api::routes::V1_COMPLETIONS,
        ] {
            for bias in [
                json!([[65, 100.0]]),
                json!({"A": 100.0}),
                json!([["A", 100.0]]),
            ] {
                let text = greedy_text(route, Some(bias.clone())).await;
                assert!(
                    !text.is_empty() && text.chars().all(|c| c == 'A'),
                    "{route} ignored {bias}: {text:?}"
                );
            }
        }
    }

    /// `false` bans a token, even one another entry forces: `+100`
    /// then `-inf` on `A` leaves no `A`, where `+100` alone is all `A`.
    #[tokio::test]
    async fn false_bans_the_token() {
        let banned = greedy_text(
            frink_api::routes::COMPLETION,
            Some(json!([[65, 100.0], [65, false]])),
        )
        .await;
        assert!(!banned.is_empty(), "nothing was generated");
        assert!(
            !banned.contains('A'),
            "a banned token came back: {banned:?}"
        );
    }
}
