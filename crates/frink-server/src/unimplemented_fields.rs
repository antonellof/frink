//! Request fields that CHANGE WHAT COMES BACK and that this server does
//! not implement, refused BY NAME on every route that could carry them.
//!
//! Serde drops an undeclared field silently, and a caller cannot tell
//! that apart from having had it honoured: they get a 200 and an answer
//! computed under different rules than they asked for. That is the same
//! argument [`crate::unsupported_sampling`] makes for `logit_bias` and
//! `samplers`; this module is the rest of the surface, measured rather
//! than guessed.
//!
//! # What the measurement found
//!
//! Every field below was sent to a running server on 2026-09-22 and
//! answered **200** while appearing NOWHERE in `crates/frink-server`
//! or `crates/frink-api` (`grep -c` over both trees: zero). Two of them
//! were worse than absent -- they were refused on ONE route and dropped
//! on another:
//!
//! ```text
//! POST /v1/chat/completions {"n": 3}        -> 501  "n > 1 is not implemented"
//! POST /v1/completions      {"n": 3}        -> 200  one choice, no mention
//! ```
//!
//! which is this repo's dominant bug shape (two structures that must
//! agree about one thing, with nothing enforcing it) and is the exact
//! defect `sampling_knobs::ExtraSamplerFields` was built to close for
//! the knobs that ARE implemented. `n` was hand-written into the chat
//! route's validator and never reached the other two.
//!
//! # The line this table draws
//!
//! Only fields that change the TOKENS or the TEXT returned. A field
//! that a server may ignore without changing its answer -- a scheduling
//! hint, a tracing tag -- is not refused, because refusing it would
//! break a caller for whom ignoring it was correct.
//!
//! `priority` used to be absent here because it is a scheduling hint
//! that cannot change the answer. It is now SERVED
//! (`GenerationParams::priority`) on all three generation wires and
//! validated here so non-integer or out-of-range values fail by name
//! (400, ADR 0002) rather than being clamped or dropped. The value is
//! client-chosen, up to the limit of the request's API key
//! (`crate::api_keys`). `cache_salt` is served too, with a reason worth writing down: it
//! changes which prefix-cache entries a request may reuse, so a server
//! that IGNORES it can serve one caller from another's cached prefix.
//! frink's radix cache is keyed by token ids and shared across requests
//! (`policy::radix`), so the field names an isolation property rather
//! than a scheduling hint.
//!
//! # Why a flattened struct and not a `Value` walk
//!
//! The three generation routes take genuinely different bodies and
//! cannot share a request struct. They can share this one, flattened
//! into each, exactly as `ExtraSamplerFields` is -- so a field added
//! here reaches all three at once and none of them can be given a
//! refusal the others lack. [`UnimplementedFields::refuse`]
//! destructures exhaustively with no `..`, so a field added to the wire
//! struct and not answered is an unused variable and
//! `cargo clippy -- -D warnings` is a gate.

use crate::api_keys::PriorityCap;
use serde_json::Value;

use crate::{unsupported_feature, ApiError};

/// The routes whose response shape can carry more than one answer.
///
/// Which loop the request runs on is a separate question: the dedicated
/// engines serve one answer (`crate::field_support`).
///
/// Not "every OpenAI route": llama.cpp's native `/completion` returns a
/// single `content` string, and neither the Anthropic nor the Responses
/// wire has a `choices` array, so `n` has nowhere to go on them and is
/// refused by name rather than silently collapsed to one.
const SERVES_SEVERAL_CHOICES: &[&str] = &[
    frink_api::routes::V1_COMPLETIONS,
    frink_api::routes::V1_CHAT_COMPLETIONS,
];

/// Fields deserialized purely in order to be refused.
///
/// Every member is `Option`, and `None` is "the caller said nothing",
/// which is the only reading that leaves an existing client working.
/// Where a field has a default that matches what frink already does
/// (`n: 1`, `echo: false`, `skip_special_tokens: true`), that value is
/// accepted and only the other values are refused -- a caller who spells
/// out the default asked for the behaviour they are getting.
#[derive(Debug, Default, Clone, PartialEq, serde::Deserialize, serde::Serialize)]
#[serde(default)]
pub(crate) struct UnimplementedFields {
    /// OpenAI's `n`: how many completions to return. Refused above 1.
    pub(crate) n: Option<u32>,
    /// OpenAI's `best_of`: generate `k` and return the best-scoring
    /// one. Refused above 1. Was dropped on ALL THREE routes.
    pub(crate) best_of: Option<u32>,
    /// Per-token logprobs for the PROMPT, not the completion. frink
    /// scores prompt tokens in `frink perplexity` but exposes nothing
    /// for them over HTTP.
    pub(crate) prompt_logprobs: Option<Value>,
    /// On `/v1/completions`, prepend the prompt to the returned text. On
    /// the chat wires, llama.cpp's field: a stream that continues an
    /// assistant message sends that message too.
    pub(crate) echo: Option<bool>,
    /// Beam search instead of the sampler chain.
    pub(crate) use_beam_search: Option<bool>,
    /// Drop the prompt to its last `k` tokens. SERVED
    /// (`GenerationParams::truncate_prompt_tokens`); it was the most
    /// dangerous member of this table while it was refused, because
    /// IGNORING it answers a different prompt than the caller believes
    /// they sent, with no error.
    pub(crate) truncate_prompt_tokens: Option<i64>,
    /// Pre-computed embeddings in place of text. A different input
    /// path entirely, not a knob on this one.
    pub(crate) prompt_embeds: Option<Value>,
    /// Restrict sampling to these ids.
    ///
    /// SERVED (`crate::token_mask`), like `cache_salt` below: named
    /// here because this table is where every route reads its shared
    /// fields from, and typed rather than `Value` because a served
    /// field has a shape.
    pub(crate) allowed_token_ids: Option<Vec<u32>>,
    /// Forbid these strings. `stop` is implemented and is not this:
    /// `stop` ENDS the generation, this one steers around a token.
    /// SERVED; see above.
    pub(crate) bad_words: Option<Vec<String>>,
    /// `cache_salt`: the caller's prefix-cache namespace.
    ///
    /// Deserialized here because the table is where every route reads
    /// its shared fields from, but it is SERVED rather than refused --
    /// `crate::cache_salt` hashes it and the contiguous prefix cache
    /// and the response cache both key on it, and the paged store keeps
    /// a prefix tree per namespace.
    pub(crate) cache_salt: Option<String>,
    /// Advisory scheduling priority for the continuous batcher
    /// (`GenerationParams::priority`). Higher values are admitted first
    /// and evicted last; absent or `null` is `0` (arrival order).
    ///
    /// SERVED, not refused: it orders admission and preemption without
    /// changing what comes back. Read as a `Value` so non-integer values
    /// and integers outside `i32::MIN..=i32::MAX` are rejected with a
    /// 400 naming `priority` rather than silently clamped (ADR 0002) or
    /// dying as an opaque serde error.
    ///
    /// Client-chosen, up to the limit of the request's API key
    /// ([`PriorityCap`]).
    pub(crate) priority: Option<Value>,
    /// Include the model's end-of-generation token in the returned
    /// text. SERVED (`GenerationParams::keep_special_tokens`); `true`
    /// is the default and means what this server already did.
    pub(crate) skip_special_tokens: Option<bool>,
    /// Render each reported token as `"token_id:123"` instead of its
    /// text. SERVED, in the logprobs arrays, which is the only place
    /// a token is reported one at a time.
    pub(crate) return_tokens_as_token_ids: Option<bool>,
    /// llama.cpp's switch for which distribution `logprobs` reports: the
    /// one after the samplers instead of the model's own. SERVED where
    /// `logprobs` is ([`crate::token_probs::Reports`]).
    pub(crate) post_sampling_probs: Option<bool>,
}

/// What a generating route puts into its `GenerationParams` from the
/// shared fields.
///
/// A route destructures this with no `..`, so one that drops a field
/// another serves has an unused variable, which clippy's `-D warnings`
/// refuses: `/completion` used to fill five of these with constants.
pub(crate) struct SharedParams {
    pub(crate) n: usize,
    /// Whether more answers are generated than come back, so they are
    /// scored, and by their logprobs.
    pub(crate) ranks_candidates: bool,
    /// Whether the numbers are those after the samplers.
    pub(crate) post_sampling_probs: bool,
    pub(crate) priority: Option<i32>,
    pub(crate) keep_special_tokens: bool,
    pub(crate) truncate_prompt_tokens: Option<usize>,
    pub(crate) token_mask: crate::token_mask::TokenMask,
    pub(crate) cache_salt: Option<u64>,
}

impl UnimplementedFields {
    /// The fields as `GenerationParams` takes them. The destructure has no
    /// `..`: a new field is carried here or named as the route's own.
    pub(crate) fn params(&self, cap: PriorityCap) -> Result<SharedParams, ApiError> {
        let UnimplementedFields {
            // Read together: `best_of` decides how many are generated.
            n: _,
            best_of: _,
            priority: _,
            skip_special_tokens: _,
            truncate_prompt_tokens: _,
            allowed_token_ids: _,
            bad_words: _,
            cache_salt,
            // Rendered by the one route that serves them.
            prompt_logprobs: _,
            echo: _,
            return_tokens_as_token_ids: _,
            post_sampling_probs: _,
            // Refused on every route.
            use_beam_search: _,
            prompt_embeds: _,
        } = self;
        Ok(SharedParams {
            n: self.candidates(),
            ranks_candidates: self.ranks_candidates(),
            post_sampling_probs: self.post_sampling_probs(),
            priority: self.priority(cap)?,
            keep_special_tokens: self.keep_special_tokens(),
            truncate_prompt_tokens: self.truncate_prompt_tokens(),
            token_mask: self.token_mask(),
            cache_salt: crate::cache_salt::namespace(cache_salt.as_deref()),
        })
    }

    /// How many completions to GENERATE: `best_of` when it is bigger
    /// than `n`, else `n`, else one. Upstream's default for `best_of`
    /// is `n`, so a request naming neither generates one.
    pub(crate) fn candidates(&self) -> usize {
        let n = self.n.unwrap_or(1).max(1) as usize;
        let k = self.best_of.unwrap_or(0) as usize;
        n.max(k)
    }

    /// Whether the model's end-of-generation token belongs in the
    /// answer. `skip_special_tokens` defaults to true, so this is
    /// false unless the caller spelled the other value.
    pub(crate) fn keep_special_tokens(&self) -> bool {
        self.skip_special_tokens == Some(false)
    }

    /// Whether a reported token is rendered as `token_id:N`.
    pub(crate) fn tokens_as_ids(&self) -> bool {
        self.return_tokens_as_token_ids == Some(true)
    }

    /// Whether reported probabilities are those after the samplers.
    pub(crate) fn post_sampling_probs(&self) -> bool {
        self.post_sampling_probs == Some(true)
    }

    /// How many of the prompt's last tokens to keep, if the caller
    /// asked. Validated by [`Self::refuse`] before this is read.
    pub(crate) fn truncate_prompt_tokens(&self) -> Option<usize> {
        self.truncate_prompt_tokens
            .filter(|&k| k >= 1)
            .map(|k| k as usize)
    }

    /// Parses and validates `priority` as a 32-bit signed integer.
    ///
    /// Absent and `null` both mean "no priority" (default class `0`,
    /// arrival order). Non-integer values and integers outside
    /// `i32::MIN..=i32::MAX` fail with a 400 naming `priority` rather
    /// than being clamped (ADR 0002).
    ///
    /// `cap` is the limit of the key the request came with; a priority
    /// above it is a 400 as well ([`PriorityCap::admit`]).
    pub(crate) fn priority(&self, cap: PriorityCap) -> Result<Option<i32>, ApiError> {
        cap.admit(parse_priority(self.priority.as_ref())?)
    }

    /// The two steering fields as one mask, with the bad words still
    /// unresolved: the route has no tokenizer.
    pub(crate) fn token_mask(&self) -> crate::token_mask::TokenMask {
        crate::token_mask::TokenMask::requested(
            self.allowed_token_ids
                .as_ref()
                .map(|ids| ids.iter().map(|&i| i as usize).collect()),
            self.bad_words.clone().unwrap_or_default(),
        )
    }

    /// True when more will be generated than returned, which is the
    /// only case that needs a score.
    pub(crate) fn ranks_candidates(&self) -> bool {
        self.candidates() > self.n.unwrap_or(1).max(1) as usize
    }

    /// Refuse anything the caller asked for that this server does not
    /// do, naming the field and what to reach for instead.
    ///
    /// **Exhaustive destructure, no `..`.** A member added above and
    /// not answered here fails the build.
    pub(crate) fn refuse(&self, route: &str) -> Result<(), ApiError> {
        let UnimplementedFields {
            n,
            best_of,
            prompt_logprobs,
            echo,
            use_beam_search,
            truncate_prompt_tokens,
            prompt_embeds,
            allowed_token_ids,
            bad_words,
            cache_salt,
            priority,
            skip_special_tokens,
            return_tokens_as_token_ids,
            post_sampling_probs,
        } = self;

        // `n` > 1 is SERVED on the routes whose response has a
        // `choices[]` array to put the extra answers in, and refused on
        // the ones that do not: llama.cpp's native `/completion`
        // returns one `content`, and the Anthropic and Responses wires
        // have no such field at all. `n: 1` is every route.
        if n.is_some_and(|v| v > 1) && !SERVES_SEVERAL_CHOICES.contains(&route) {
            return Err(refusal(
                route,
                "n",
                "more than one completion per request on this wire, which has no `choices` array \
                 to return them in; use /v1/completions or send the request again",
            ));
        }
        // `best_of` goes where `n` goes: it needs a `choices` array to
        // return the winners in, and the same fork to generate the
        // candidates. Scored by summed logprob (`crate::best_of`).
        if best_of.is_some_and(|v| v > 1) && !SERVES_SEVERAL_CHOICES.contains(&route) {
            return Err(refusal(
                route,
                "best_of",
                "generating several completions and returning the best-scoring one on this wire, \
                 which has no `choices` array to return them in",
            ));
        }
        // Upstream's own constraint, and it is a 400 rather than a 501
        // because the field IS implemented: asking for the best 3 of 2
        // is not a request any server can serve.
        if let (Some(k), Some(n)) = (best_of, n) {
            if k < n {
                return Err(crate::invalid_request(
                    &format!("`best_of` is {k} and `n` is {n}; best_of must be at least n"),
                    "best_of",
                ));
            }
        }
        // Served on `/v1/completions` (`crate::logprobs::render_prompt`).
        // Elsewhere it is refused by name: the chat wire has no field
        // for it, and the native `/completion` returns one `content`.
        if prompt_logprobs.is_some() && route != frink_api::routes::V1_COMPLETIONS {
            return Err(refusal(
                route,
                "prompt_logprobs",
                "logprobs for the PROMPT's own tokens on this wire, which has no field for them",
            ));
        }
        // On `/v1/completions` the prompt comes back before the text, and
        // on the chat wire a stream sends the message it continues
        // (`crate::reply_reader`). llama.cpp's native `/completion` has no
        // such field.
        if echo == &Some(true) && route == frink_api::routes::COMPLETION {
            return Err(refusal(
                route,
                "echo",
                "prepending the prompt to the completion on this wire",
            ));
        }
        if use_beam_search == &Some(true) {
            return Err(refusal(
                route,
                "use_beam_search",
                "beam search; this server samples",
            ));
        }
        // Served. A 400 rather than a 501 for the values no server can
        // serve: zero asks for a prompt of nothing, and a negative
        // count is not a length. `-1` is upstream's "the model's
        // maximum", which this server does not spell that way because
        // its ceiling is a deployment setting rather than a property
        // of the checkpoint -- naming the number is the honest form.
        if truncate_prompt_tokens.is_some_and(|k| k < 1) {
            return Err(crate::invalid_request(
                "`truncate_prompt_tokens` must be at least 1: it is how many of the prompt's \
                 last tokens to keep",
                "truncate_prompt_tokens",
            ));
        }
        if prompt_embeds.is_some() {
            return Err(refusal(
                route,
                "prompt_embeds",
                "embeddings as input in place of text",
            ));
        }
        // Served, not refused (`crate::token_mask`). An EMPTY
        // `allowed_token_ids` is a 400 rather than a 501: it is a
        // request to draw from nothing, which no server can serve, and
        // honouring it would produce a row of `-inf` and a token that
        // is an artefact of argmax over negative infinity.
        if allowed_token_ids.as_ref().is_some_and(|ids| ids.is_empty()) {
            return Err(crate::invalid_request(
                "`allowed_token_ids` is empty, so there is no token this request could draw",
                "allowed_token_ids",
            ));
        }
        let _ = bad_words;
        // Served, not refused; see the field. Named here so the
        // exhaustive destructure stays exhaustive.
        let _ = cache_salt;
        // Served; validated here so out-of-range or non-integer values
        // are rejected by name (400, ADR 0002) before tokenization on
        // every generation wire.
        let _ = parse_priority(priority.as_ref())?;
        // `/completion` reports no probabilities yet, of either kind.
        if post_sampling_probs == &Some(true) && route == frink_api::routes::COMPLETION {
            return Err(refusal(
                route,
                "post_sampling_probs",
                "per-token probabilities on this wire",
            ));
        }
        // Both served; see the fields. Named so the exhaustive
        // destructure stays exhaustive.
        let _ = (skip_special_tokens, return_tokens_as_token_ids);
        Ok(())
    }
}

/// Validates `priority` as an optional 32-bit signed integer, refusing
/// non-integers and out-of-range values with a 400 naming the field
/// rather than silently clamping (ADR 0002).
fn parse_priority(raw: Option<&Value>) -> Result<Option<i32>, ApiError> {
    match raw {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            if let Some(v) = n.as_i64() {
                i32::try_from(v).map(Some).map_err(|_| {
                    crate::invalid_request(
                        &format!(
                            "`priority` is {v}; must be a 32-bit signed integer ({}..={})",
                            i32::MIN,
                            i32::MAX
                        ),
                        "priority",
                    )
                })
            } else if let Some(v) = n.as_u64() {
                Err(crate::invalid_request(
                    &format!(
                        "`priority` is {v}; must be a 32-bit signed integer ({}..={})",
                        i32::MIN,
                        i32::MAX
                    ),
                    "priority",
                ))
            } else {
                Err(crate::invalid_request(
                    &format!("`priority` must be a whole number, not {n}"),
                    "priority",
                ))
            }
        }
        Some(other) => Err(crate::invalid_request(
            &format!("`priority` must be an integer, not {other}"),
            "priority",
        )),
    }
}

/// One sentence, one shape, naming the field and the route.
///
/// A 501 rather than a 400: the request is well-formed and a server
/// that implemented the field would serve it, which is the distinction
/// `unsupported_sampling` already draws between a typo and a gap.
fn refusal(route: &str, field: &str, what: &str) -> ApiError {
    unsupported_feature(&format!(
        "`{field}` is not implemented on {route}: {what} (see docs/API.md)"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(body: serde_json::Value) -> UnimplementedFields {
        serde_json::from_value(body).expect("the struct is all-optional")
    }

    /// The defaults a caller may legitimately spell out are SERVED, not
    /// refused: they describe what this server already does.
    #[test]
    fn spelling_out_the_defaults_is_not_a_refusal() {
        for body in [
            serde_json::json!({ "n": 1 }),
            serde_json::json!({ "best_of": 1 }),
            serde_json::json!({ "echo": false }),
            serde_json::json!({ "use_beam_search": false }),
            serde_json::json!({ "skip_special_tokens": true }),
            serde_json::json!({ "return_tokens_as_token_ids": false }),
            serde_json::json!({ "priority": 0 }),
            serde_json::json!({ "priority": null }),
            serde_json::json!({}),
        ] {
            assert!(
                parse(body.clone())
                    .refuse(frink_api::routes::COMPLETION)
                    .is_ok(),
                "{body} should be served"
            );
        }
    }

    /// Every member refuses, and the message names the field. Driven
    /// from a list so a member added to the struct and forgotten here
    /// is visible as a count.
    #[test]
    fn every_field_refuses_by_name() {
        let cases: [(&str, serde_json::Value); 6] = [
            ("n", serde_json::json!({ "n": 2 })),
            ("best_of", serde_json::json!({ "best_of": 2 })),
            (
                "prompt_logprobs",
                serde_json::json!({ "prompt_logprobs": 1 }),
            ),
            (
                "use_beam_search",
                serde_json::json!({ "use_beam_search": true }),
            ),
            (
                "prompt_embeds",
                serde_json::json!({ "prompt_embeds": "AA==" }),
            ),
            (
                "post_sampling_probs",
                serde_json::json!({ "post_sampling_probs": true }),
            ),
        ];
        // Every field of the struct is accounted for: refused above,
        // or named here as SERVED. A member added to the struct and
        // forgotten in both places changes the count and fails, which
        // is the whole reason this assertion exists.
        const SERVED: [&str; 8] = [
            "cache_salt",
            "priority",
            "allowed_token_ids",
            "bad_words",
            "echo",
            "truncate_prompt_tokens",
            "skip_special_tokens",
            "return_tokens_as_token_ids",
        ];
        assert_eq!(
            cases.len() + SERVED.len(),
            serde_json::to_value(UnimplementedFields::default())
                .expect("serializes")
                .as_object()
                .expect("an object")
                .len(),
            "every field of the struct must be refused above or listed in SERVED"
        );
        for (field, body) in cases {
            // The native wire, which serves none of them: `n` is
            // SERVED on `/v1/completions` (see
            // `a_route_with_a_choices_array_serves_n`), and picking a
            // route that refuses everything keeps this test about the
            // table rather than about the exception.
            let err = parse(body)
                .refuse(frink_api::routes::COMPLETION)
                .expect_err("{field} must refuse");
            let msg = format!("{err:?}");
            assert!(msg.contains(field), "{field} not named in {msg}");
        }
    }

    /// `n` is the one field with a per-route answer, and both halves
    /// are pinned: served where the response has a `choices` array to
    /// put the answers in, refused by name where it does not.
    #[test]
    fn a_route_with_a_choices_array_serves_n() {
        let four = parse(serde_json::json!({ "n": 4 }));
        for route in [
            frink_api::routes::V1_COMPLETIONS,
            frink_api::routes::V1_CHAT_COMPLETIONS,
        ] {
            assert!(
                four.refuse(route).is_ok(),
                "{route} renders several choices and must serve `n`"
            );
        }
        // llama.cpp's native wire returns a single `content`, so there
        // is nowhere to put a second answer.
        let err = four
            .refuse(frink_api::routes::COMPLETION)
            .expect_err("no choices array");
        assert!(format!("{err:?}").contains('n'));
        // And `n: 1` is every route, including the ones that refuse
        // more: a caller spelling out the default asked for what they
        // are getting.
        let one = parse(serde_json::json!({ "n": 1 }));
        for route in [
            frink_api::routes::COMPLETION,
            frink_api::routes::V1_CHAT_COMPLETIONS,
            frink_api::routes::V1_COMPLETIONS,
        ] {
            assert!(one.refuse(route).is_ok(), "{route} refused n = 1");
        }
    }

    /// The route is in the message, because the same field may be
    /// implemented on one wire and not another later and a caller
    /// reading the error should not have to guess which one refused.
    #[test]
    fn the_message_names_the_route() {
        let err = parse(serde_json::json!({ "use_beam_search": true }))
            .refuse("/v1/chat/completions")
            .expect_err("refuses");
        assert!(format!("{err:?}").contains("/v1/chat/completions"));
    }

    /// Valid `i32` priorities parse intact; out-of-range integers and
    /// non-integers are rejected with a 400 naming `priority`, never
    /// silently clamped (ADR 0002).
    #[test]
    fn priority_rejects_out_of_range_and_non_integer_values_by_name() {
        assert_eq!(
            parse(serde_json::json!({}))
                .priority(PriorityCap::NONE)
                .unwrap(),
            None
        );
        assert_eq!(
            parse(serde_json::json!({ "priority": null }))
                .priority(PriorityCap::NONE)
                .unwrap(),
            None
        );
        for v in [i32::MIN, -10, 0, 5, i32::MAX] {
            let fields = parse(serde_json::json!({ "priority": v }));
            assert!(
                fields
                    .refuse(frink_api::routes::V1_CHAT_COMPLETIONS)
                    .is_ok(),
                "priority {v} should be accepted"
            );
            assert_eq!(fields.priority(PriorityCap::NONE).unwrap(), Some(v));
        }

        let too_high = i64::from(i32::MAX) + 1;
        let too_low = i64::from(i32::MIN) - 1;
        for bad in [
            serde_json::json!({ "priority": too_high }),
            serde_json::json!({ "priority": too_low }),
            serde_json::json!({ "priority": u64::MAX }),
            serde_json::json!({ "priority": 1.5 }),
            serde_json::json!({ "priority": 1.0 }),
            serde_json::json!({ "priority": "high" }),
            serde_json::json!({ "priority": true }),
            serde_json::json!({ "priority": [1] }),
            serde_json::json!({ "priority": {} }),
        ] {
            let err = parse(bad.clone())
                .refuse(frink_api::routes::V1_CHAT_COMPLETIONS)
                .expect_err(&format!("{bad} must be rejected"));
            assert_eq!(
                err.0,
                axum::http::StatusCode::BAD_REQUEST,
                "{bad} must return 400"
            );
            assert_eq!(
                err.1 .0["error"]["param"],
                serde_json::json!("priority"),
                "{bad} refusal must set error.param = `priority`: {:?}",
                err.1 .0
            );
            let msg = format!("{err:?}");
            assert!(
                msg.contains("priority"),
                "{bad} refusal must name `priority`: {msg}"
            );
        }
    }
}
