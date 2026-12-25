//! The options of llama-server's native `/completion` this server does not
//! implement, each with the value at which it asks for nothing.

use serde_json::Value;

/// One llama.cpp option frink does not implement.
pub(super) struct Unsupported {
    /// The wire field.
    pub(super) field: &'static str,
    /// The value at which this option does nothing upstream. A request
    /// that sends it is asking for nothing and is served.
    inert: Inert,
    /// What frink is missing, said in the refusal.
    pub(super) missing: &'static str,
}

/// The shape of "this option is switched off".
enum Inert {
    Num(f64),
    /// Zero and everything below it.
    NotPositive,
    False,
    /// Absent, or present and empty. Used for list-valued options.
    EmptyList,
}

impl Unsupported {
    pub(super) fn is_inert(&self, value: &Value) -> bool {
        // Upstream's `has_value`: a `null` is an absent field.
        if value.is_null() {
            return true;
        }
        match &self.inert {
            // Upstream reads a switch as 0 or 1.
            Inert::Num(off) => value
                .as_f64()
                .or_else(|| value.as_bool().map(|on| f64::from(u8::from(on))))
                .is_some_and(|v| (v - off).abs() < f64::EPSILON),
            Inert::NotPositive => value.as_f64().is_some_and(|v| v <= 0.0),
            Inert::False => value.as_bool() == Some(false),
            Inert::EmptyList => match value {
                Value::Array(items) => items.is_empty(),
                Value::Object(fields) => fields.is_empty(),
                _ => false,
            },
        }
    }
}

/// The number at which `/completion` serves `field` without it asking
/// for anything, for `/props` to report as the default: a client that
/// sends `/props`' defaults back to `/completion` is then served. `None`
/// for a field the table does not hold as a number.
pub(crate) fn inert_number(field: &str) -> Option<f64> {
    match UNSUPPORTED.iter().find(|o| o.field == field)?.inert {
        Inert::Num(v) => Some(v),
        Inert::NotPositive => Some(0.0),
        Inert::False | Inert::EmptyList => None,
    }
}

/// Whether `field` is a switch `/completion` serves at `false`, for the
/// same reason as [`inert_number`].
pub(crate) fn inert_when_false(field: &str) -> bool {
    UNSUPPORTED
        .iter()
        .any(|o| o.field == field && matches!(o.inert, Inert::False))
}

const fn off_at(field: &'static str, off: f64, missing: &'static str) -> Unsupported {
    Unsupported {
        field,
        inert: Inert::Num(off),
        missing,
    }
}

const fn off_when_false(field: &'static str, missing: &'static str) -> Unsupported {
    Unsupported {
        field,
        inert: Inert::False,
        missing,
    }
}

const fn off_when_empty(field: &'static str, missing: &'static str) -> Unsupported {
    Unsupported {
        field,
        inert: Inert::EmptyList,
        missing,
    }
}

/// Every llama.cpp `/completion` option this server does not implement,
/// with the value at which it asks for nothing.
///
/// Read this table as the honest support matrix for the endpoint. A
/// field that is neither here nor in [`super::CompletionRequest`] is ignored: one
/// llama.cpp does not define either, or one of the few it reads that
/// change nothing in its answer here, each listed with its reason in
/// `schema_tests::WITHOUT_EFFECT`. Those tests hold every name in the
/// pin's schema to one of the three.
pub(super) const UNSUPPORTED: &[Unsupported] = &[
    off_at("mirostat", 0.0, "mirostat sampling is not implemented"),
    off_at(
        "n_probs",
        0.0,
        "per-token logprobs are not implemented; the sampler does not publish the \
         candidate distribution",
    ),
    off_at(
        "logprobs",
        0.0,
        "llama-server's other name for `n_probs`, per-token logprobs, which are not implemented \
         here; use /v1/completions or /v1/chat/completions",
    ),
    off_when_false(
        "post_sampling_probs",
        "per-token probabilities are not implemented; the sampler does not publish the \
         candidate distribution",
    ),
    off_at(
        "min_keep",
        0.0,
        "the min-keep floor is not implemented; this engine's truncation filters have no \
         minimum-candidate guarantee",
    ),
    off_when_false(
        "return_tokens",
        "raw generated token ids are not returned; the decode loop hands this layer text, \
         not ids",
    ),
    off_at(
        "n_indent",
        0.0,
        "indentation-aware stopping is not implemented",
    ),
    off_at(
        "n_keep",
        0.0,
        "context-shift retention is not implemented: frink refuses a request that does not \
         fit its context rather than discarding tokens from the middle of it, so there is \
         nothing for n_keep to protect",
    ),
    off_at(
        "n_cmpl",
        1.0,
        "more than one completion per prompt is not implemented; send the request again",
    ),
    off_at(
        "n_cache_reuse",
        0.0,
        "cache reuse via KV shifting is not implemented; frink's radix prefix cache reuses \
         a shared PREFIX only",
    ),
    Unsupported {
        field: "t_max_predict_ms",
        inert: Inert::NotPositive,
        missing: "a wall-clock limit on generation is not implemented; bound the work with \
                  n_predict",
    },
    off_at(
        "n_discard",
        0.0,
        "context shifting is not implemented: frink refuses a request that does not fit its \
         context rather than discarding tokens from the middle of it",
    ),
    off_when_false(
        "backend_sampling",
        "drawing on the backend instead of in the sampler chain is not implemented",
    ),
    off_when_false(
        "grammar_lazy",
        "a grammar that waits for a trigger is not implemented on this route; /v1/chat/completions \
         builds one for a tool call",
    ),
    off_when_empty(
        "grammar_triggers",
        "a grammar that waits for a trigger is not implemented on this route; /v1/chat/completions \
         builds one for a tool call",
    ),
    off_when_empty(
        "preserved_tokens",
        "writing chosen special tokens into the text is not implemented; \
         `skip_special_tokens: false` keeps the one that ended the answer",
    ),
    off_when_false(
        "reasoning_control",
        "ending the reasoning of a running completion is not implemented",
    ),
    off_at(
        "reasoning_budget_tokens",
        -1.0,
        "a raw completion has no reasoning block here for a budget to bound; \
         /v1/chat/completions takes one",
    ),
    off_at(
        "id_slot",
        -1.0,
        "this server has no slots to pin a request to; concurrency is per request, not per \
         slot",
    ),
    off_when_empty(
        "response_fields",
        "response field projection is not implemented; the whole object is returned",
    ),
    off_when_false(
        "return_progress",
        "prompt-processing progress frames are not implemented",
    ),
    off_when_false(
        "timings_per_token",
        "per-token timings are not implemented; `timings` is reported once, on the final \
         frame",
    ),
    off_when_empty(
        "sse_ping_interval",
        "the keepalive interval is fixed at 15s for every stream this server serves and is \
         not settable per request",
    ),
];
