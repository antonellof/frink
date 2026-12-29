//! The bodies `POST /v1/chat/completions` answers with, whole and
//! streamed.

use super::*;

#[derive(Serialize)]
pub(crate) struct ChatCompletionChoice {
    pub(crate) index: usize,
    pub(crate) message: ChatCompletionResponseMessage,
    pub(crate) finish_reason: &'static str,
    /// OpenAI's chat `logprobs` object, absent unless the request
    /// asked (`crate::logprobs::render_chat`). `null` and absent mean
    /// the same thing to a client here, and absent is the smaller
    /// answer.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) logprobs: Option<serde_json::Value>,
}

#[derive(Serialize)]
pub(crate) struct ChatCompletionResponseMessage {
    pub(crate) role: &'static str,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) content: Option<String>,
    /// A reasoning model's chain of thought, split out of `content`.
    /// Absent for a model that emitted none, which is also what a
    /// client that does not know the field sees.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_calls: Option<Vec<ToolCallOut>>,
}

impl ChatCompletionResponseMessage {
    /// This reply as the assistant turn a `session_id` stores.
    ///
    /// Split exactly as the response returned it: the thought in
    /// `reasoning_content`, the calls in `tool_calls`, the answer in
    /// `content`. The next turn then renders the same history a client
    /// replaying this response would send, so `preserve_reasoning` and a
    /// template that reads `reasoning_content` (GLM, DeepSeek) behave
    /// the same either way. Storing the raw generation instead replayed
    /// a reply cut off mid-thought whole, markers included (#681).
    ///
    /// All but a call the reply was cut off in. Its arguments are open
    /// JSON, which a template that reads an object refuses, and no client
    /// can take a turn back out of a session: every later request on it
    /// would be a 400.
    pub(crate) fn session_turn(&self) -> ChatMessage {
        let whole = |call: &&ToolCallOut| {
            serde_json::from_str::<serde::de::IgnoredAny>(&call.function.arguments).is_ok()
        };
        let calls: Vec<ToolCallIn> = self
            .tool_calls
            .iter()
            .flatten()
            .filter(whole)
            .map(|call| ToolCallIn {
                id: call.id.clone(),
                kind: call.kind.to_string(),
                function: ToolCallFunctionIn {
                    name: call.function.name.clone(),
                    arguments: call.function.arguments.clone(),
                },
            })
            .collect();
        ChatMessage {
            role: self.role.to_string(),
            content: self.content.clone().map(MessageContent::Text),
            tool_calls: (!calls.is_empty()).then_some(calls),
            tool_call_id: None,
            reasoning_content: self.reasoning_content.clone(),
        }
    }
}

#[derive(Serialize, Clone)]
pub(crate) struct ToolCallOut {
    pub(crate) id: String,
    #[serde(rename = "type")]
    pub(crate) kind: &'static str,
    pub(crate) function: ToolCallFunctionOut,
}

/// One tool call as a **streamed delta**.
///
/// OpenAI's incremental shape: `index` correlates the pieces, and every
/// other field is optional because the first delta of a call carries
/// its identity and the ones after it carry only more argument text. A
/// buffered path expresses a whole call as a delta with every field
/// set, so there is one type on the wire rather than two.
#[derive(Serialize, Clone)]
pub(crate) struct ToolCallDelta {
    pub(crate) index: usize,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) id: Option<String>,
    #[serde(rename = "type", skip_serializing_if = "Option::is_none")]
    pub(crate) kind: Option<&'static str>,
    pub(crate) function: ToolCallFunctionDelta,
}

#[derive(Serialize, Clone, Default)]
pub(crate) struct ToolCallFunctionDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) name: Option<String>,
    /// A literal continuation of this call's arguments JSON. A client
    /// concatenates them in `index` order and parses the result.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) arguments: Option<String>,
}

/// The id of a call the model wrote none.
pub(crate) fn call_id(index: usize) -> String {
    format!("call_{index}")
}

impl ToolCallDelta {
    /// The opening delta: identity, and no arguments yet.
    pub(crate) fn opening(index: usize, name: String, id: Option<String>) -> Self {
        ToolCallDelta {
            index,
            id: Some(id.unwrap_or_else(|| call_id(index))),
            kind: Some("function"),
            function: ToolCallFunctionDelta {
                name: Some(name),
                arguments: Some(String::new()),
            },
        }
    }

    /// A continuation: more argument text for a call already opened.
    pub(crate) fn arguments(index: usize, fragment: String) -> Self {
        ToolCallDelta {
            index,
            id: None,
            kind: None,
            function: ToolCallFunctionDelta {
                name: None,
                arguments: Some(fragment),
            },
        }
    }
}

#[derive(Serialize, Clone)]
pub(crate) struct ToolCallFunctionOut {
    pub(crate) name: String,
    /// A JSON-encoded string, matching the real OpenAI
    /// `tool_calls[].function.arguments` convention (see
    /// `ToolCallFunctionIn::arguments`'s doc comment).
    pub(crate) arguments: String,
}

#[derive(Serialize)]
pub(crate) struct ChatCompletionResponse {
    pub(crate) id: String,
    /// Non-standard extension: the same value as `id`, stated under the
    /// name the rest of frink keys by (metrics, logs, `POST /cancel`
    /// once it exists). `id` is OpenAI's completion id and a client has
    /// no way to know frink also uses it as the request key -- saying
    /// so costs one field and removes the guess.
    pub(crate) request_id: String,
    pub(crate) object: &'static str,
    pub(crate) model: String,
    pub(crate) choices: Vec<ChatCompletionChoice>,
    /// OpenAI-convention token accounting (prompt/completion/total),
    /// counted from the exact ids the generation loop processed. On a
    /// whole-response cache hit, this is the original computation's
    /// accounting (same prompt, same deterministic outcome).
    pub(crate) usage: generate::Usage,
    /// Non-standard extension field (not part of the OpenAI API
    /// contract, but additive and harmless to OpenAI-compatible
    /// clients that ignore unknown fields): "hit" if this exact
    /// cacheable request was already computed, "miss" if this request
    /// just computed and cached a fresh completion, or "skip" if
    /// nothing was stored -- either the request wasn't cacheable at all
    /// (sampling without a seed -- see
    /// `ChatCompletionRequest::is_cacheable`) or the answer was not a
    /// complete one and may not be replayed to anybody (a cancelled
    /// generation -- see `response_cache::CachedCompletion::cacheable`).
    pub(crate) frink_cache: &'static str,
}

#[derive(Serialize)]
pub(crate) struct ChatCompletionChunkDelta {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) role: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) content: Option<String>,
    /// See `ChatCompletionResponseMessage::reasoning_content`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) reasoning_content: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) tool_calls: Option<Vec<ToolCallDelta>>,
}

#[derive(Serialize)]
pub(crate) struct ChatCompletionChunkChoice {
    pub(crate) index: usize,
    pub(crate) delta: ChatCompletionChunkDelta,
    pub(crate) finish_reason: Option<&'static str>,
}

#[derive(Serialize)]
pub(crate) struct ChatCompletionChunk {
    pub(crate) id: String,
    /// Present on the **first** chunk of a stream (see
    /// `ChatCompletionResponse::request_id`). A client learns the key
    /// for this generation before any content arrives, so a live view
    /// can correlate metrics with the stream it is rendering instead of
    /// guessing which in-flight request is "probably mine" -- a guess
    /// that mis-attributes the moment two chats run at once.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) request_id: Option<String>,
    pub(crate) object: &'static str,
    pub(crate) model: String,
    pub(crate) choices: Vec<ChatCompletionChunkChoice>,
    /// Present only on the final chunk (the one carrying
    /// `finish_reason`), mirroring OpenAI's stream `usage` shape.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) usage: Option<generate::Usage>,
    #[serde(flatten)]
    pub(crate) live: ChunkLive,
}

/// What llama.cpp's `return_progress` and `timings_per_token` add to a
/// chunk.
#[derive(Default, Serialize)]
pub(crate) struct ChunkLive {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) prompt_progress: Option<frink_api::PromptProgress>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) timings: Option<serde_json::Value>,
}
