//! The body of `POST /v1/chat/completions`, and what it asks the
//! generator for.

use super::*;

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum MessageContent {
    Text(String),
    Parts(Vec<ContentPart>),
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
pub(crate) struct ContentPart {
    #[serde(rename = "type")]
    pub(crate) kind: String,
    #[serde(default)]
    pub(crate) text: Option<String>,
    #[serde(default)]
    pub(crate) image_url: Option<serde_json::Value>,
}

impl MessageContent {
    /// The content as one string, joined as llama.cpp joins parts for a
    /// template that reads a string (`content::join_parts`).
    pub(crate) fn as_text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Parts(parts) => {
                frink_models::chat_template::content::join_parts(ContentPart::pairs(parts))
            }
        }
    }

    /// The content as the model continues it, where llama.cpp joins parts
    /// another way (`content::continued_text`).
    pub(crate) fn as_continued_text(&self) -> String {
        match self {
            Self::Text(s) => s.clone(),
            Self::Parts(parts) => {
                frink_models::chat_template::content::continued_text(ContentPart::pairs(parts))
            }
        }
    }

    /// The content as it goes to the chat template's `Reshape`, which joins
    /// a list for a template that does not read one.
    pub(crate) fn as_json(&self) -> serde_json::Value {
        match self {
            Self::Text(s) => serde_json::json!(s),
            Self::Parts(parts) => ContentPart::pairs(parts)
                .map(|(kind, text)| serde_json::json!({"type": kind, "text": text}))
                .collect(),
        }
    }
}

impl ContentPart {
    pub(crate) fn text(text: String) -> Self {
        ContentPart {
            kind: "text".to_string(),
            text: Some(text),
            image_url: None,
        }
    }

    /// Where an image goes, once [`crate::media`] holds its bytes.
    pub(crate) fn media_marker(marker: String) -> Self {
        ContentPart {
            kind: frink_models::chat_template::content::MEDIA_MARKER.to_string(),
            text: Some(marker),
            image_url: None,
        }
    }

    /// Each part's type and text.
    pub(crate) fn pairs(parts: &[Self]) -> impl Iterator<Item = (&str, &str)> {
        parts
            .iter()
            .map(|p| (p.kind.as_str(), p.text.as_deref().unwrap_or_default()))
    }

    /// A part that carries only its type, for [`crate::media`] to refuse
    /// by it.
    pub(crate) fn bare(kind: &str) -> Self {
        ContentPart {
            kind: kind.to_string(),
            text: None,
            image_url: None,
        }
    }

    /// `{"type": "image_url", "image_url": {"url": url}}`, the part
    /// Responses' `input_image` and Messages' `image` blocks become
    /// (`server-chat.cpp:105`, `:461`).
    /// `None` makes a part with no URL, which `crate::media` refuses
    /// by name, as upstream refuses an `input_image` without one.
    pub(crate) fn image_url(url: Option<String>) -> Self {
        ContentPart {
            kind: "image_url".to_string(),
            text: None,
            image_url: Some(match url {
                Some(url) => serde_json::json!({ "url": url }),
                None => serde_json::json!({}),
            }),
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ChatMessage {
    pub(crate) role: String,
    /// `None` for an assistant message that made tool calls instead of
    /// replying with text (the real OpenAI convention: `content` and
    /// `tool_calls` are mutually exclusive on an assistant message).
    #[serde(default)]
    pub(crate) content: Option<MessageContent>,
    /// Present on a replayed assistant message that previously made
    /// one or more tool calls (conversation history a client sends
    /// back on a follow-up request).
    #[serde(default)]
    pub(crate) tool_calls: Option<Vec<ToolCallIn>>,
    /// On a `"tool"` message, the call it answers. Chat templates read
    /// it.
    #[serde(default)]
    pub(crate) tool_call_id: Option<String>,
    /// A replayed assistant turn's chain of thought, kept out of
    /// `content` on the way in and handed back to the template on the
    /// way out.
    ///
    /// It has to be a field of its own rather than prose folded into
    /// `content`, because a template that knows about reasoning wraps
    /// it in the family's own markers -- and a template that does not
    /// must be able to drop it. Concatenating it into `content` would
    /// show a model its own scratchpad as if it had said it out loud,
    /// which is exactly what the markers exist to prevent.
    ///
    /// Accepted under both spellings clients use: `reasoning_content`
    /// (the DeepSeek convention frink emits) and `reasoning`
    /// (what the OpenAI Responses and Anthropic surfaces call it), so a
    /// client can replay a turn shaped the way it received it.
    #[serde(default, alias = "reasoning")]
    pub(crate) reasoning_content: Option<String>,
}

impl ChatMessage {
    /// The text this message actually contributes to a rendered
    /// prompt: `content` verbatim for an ordinary message, or (for a
    /// replayed assistant message carrying `tool_calls`) each call
    /// re-rendered as the same `<tool_call>{...}</tool_call>` marker
    /// text a model is asked to produce for a *new* call -- see
    /// `chat_template`'s module doc comment for why.
    pub(crate) fn rendered_content(&self) -> String {
        let mut out = self
            .content
            .as_ref()
            .map(MessageContent::as_text)
            .unwrap_or_default();
        if let Some(calls) = &self.tool_calls {
            for call in calls {
                out.push_str(&format!(
                    "<tool_call>{{\"name\": \"{}\", \"arguments\": {}}}</tool_call>",
                    call.function.name, call.function.arguments
                ));
            }
        }
        out
    }
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ToolCallIn {
    #[serde(default)]
    pub(crate) id: String,
    #[serde(rename = "type", default)]
    #[expect(dead_code, reason = "read so that a type that is no string is refused")]
    pub(crate) kind: String,
    pub(crate) function: ToolCallFunctionIn,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ToolCallFunctionIn {
    pub(crate) name: String,
    /// A JSON-encoded string (the real OpenAI convention for
    /// `tool_calls[].function.arguments`), not a nested object --
    /// spliced directly into the re-rendered `<tool_call>{...}` marker
    /// text since it's already valid JSON.
    pub(crate) arguments: String,
}

/// A tool definition in the real OpenAI request shape:
/// `{"type": "function", "function": {"name", "description", "parameters"}}`.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ToolDef {
    #[serde(rename = "type", default)]
    #[expect(dead_code, reason = "read so that a type that is no string is refused")]
    pub(crate) kind: String,
    pub(crate) function: ToolFunctionDef,
}

#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ToolFunctionDef {
    pub(crate) name: String,
    #[serde(default)]
    pub(crate) description: Option<String>,
    #[serde(default)]
    pub(crate) parameters: Option<serde_json::Value>,
}

/// OpenAI's `tool_choice`: `"auto"`/`"none"`/`"required"`, or an object
/// pinning one specific function.
///
/// All four are honoured now. `"none"` hides the tools from the prompt;
/// `"auto"` offers them; `"required"` and a named function FORCE a call,
/// by compiling the offered tools into a grammar the decode loop must
/// keep parseable (`crate::tool_grammar`). Before that grammar existed
/// the last two were a 501, because a server that is asked to force a
/// call and can only ask for one in the prompt has not done what it was
/// told.
#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum ToolChoice {
    Mode(String),
    Specific(serde_json::Value),
}

impl ToolChoice {
    /// The function an object names. OpenAI's shape is
    /// `{"type":"function","function":{"name":…}}`; several clients send
    /// `{"name":…}` flat, and both name the same thing.
    pub(crate) fn named(value: &serde_json::Value) -> Option<&str> {
        let nested = value.get("function").and_then(|f| f.get("name"));
        nested.or_else(|| value.get("name"))?.as_str()
    }
}

/// OpenAI's `stop` field accepts either a single string or an array of
/// strings.
#[derive(Deserialize)]
#[serde(untagged)]
pub(crate) enum StopParam {
    One(String),
    Many(Vec<String>),
}

#[derive(Deserialize)]
pub(crate) struct ChatCompletionRequest {
    pub(crate) messages: Vec<ChatMessage>,
    /// The output budget, `max_tokens` or `max_completion_tokens`
    /// (OpenAI's current name), as llama-server aliases them. Read
    /// through [`Self::output_budget`], never directly.
    #[serde(default)]
    pub(crate) max_tokens: Option<usize>,
    #[serde(default)]
    pub(crate) max_completion_tokens: Option<usize>,
    /// `false` returns at most one tool call. Absent or `true` returns
    /// every call the model made.
    #[serde(default)]
    pub(crate) parallel_tool_calls: Option<bool>,
    #[serde(default)]
    pub(crate) temperature: Option<f32>,
    #[serde(default)]
    pub(crate) top_p: Option<f32>,
    /// llama.cpp's `--min-p`. Not an OpenAI field; accepted under the
    /// same spelling llama.cpp's server uses, because a client
    /// that sends it and is silently served an unfiltered distribution
    /// cannot tell that apart from having had it honoured.
    #[serde(default)]
    pub(crate) min_p: Option<f32>,
    #[serde(default)]
    pub(crate) top_k: Option<usize>,
    #[serde(default)]
    pub(crate) repetition_penalty: Option<f32>,
    /// llama.cpp's `typ_p`, `top_n_sigma`, `xtc_*` and `dry_*`, in ONE
    /// struct shared with the other two routes that take them. See
    /// `sampling_knobs::ExtraSamplerFields`.
    #[serde(flatten)]
    pub(crate) extra_samplers: crate::sampling_knobs::ExtraSamplerFields,
    /// Fields that change what comes back and that this server does not
    /// implement, in ONE struct shared with the other two generation
    /// routes. See `crate::unimplemented_fields`.
    #[serde(flatten)]
    pub(crate) unimplemented: crate::unimplemented_fields::UnimplementedFields,
    #[serde(default)]
    pub(crate) seed: Option<u64>,
    #[serde(default)]
    pub(crate) stop: Option<StopParam>,
    #[serde(default)]
    pub(crate) stream: Option<bool>,
    /// Frink extension. `true` asks the server to keep a replay buffer
    /// for this stream so a dropped connection can be resumed from the
    /// last `id:` seen, or drained over the JSON polling fallback.
    ///
    /// It also changes what a dropped socket *means*. Without it, the
    /// connection closing cancels the generation (see the `cancel`
    /// module). With it, the generation keeps running into the replay
    /// buffer -- which is the entire point, and the reason this is the
    /// caller's decision rather than the server's: a tab that navigated
    /// away wants the CPU back, and a tab whose proxy dropped a
    /// 90-second answer wants the answer. `POST /v1/cancel` stops a
    /// resumable stream either way.
    #[serde(default)]
    pub(crate) stream_resumable: Option<bool>,
    /// Run past the model's own end-of-generation tokens, so this
    /// request produces exactly `max_tokens`.
    ///
    /// llama.cpp's field: `true` also biases every end-of-generation
    /// token to `-inf` (`crate::request_defaults`), and absent takes the
    /// server's `--ignore-eos`. A serving benchmark needs it, because
    /// requests that stop at their own EOS finish at different lengths,
    /// and the slowest percentile is then whichever request happened to
    /// be asked for the most tokens -- a fact about the prompts,
    /// reported as a fact about the server. It does NOT withdraw the
    /// caller's own `stop` strings.
    #[serde(default)]
    pub(crate) ignore_eos: Option<bool>,
    #[serde(default)]
    pub(crate) tools: Vec<ToolDef>,
    #[serde(default)]
    pub(crate) tool_choice: Option<ToolChoice>,
    /// The OpenAI extension every reasoning-model deployment actually
    /// uses: whatever is in here becomes a top-level variable in the
    /// checkpoint's own chat template, which is how `enable_thinking`
    /// (Qwen3, gemma-4), `thinking` (DeepSeek) and `reasoning_effort`
    /// are really driven. Values here can never shadow the structural
    /// variables (`messages`, `tools`, `add_generation_prompt`) -- see
    /// `frink_models::chat_template::RenderOptions`.
    #[serde(default)]
    pub(crate) chat_template_kwargs: Option<serde_json::Map<String, serde_json::Value>>,
    /// OpenAI's own spelling of the same knob. It is folded into
    /// `chat_template_kwargs` after the merge and wins over an entry
    /// there, as in llama.cpp (`server-common.cpp:1497-1505`).
    ///
    /// `"none"` and `"off"` mean *do not think*, and are handled by
    /// [`ChatCompletionRequest::thinking_direction`] before any
    /// quantization can round them onto a thinking gear. `"none"` is
    /// also a level on a template that lists it, and then reaches the
    /// template as well.
    #[serde(default)]
    pub(crate) reasoning_effort: Option<String>,
    /// The DeepSeek wire's thinking switch: `{"type": "enabled"}` or
    /// `{"type": "disabled"}`. It decides the direction outright, and
    /// `disabled` beats any effort the same request also carries.
    #[serde(default)]
    pub(crate) thinking: Option<ThinkingSwitch>,
    /// Server-side conversation history key (see the `session`
    /// module): when set, `messages` is treated as
    /// *only the new turn(s)* to append to this session's stored
    /// history, not the whole conversation.
    #[serde(default)]
    pub(crate) session_id: Option<String>,
    /// llama.cpp's `prompt_hints`: whether the prompt says what
    /// `tool_choice` asks for ([`crate::prompt_hint`]).
    #[serde(default)]
    pub(crate) prompt_hints: Option<bool>,
    /// llama.cpp's `continue_final_message`: render the LAST message,
    /// which must be an assistant turn, as a turn still being written
    /// rather than a closed one, so the model carries on from where
    /// it stopped. `true`, `"reasoning_content"`, `"content"`, or
    /// `false`; unset, a trailing assistant message is continued by
    /// default, as llama.cpp's server does. The whole rule, its
    /// refusals included, is [`continuation`].
    #[serde(default, deserialize_with = "continuation::deserialize")]
    pub(crate) continue_final_message: continuation::ContinueFinalMessage,
    /// llama.cpp's `reasoning_budget_tokens` (alias
    /// `thinking_budget_tokens`): a token budget for the chain of
    /// thought, enforced in the sampler. `-1` or absent takes the
    /// server's `--reasoning-budget`; `0` closes the block the moment it
    /// opens; `N` allows N tokens of thought and then forces the closer.
    /// The range is checked at deserialization, so an out-of-range
    /// value is a 400 naming the field. See [`crate::reasoning_budget`].
    #[serde(default, alias = "thinking_budget_tokens")]
    pub(crate) reasoning_budget_tokens: Option<reasoning_budget::BudgetTokens>,
    /// llama.cpp's `return_progress`: a stream says how much of the prompt
    /// is done, from before its first token.
    #[serde(default)]
    pub(crate) return_progress: Option<bool>,
    /// llama.cpp's `timings_per_token`: each chunk of a stream carries the
    /// `timings` so far.
    #[serde(default)]
    pub(crate) timings_per_token: Option<bool>,
    /// llama.cpp's `reasoning_control`: lets
    /// `POST /v1/chat/completions/control` end the thought of this stream.
    #[serde(default)]
    pub(crate) reasoning_control: Option<bool>,
    /// llama.cpp's `reasoning_budget_message`: text forced before the
    /// closer when the budget runs out (`server-schema.cpp:386-398`).
    /// Vacuous without a budget, as there.
    #[serde(default)]
    pub(crate) reasoning_budget_message: Option<String>,
    /// llama.cpp's per-request `reasoning_format`
    /// (`server-common.cpp:1469-1471`): `none` leaves the thought in
    /// `content`. See [`crate::reasoning_format`].
    #[serde(default)]
    pub(crate) reasoning_format: Option<reasoning_format::RequestReasoningFormat>,
    /// OpenAI fields we explicitly reject rather than silently ignore.
    #[serde(default)]
    pub(crate) logprobs: Option<bool>,
    #[serde(default)]
    pub(crate) top_logprobs: Option<u32>,
    #[serde(default)]
    pub(crate) presence_penalty: Option<f32>,
    #[serde(default)]
    pub(crate) frequency_penalty: Option<f32>,
    #[serde(default)]
    pub(crate) response_format: Option<serde_json::Value>,
    /// llama.cpp's forms (`crate::logit_bias`). `Some` whenever the body
    /// carries it, `null` included: any value replaces the server's `-l`
    /// list (`crate::request_defaults`).
    #[serde(default, deserialize_with = "crate::logit_bias::present")]
    pub(crate) logit_bias: Option<serde_json::Value>,
    /// llama.cpp's per-request `lora: [{id, scale}]`: the scale of every
    /// loaded adapter for THIS request, unnamed adapters at 0. Resolved
    /// against the loaded adapters by `crate::lora::resolve_request`.
    #[serde(default)]
    pub(crate) lora: Option<Vec<frink_api::LoraScaleRequest>>,
    /// llama.cpp's `samplers`: the ORDER the sampler chain runs in,
    /// either a list of names or the one `;`-separated string
    /// `--samplers` takes.
    ///
    /// Read as `Value` and decided by
    /// [`crate::unsupported_sampling::parse_sampler_order`], shared with
    /// `/v1/completions` and `/completion`, so the three routes cannot
    /// disagree about which samplers exist. A sampler frink does not
    /// implement is refused BY NAME rather than dropped from the chain.
    #[serde(default)]
    pub(crate) samplers: Option<serde_json::Value>,
    /// A GBNF grammar every sampled token must keep parseable.
    ///
    /// llama.cpp's field, spelled the same way, because a client that
    /// already builds a grammar for `llama-server` should not have to
    /// build a second one. Not an OpenAI field: OpenAI states the same
    /// constraint as `response_format: {"type": "json_schema"}`, which
    /// is now compiled through the same grammar engine. Sending BOTH is
    /// two constraints on one generation and is refused -- see
    /// [`crate::grammar_request`], where every spelling is resolved.
    #[serde(default)]
    pub(crate) grammar: Option<String>,
}

/// The output budget a chat request gets when it names none.
///
/// Not OpenAI's legacy 16 -- that floor belongs to `/v1/completions`,
/// where a caller asking for a completion of a fragment usually wants a
/// fragment back. A chat client that omits `max_tokens` wants an
/// answer, and 16 tokens of one reads as a truncated server.
///
/// It is safe to be this large only because the context ceiling CLAMPS
/// rather than refuses (see `generate`): a request whose prompt leaves
/// less than this much room is served with what remains, not rejected
/// over a number the caller never set.
pub(crate) const DEFAULT_CHAT_MAX_TOKENS: usize = 32_768;

/// The DeepSeek-wire thinking switch.
#[derive(Debug, Clone, Deserialize)]
pub(crate) struct ThinkingSwitch {
    #[serde(rename = "type")]
    pub(crate) kind: String,
}

/// Every spelling a caller can use to steer the template's thinking
/// themselves. If any of these is already present in
/// `chat_template_kwargs`, the DeepSeek-wire `thinking` switch stands
/// down; the top-level `reasoning_effort` does not, as in llama.cpp.
pub(crate) const THINKING_KWARG_KEYS: [&str; 4] = [
    "enable_thinking",
    "thinking",
    "thinking_mode",
    "reasoning_effort",
];

/// The efforts that mean "do not think" rather than naming a gear.
/// Compared after trimming and lowercasing, because a client that sends
/// `"None"` means the same thing.
pub(crate) const DISABLE_EFFORTS: [&str; 2] = ["none", "off"];

impl ChatCompletionRequest {
    /// How this request's output is read: the formats the served
    /// template implies, and `parallel_tool_calls: false` as at most one
    /// call. ONE constructor, so the whole-answer route and the stream
    /// cannot read the same request two ways.
    pub(crate) fn output_posture(
        &self,
        reasoning: Option<crate::policy::parser::ReasoningFormat>,
        tools: crate::policy::parser::ToolCallFormat,
        generation_prompt: &str,
    ) -> output::OutputPosture {
        self.reasoning_posture(
            output::OutputPosture::resolve_full(reasoning, tools, generation_prompt),
            generation_prompt,
        )
        .one_call(self.parallel_tool_calls == Some(false))
        .calls(self.tools_active())
    }

    /// The request's `reasoning_format` applied to a posture: `none`
    /// keeps the thought in `content`. Every chat-shaped route reads
    /// through this, so none can split what the request asked to keep.
    pub(crate) fn reasoning_posture(
        &self,
        posture: output::OutputPosture,
        generation_prompt: &str,
    ) -> output::OutputPosture {
        match self.reasoning_format {
            Some(reasoning_format::RequestReasoningFormat::None) => {
                posture.verbatim_reasoning(generation_prompt)
            }
            Some(reasoning_format::RequestReasoningFormat::Split) | None => posture,
        }
    }

    /// [`Self::output_posture`] for the checkpoint `active` serves: both
    /// formats from its template (`ActiveModel::reasoning_format`,
    /// `ActiveModel::tool_call_format`), never from the served name
    /// alone. The one resolver `/v1/chat/completions`, `/v1/responses`
    /// and `/v1/messages` all call, so the three cannot read the same
    /// generation three ways. The Responses and Messages routes used to
    /// take the tool format from the name, which under `--alias` left a
    /// template's `<function=` calls as text and dropped
    /// `parallel_tool_calls: false` (#681).
    pub(crate) fn posture_for(
        &self,
        active: &loaded::ActiveModel,
        prompt: &prompt_input::RenderedPrompt,
    ) -> output::OutputPosture {
        self.posture_of(active.reasoning_format(), active.tool_call_format(), prompt)
    }

    /// [`Self::output_posture`] for a rendered prompt, and with it for the
    /// message the prompt continues, whatever the two formats are.
    pub(crate) fn posture_of(
        &self,
        reasoning: Option<crate::policy::parser::ReasoningFormat>,
        tools: crate::policy::parser::ToolCallFormat,
        prompt: &prompt_input::RenderedPrompt,
    ) -> output::OutputPosture {
        let (opening, continued) = prompt.reply_parts();
        self.output_posture(reasoning, tools, opening)
            .continuing(continued, self.unimplemented.echo == Some(true))
    }

    /// `max_completion_tokens`, else `max_tokens`, else a whole answer
    /// ([`DEFAULT_CHAT_MAX_TOKENS`]). Two that disagree are refused in
    /// `validate_supported_fields` before this is read.
    pub(crate) fn output_budget(&self) -> usize {
        self.max_completion_tokens
            .or(self.max_tokens)
            .unwrap_or(DEFAULT_CHAT_MAX_TOKENS)
    }

    /// This request's sampler knobs. Resolved to `SamplingParams` by
    /// `sampling_knobs`, shared with `/v1/completions`, so the two
    /// routes cannot disagree about what a knob means or which ones
    /// exist.
    ///
    /// Fallible because `samplers` is parsed here: a chain naming a
    /// sampler this engine does not have is a refusal, never a chain
    /// built without it.
    pub(crate) fn sampling_knobs(&self) -> Result<SamplingKnobs, ApiError> {
        let mut knobs = SamplingKnobs {
            temperature: self.temperature,
            top_p: self.top_p,
            min_p: self.min_p,
            top_k: self.top_k,
            repetition_penalty: self.repetition_penalty,
            presence_penalty: self.presence_penalty,
            frequency_penalty: self.frequency_penalty,
            // The OpenAI wire has no field for the penalty window; only
            // llama.cpp's native `/completion` does. See
            // `SamplingKnobs::penalty_last_n`.
            penalty_last_n: None,
            sampler_order: unsupported_sampling::parse_sampler_order(
                self.samplers.as_ref(),
                "/v1/chat/completions",
            )?,
            ..SamplingKnobs::default()
        };
        self.extra_samplers.apply(&mut knobs);
        Ok(knobs)
    }

    pub(crate) fn sampling_params(
        &self,
        model: crate::sampling_knobs::SamplerModel<'_>,
    ) -> Result<SamplingParams, ApiError> {
        self.sampling_knobs()?
            .resolve(model)
            .map_err(|e| e.refusal("/v1/chat/completions"))
    }

    pub(crate) fn stop_sequences(&self) -> Vec<String> {
        self.stop
            .as_ref()
            .map(|s| match s {
                StopParam::One(v) => vec![v.clone()],
                StopParam::Many(v) => v.clone(),
            })
            .unwrap_or_default()
    }

    /// Real tool-calling is only offered when `tools` is non-empty AND
    /// the client hasn't explicitly disabled it via `tool_choice:
    /// "none"` -- see `ToolChoice`'s doc comment for what the other
    /// values do (nothing different from `"auto"`).
    /// How many alternatives to report per position, or `None` when
    /// this request did not ask for logprobs at all.
    ///
    /// OpenAI's chat wire splits the question in two: `logprobs: true`
    /// turns the object on, and `top_logprobs: N` says how many
    /// alternatives to list. `top_logprobs` without `logprobs` is not
    /// a valid request upstream and is refused here rather than read
    /// as an implied `true`, because guessing which of two fields the
    /// caller meant is how a server answers a question nobody asked.
    pub(crate) fn n_logprobs(&self) -> Result<Option<usize>, ApiError> {
        const MAX: u32 = token_probs::MOST_REPORTED as u32;
        match (self.logprobs, self.top_logprobs) {
            (Some(true), Some(n)) if n > MAX => Err(invalid_request(
                &format!(
                    "`top_logprobs` is {n}; this server reports at most {MAX} alternatives per \
                     position, as upstream does"
                ),
                "top_logprobs",
            )),
            (Some(true), Some(n)) => Ok(Some(n as usize)),
            // `logprobs: true` alone is the chosen token's logprob and
            // no alternatives, which is what upstream's default `0`
            // means.
            (Some(true), None) => Ok(Some(0)),
            (_, Some(_)) => Err(invalid_request(
                "`top_logprobs` requires `logprobs: true`",
                "top_logprobs",
            )),
            _ => Ok(None),
        }
    }

    pub(crate) fn tools_active(&self) -> bool {
        !self.tools.is_empty()
            && !matches!(&self.tool_choice, Some(ToolChoice::Mode(m)) if m == "none")
    }

    /// Whether this request FORCES a tool call, and which tools it may
    /// choose between.
    ///
    /// `"required"` and a named function are the same question with a
    /// different answer set, so they are one function here and one
    /// grammar builder downstream. Everything else -- absent, `"auto"`,
    /// `"none"` -- forces nothing and returns `None`.
    ///
    /// An object `tool_choice` that names nothing is a 400 rather than a
    /// silent `None`: a client that sent `{"type": "function"}` and got
    /// an unforced answer cannot tell that apart from a served one.
    pub(crate) fn forced_tool_choice(&self) -> Result<Option<tool_grammar::Forced<'_>>, ApiError> {
        match &self.tool_choice {
            Some(ToolChoice::Mode(m)) if m == "required" => Ok(Some(tool_grammar::Forced::Any)),
            Some(ToolChoice::Specific(value)) => match ToolChoice::named(value) {
                Some(name) => Ok(Some(tool_grammar::Forced::Named(name))),
                None => Err(invalid_request(
                    "tool_choice must be \"auto\", \"none\", \"required\", or an object with \
                         function.name",
                    "tool_choice",
                )),
            },
            _ => Ok(None),
        }
    }

    /// The offered tools, reduced to what [`tool_grammar`] needs.
    pub(crate) fn tool_specs(&self) -> Vec<tool_grammar::ToolSpec<'_>> {
        self.tools
            .iter()
            .map(|t| tool_grammar::ToolSpec {
                name: &t.function.name,
                parameters: t.function.parameters.as_ref(),
            })
            .collect()
    }

    /// The `chat_template_kwargs` this request actually renders with.
    ///
    /// Four rules, all of them from `frink-edge`:
    ///
    /// * **The top-level `reasoning_effort` goes on last.** As in
    ///   llama.cpp (`server-common.cpp:1497-1505`), it is applied after
    ///   `chat_template_kwargs` is merged, so it wins over a
    ///   `reasoning_effort` there. Its `none`, `on` and `adaptive` set
    ///   the thinking state unless the kwargs carry a switch of their own (`enable_thinking`,
    ///   `thinking`, `thinking_mode`), which the template sees instead.
    ///   The DeepSeek-wire `thinking: {"type": …}`, which llama.cpp's
    ///   chat route does not read, stands down when the kwargs set any
    ///   of those four.
    /// * **`none` and `off` turn thinking off.** `reasoning_effort:
    ///   "none"` broadcasts the off pair; it must not be quantized onto
    ///   the nearest gear, which would turn "do not think" into "think
    ///   a little". Same for the DeepSeek-wire `thinking: {"type":
    ///   "disabled"}`, which beats any effort. Where the template lists
    ///   `none` as a level, `reasoning_effort: "none"` also reaches the
    ///   template as sent, and is dropped elsewhere, as in llama.cpp
    ///   (`server-common.cpp:1657-1664`).
    ///
    /// * **Effort reaches the template as sent**, as llama-server passes
    ///   it (`oaicompat_chat_params_parse`): a value the template does
    ///   not know renders its own fallback, or its refusal, there as
    ///   here. An empty string is no effort.
    /// * **`on` and `adaptive` are states, not levels**, where the
    ///   template has them: they select the same kwargs as the gear
    ///   `/v1/models` advertises under that name
    ///   ([`crate::policy::effort::thinking_state_kwargs`]).
    ///
    /// Every render path has to do this identically -- a request that
    /// validates against one prompt and generates from another is the
    /// failure this returns a single value to prevent.
    /// Which way this request steers thinking, before any template is
    /// consulted: `Some(false)` off, `Some(true)` on, `None` unstated.
    ///
    /// `thinking: {"type": …}` decides outright and `disabled` wins over
    /// any effort, because a client that sent both a switch and a gear
    /// meant the switch -- the gear is what it would use *if* thinking
    /// were on.
    pub(crate) fn thinking_direction(&self) -> Option<bool> {
        if let Some(switch) = &self.thinking {
            return match switch.kind.trim().to_ascii_lowercase().as_str() {
                "disabled" => Some(false),
                "enabled" => Some(true),
                // An unrecognized type is not a silent default -- see
                // `validate_supported_fields`, which rejects it.
                _ => None,
            };
        }
        let effort = self.reasoning_effort.as_ref()?;
        DISABLE_EFFORTS
            .contains(&effort.trim().to_ascii_lowercase().as_str())
            .then_some(false)
    }

    pub(crate) fn resolve_template_kwargs(
        &self,
        template: &chat_template::PromptTemplate,
    ) -> Result<serde_json::Map<String, serde_json::Value>, ApiError> {
        let request = self.chat_template_kwargs.clone().unwrap_or_default();
        // Whether the caller steered the template themselves. Read
        // BEFORE anything is added, or every request looks explicit
        // from the second statement on. The server's own defaults do not
        // count: `--chat-template-kwargs` sits under whatever a request
        // says, including its top-level knobs, as in llama.cpp.
        let caller_steered = THINKING_KWARG_KEYS.iter().any(|k| request.contains_key(*k));
        // A switch of the caller's own beats the off a top-level
        // `reasoning_effort: "none"` implies: llama.cpp sets that on
        // `inputs.enable_thinking`, which the request's kwargs then
        // overwrite in the template context (`common/chat.cpp:1057-1067`).
        let caller_switched = THINKING_KWARG_KEYS
            .iter()
            .any(|k| *k != "reasoning_effort" && request.contains_key(*k));
        let mut kwargs = template.default_kwargs().clone();
        kwargs.extend(request);

        // The DeepSeek wire's `thinking: {"type": ...}` switch, which
        // llama.cpp's chat route does not read: it stands down when the
        // kwargs steered, and `disabled` beats any effort.
        if !caller_steered && self.thinking.is_some() {
            match self.thinking_direction() {
                Some(false) => {
                    for (k, v) in crate::policy::effort::thinking_off_kwargs() {
                        kwargs.insert(k, v);
                    }
                    // Nothing below applies: an effort would re-enter a
                    // block this request just closed. A server default
                    // would too, so it goes.
                    kwargs.remove("reasoning_effort");
                    return Ok(kwargs);
                }
                Some(true) => {
                    for (k, v) in crate::policy::effort::thinking_on_kwargs() {
                        kwargs.insert(k, v);
                    }
                }
                None => {}
            }
        }

        // The top-level `reasoning_effort` goes on AFTER the merge, so it
        // wins over `chat_template_kwargs`, as in llama.cpp
        // (`server-common.cpp:1497-1505`). `none`/`off` turn thinking off
        // and clear any effort; `on`/`adaptive` select those states where
        // the template has them; an empty string says nothing. A switch
        // the request's kwargs set itself stays what the template sees.
        // `none` is llama.cpp's (`server-common.cpp:1657-1664`): it sets
        // `enable_thinking` false and nothing else, and stays the
        // template's `reasoning_effort` when the template lists it as a
        // level, and only then. `off` is frink's state name and sets
        // the whole off broadcast, as its gear does.
        if let Some(effort) = self.reasoning_effort.as_deref() {
            let normalized = effort.trim().to_ascii_lowercase();
            if DISABLE_EFFORTS.contains(&normalized.as_str()) {
                let none = crate::policy::effort::Effort::None;
                let off = if normalized == none.as_str() {
                    crate::policy::effort::none_kwargs(template.lists_effort(none))
                } else {
                    crate::policy::effort::thinking_off_kwargs()
                };
                if !caller_switched {
                    for (k, v) in off.iter().filter(|(k, _)| *k != "reasoning_effort") {
                        kwargs.insert(k.clone(), v.clone());
                    }
                }
                match off.get("reasoning_effort") {
                    Some(level) => kwargs.insert("reasoning_effort".to_string(), level.clone()),
                    None => kwargs.remove("reasoning_effort"),
                };
                return Ok(kwargs);
            }
            match template.thinking_state_kwargs(effort) {
                Some(state) => {
                    if !caller_switched {
                        kwargs.extend(state);
                    }
                }
                None if !effort.is_empty() => {
                    if let Some(why) = template.effort_refusal(effort) {
                        return Err(invalid_request(&why, "reasoning_effort"));
                    }
                    kwargs.insert("reasoning_effort".to_string(), serde_json::json!(effort));
                }
                None => {}
            }
        }
        Ok(kwargs)
    }

    /// Reject OpenAI fields we do not implement, and `tool_choice`
    /// values that would silently lie (required / named function).
    pub(crate) fn validate_supported_fields(&self, off: &OffWorker) -> Result<(), ApiError> {
        // An explicit zero is a client error, not "unset". Serde already
        // told them apart -- an absent field became
        // `DEFAULT_CHAT_MAX_TOKENS` -- so a 0 here is one the caller
        // wrote, and the engine cannot serve a zero-token budget: the
        // request would never become decodable and the client would wait
        // for an answer that cannot arrive.
        if let (Some(old), Some(new)) = (self.max_tokens, self.max_completion_tokens) {
            if old != new {
                return Err(invalid_request(
                    &format!(
                        "max_tokens ({old}) and max_completion_tokens ({new}) name two output \
                         budgets; send one"
                    ),
                    "max_completion_tokens",
                ));
            }
        }
        if self.output_budget() == 0 {
            let field = if self.max_completion_tokens.is_some() {
                "max_completion_tokens"
            } else {
                "max_tokens"
            };
            return Err(invalid_request(
                &format!("{field} must be at least 1"),
                field,
            ));
        }
        // An unrecognized switch is refused rather than read as "on":
        // a client that misspells `disabled` and is served a thinking
        // model anyway has been silently given the opposite of what it
        // asked for.
        if let Some(switch) = &self.thinking {
            let kind = switch.kind.trim().to_ascii_lowercase();
            if kind != "enabled" && kind != "disabled" {
                return Err(invalid_request(
                    "thinking.type must be \"enabled\" or \"disabled\"",
                    "thinking.type",
                ));
            }
        }
        // A string `enable_thinking` would reach the template truthy,
        // `"false"` included. llama.cpp refuses exactly the string case
        // (`server-common.cpp:1487-1495`); any other type it passes on.
        if let Some(serde_json::Value::String(_)) = self
            .chat_template_kwargs
            .as_ref()
            .and_then(|kwargs| kwargs.get("enable_thinking"))
        {
            return Err(invalid_request(
                "invalid type for \"enable_thinking\" (expected boolean, got string)",
                "chat_template_kwargs.enable_thinking",
            ));
        }
        // Served (`crate::logprobs::render_chat`); what is refused is
        // a `top_logprobs` above upstream's cap, which is a 400 on the
        // value rather than a 501 on the field.
        let n_logprobs = self.n_logprobs()?;
        if self.stream == Some(true) {
            field_support::refuse_on_chat_stream(
                n_logprobs.is_some(),
                self.unimplemented.ranks_candidates(),
            )?;
        }
        // `n` moved into `crate::unimplemented_fields` with the rest of
        // the surface: it was refused HERE and dropped on
        // `/v1/completions`, which is the split that module exists for.
        self.unimplemented.refuse("/v1/chat/completions")?;
        // Parsed to VALIDATE here, so a malformed bias is a 400
        // before any prompt is tokenized; the value itself is built
        // again where the params are.
        logit_bias::LogitBias::parse(self.logit_bias.as_ref(), "/v1/chat/completions")?;
        // Parsed here as well as in `sampling_knobs` so a bad chain is
        // a 400/501 before any prompt is rendered. The same function
        // both times, so there is no second opinion to drift from.
        unsupported_sampling::parse_sampler_order(self.samplers.as_ref(), "/v1/chat/completions")?;
        // Every spelling of "constrain the output", resolved by the one
        // function that knows the rule: `grammar` is compiled and a
        // `response_format` is decided in full -- its schema converted,
        // its unhonoured members refused by name, its unknown types
        // refused by the type they named. Done here so all of that is a
        // 400 before any prompt is rendered. The result is recompiled in
        // `generation_params`, which is the only other caller: a grammar
        // is a small parse, and one rule in two places would be two
        // rules soon enough.
        //
        // Kept as ONE call rather than a second `match` on
        // `response_format` beside it. The one that used to be here
        // answered `json_schema` with "only json_object is supported"
        // and had to be kept in step with the module by hand.
        let stated_grammar = grammar_request::for_request(
            off,
            self.grammar.as_deref(),
            self.response_format.as_ref(),
        )?;
        // A forced `tool_choice` is served by compiling the offered tools
        // into a grammar (`tool_grammar`). What can be checked without
        // knowing which checkpoint is loaded is checked here, so the
        // caller's own mistakes are refused before a prompt is rendered;
        // the rest -- whether the served family's wire format has a
        // grammar at all -- needs the model and is refused in
        // `generation_params_for_template`.
        if let Some(forced) = self.forced_tool_choice()? {
            if self.tools.is_empty() {
                return Err(invalid_request(
                    "tool_choice forces a tool call, but no tools were offered",
                    "tool_choice",
                ));
            }
            if let tool_grammar::Forced::Named(name) = forced {
                if !self.tools.iter().any(|t| t.function.name == name) {
                    return Err(invalid_request(
                        &format!(
                            "tool_choice names {name:?}, which is not one of the tools offered"
                        ),
                        "tool_choice",
                    ));
                }
            }
            // Two different constraints on one generation. Serving the
            // one we happen to compile last is not answering either.
            //
            // Asked of the RESOLVED grammar rather than of
            // `self.grammar`: a `response_format` json_schema or
            // json_object states one too, and a check spelled against
            // one field would have let the other through --
            // `generation_params_for_template` overwrites `params.grammar`
            // with the tool-call grammar on the strength of this refusal
            // having happened.
            if stated_grammar.is_some() {
                return Err(invalid_request(
                    "a forced tool_choice and a \"grammar\" or response_format \"json_schema\" \
                     or \"json_object\" are two different constraints on the same generation; \
                     send one",
                    "tool_choice",
                ));
            }
        }
        Ok(())
    }

    /// `stop_sequences()` plus `</tool_call>` when tool-calling is
    /// active -- reusing the existing stop-sequence machinery
    /// (`generate::generate`'s `earliest_stop_match`) to end generation
    /// right after a tool call's JSON body, rather than adding any new
    /// decode-time logic. `chat_params` takes it out again where a turn
    /// may hold more than one such tag (`stops_at_a_call`). See
    /// `tool_preamble`'s doc comment for the full approach.
    pub(crate) fn effective_stop_sequences(&self) -> Vec<String> {
        let mut stop = self.stop_sequences();
        if self.tools_active() {
            stop.push("</tool_call>".to_string());
        }
        stop
    }

    pub(crate) fn json_object_mode(&self) -> bool {
        self.response_format
            .as_ref()
            .and_then(|v| v.get("type"))
            .and_then(|v| v.as_str())
            == Some("json_object")
    }
}
