//! Continuing a partial assistant turn: llama.cpp's
//! `continue_final_message`.
//!
//! A reasoning model that runs out of `max_tokens` inside its chain of
//! thought returns `finish_reason: "length"`, `reasoning_content` and
//! no content at all. The natural next request is "carry on from
//! there" -- and a trailing assistant message on this server rendered
//! as a CLOSED turn followed by a fresh generation prompt, so the model
//! started over instead of continuing. This module renders the
//! continuation llama.cpp renders (`common/chat-auto-parser-generator
//! .cpp:54-71`), under llama.cpp's own field and value set:
//!
//! - `true` -- **auto**: continue the reasoning when the message has a
//!   thought and no content, otherwise continue the content;
//! - `"reasoning_content"` -- continue INSIDE the reasoning block;
//! - `"content"` -- the thought is closed and the answer continues.
//!
//! The rendering is `messages[..n-1]` through the template with the
//! generation prompt, then the partial turn appended RAW: the family's
//! opener, the replayed thought, and for a content continuation the
//! closer and the text. The tags come with the whitespace the template
//! writes around them (`crate::thought_tags`). An opener the template put into the generation
//! prompt itself (R1 distills end theirs with `<think>\n`) is cut off
//! first, so the block is opened exactly once. Nothing is re-tokenized
//! specially: the appended text is prompt like any other, and
//! `OutputPosture::resolve` reads the resulting prompt to learn whether
//! the model is inside the block, which is the same fact it reads for
//! every other request.
//!
//! **Default ON, llama.cpp's way.** Its server treats ANY trailing
//! assistant message as a continuation unless started with
//! `--no-prefill-assistant` (`tools/server/server-common.cpp:1046-1056`:
//! a body that does not set the field, on a server whose
//! `prefill_assistant` is true, with an assistant message last, gets
//! `AUTO`). Anthropic's API prefills a trailing assistant turn too.
//! That rule is [`ContinueFinalMessage::resolve`], and it is applied in
//! exactly ONE place -- `ChatCompletionRequest::render_prompt` -- which
//! `/v1/chat/completions`, `/v1/messages` and `/v1/responses` all render
//! through, so the three routes cannot hold three copies of the
//! default. The server flag is `--prefill-assistant` /
//! `--no-prefill-assistant`, llama.cpp's spelling, lowered to
//! [`PREFILL_ASSISTANT_ENV`].
//!
//! One deliberate difference from upstream: there, `false` parses to
//! the same thing as absence (`common/chat.cpp:567-581`), so a single
//! request cannot opt out of the server default. Here `false` is an
//! explicit "render it closed", because a client that spells the
//! opt-out meant it.
//!
//! **Refused by name, not approximated:** harmony and Inkling's
//! blocks have no marker pair to write a thought back between; a turn
//! carrying tool calls is refused the way llama.cpp refuses it.

use serde::Deserialize;

use crate::policy::parser::ReasoningFormat;
use crate::prompt_input::RenderedPrompt;
use crate::thought_tags::ThoughtTags;
use crate::{chat_template, invalid_request, unsupported_feature, ApiError, ChatMessage, ToolDef};

/// A continuation mode: `true`, `"reasoning_content"` or `"content"`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Continuation {
    Auto,
    Reasoning,
    Content,
}

/// The `continue_final_message` field in its three states.
///
/// `Unset` is the shape every route's lowering leaves it in when the
/// caller said nothing, and it is the ONLY state the server default
/// applies to; a route that wanted a different default would have to
/// spell a different variant, and there is none.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(crate) enum ContinueFinalMessage {
    /// The caller said nothing: llama.cpp's server default decides.
    #[default]
    Unset,
    /// `false`: render the trailing assistant message as a closed turn.
    Off,
    /// A mode the caller asked for by name.
    Mode(Continuation),
}

/// Env var `--prefill-assistant` / `--no-prefill-assistant` lowers to.
/// Unset is on, as upstream's `prefill_assistant = true`
/// (`common/common.h:642`).
pub(crate) const PREFILL_ASSISTANT_ENV: &str = "FRINK_PREFILL_ASSISTANT";

fn prefill_assistant_enabled() -> bool {
    prefill_assistant_from_env(std::env::var(PREFILL_ASSISTANT_ENV).ok().as_deref())
}

fn prefill_assistant_from_env(value: Option<&str>) -> bool {
    !matches!(
        value.map(|v| v.trim().to_ascii_lowercase()).as_deref(),
        Some("0") | Some("false") | Some("off") | Some("no")
    )
}

impl ContinueFinalMessage {
    /// llama.cpp's rule (`server-common.cpp:1046-1056`): an explicit
    /// mode stands; an explicit `false` renders the turn closed; a
    /// request that said nothing continues a trailing assistant
    /// message when the server's prefill is on, and otherwise does not.
    ///
    /// The `bool` says whether the mode was IMPLIED by the default, so
    /// a refusal downstream can tell the caller what to turn off.
    pub(crate) fn resolve(self, history: &[crate::ChatMessage]) -> Option<(Continuation, bool)> {
        self.resolve_with(prefill_assistant_enabled(), history)
    }

    fn resolve_with(
        self,
        prefill_assistant: bool,
        history: &[crate::ChatMessage],
    ) -> Option<(Continuation, bool)> {
        match self {
            ContinueFinalMessage::Mode(mode) => Some((mode, false)),
            ContinueFinalMessage::Off => None,
            ContinueFinalMessage::Unset => {
                let trailing_assistant = history.last().is_some_and(|m| m.role == "assistant");
                (prefill_assistant && trailing_assistant).then_some((Continuation::Auto, true))
            }
        }
    }
}

#[derive(Deserialize)]
#[serde(untagged)]
enum ContinueWire {
    Flag(bool),
    Mode(String),
}

/// The field's deserializer: absent and `null` are `Unset`, `false` is
/// `Off`, everything else is a named mode or a parse error.
pub(crate) fn deserialize<'de, D>(deserializer: D) -> Result<ContinueFinalMessage, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let Some(wire) = Option::<ContinueWire>::deserialize(deserializer)? else {
        return Ok(ContinueFinalMessage::Unset);
    };
    match wire {
        ContinueWire::Flag(false) => Ok(ContinueFinalMessage::Off),
        ContinueWire::Flag(true) => Ok(ContinueFinalMessage::Mode(Continuation::Auto)),
        ContinueWire::Mode(mode) => match mode.as_str() {
            "reasoning_content" => Ok(ContinueFinalMessage::Mode(Continuation::Reasoning)),
            "content" => Ok(ContinueFinalMessage::Mode(Continuation::Content)),
            other => Err(serde::de::Error::custom(format!(
                "continue_final_message must be true, false, \"reasoning_content\" or \
                 \"content\", not {other:?}"
            ))),
        },
    }
}

/// A refusal of a continuation nobody asked for by name, with the two
/// ways to make the request render the turn closed instead.
pub(crate) fn implied_by_default(error: ApiError) -> ApiError {
    let (status, mut body) = error;
    if let Some(message) = body.0["error"]["message"].as_str() {
        let message = format!(
            "{message} (This continuation was implied by the server default: a trailing \
             assistant message is continued, as llama.cpp's --prefill-assistant does. Send \
             `continue_final_message: false` to render it as a closed turn, or start the \
             server with --no-prefill-assistant.)"
        );
        body.0["error"]["message"] = serde_json::Value::String(message);
    }
    (status, body)
}

impl Continuation {
    /// llama.cpp's `auto` rule: a thought with nothing after it is
    /// continued as a thought; anything else continues the content.
    fn resolve(self, reasoning: &str, content: &str) -> Continuation {
        match self {
            Continuation::Auto if !reasoning.is_empty() && content.is_empty() => {
                Continuation::Reasoning
            }
            Continuation::Auto => Continuation::Content,
            explicit => explicit,
        }
    }
}

/// Render `messages` so the model continues the last one.
///
/// Every refusal is decided BEFORE the template runs, so a request that
/// cannot be continued costs no render. `format` is the served
/// checkpoint's reasoning family, the same value `OutputPosture` will
/// read the result with.
pub(crate) fn prompt_continuing_final_message(
    messages: &[ChatMessage],
    template: &chat_template::PromptTemplate,
    tools: &[ToolDef],
    extra: serde_json::Map<String, serde_json::Value>,
    format: Option<ReasoningFormat>,
    mode: Continuation,
) -> Result<RenderedPrompt, ApiError> {
    let Some((last, head)) = messages.split_last() else {
        return Err(invalid_request(
            "continue_final_message needs a message to continue",
            "messages",
        ));
    };
    if last.role != "assistant" {
        return Err(invalid_request(
            "continue_final_message: the last message must be an assistant message",
            "messages",
        ));
    }
    if head.last().is_some_and(|m| m.role == "assistant") {
        // llama.cpp's rule too: a template may fold two adjacent
        // assistant turns into one, and which of them is being
        // continued would then depend on the template.
        return Err(invalid_request(
            "continue_final_message: cannot have 2 or more assistant messages at the end of \
             the list",
            "messages",
        ));
    }
    if last
        .tool_calls
        .as_ref()
        .is_some_and(|calls| !calls.is_empty())
    {
        return Err(unsupported_feature(
            "continue_final_message: continuing an assistant message that contains tool calls \
             is not implemented",
        ));
    }

    let reasoning = last.reasoning_content.as_deref().unwrap_or("");
    let content = last
        .content
        .as_ref()
        .map(crate::MessageContent::as_continued_text)
        .unwrap_or_default();
    let mode = mode.resolve(reasoning, &content);

    // Whether the thought can be written back at all: a plain checkpoint
    // has no block and continues its content; a marker family writes the
    // block as its template does; a channel grammar cannot be given text to
    // continue by concatenation.
    if let Some(format) = format {
        if format.continuation_markers().is_none() {
            return Err(unsupported_feature(&format!(
                "continue_final_message is not implemented for the {} reasoning format: \
                 its chain of thought is a channel or block grammar, not a marker pair a replayed \
                 thought can be written between",
                format.as_str()
            )));
        }
    }
    let mut tags = format.and_then(|format| template.thought_tags(format));
    if tags.is_none() && !reasoning.is_empty() {
        return Err(unsupported_feature(
            "continue_final_message: the served model has no reasoning format, or its template \
             writes no thinking block, so a reasoning_content on the message to continue cannot \
             be rendered back into a prompt",
        ));
    }

    let rendered = crate::prompt_from_messages(head, template, tools, extra)?;
    let generation_at = rendered.generation_at();
    let mut prompt = rendered.into_text();
    if tags.is_some() {
        // Which tag the effort of this request has, the prompt says.
        let asked = format.map(|format| format.in_prompt(&prompt[generation_at..]));
        tags = asked.and_then(|format| template.thought_tags(format));
    }
    let lead = match mode {
        Continuation::Content if reasoning.is_empty() => {
            template.text_lead(&prompt[generation_at..])
        }
        _ => None,
    };
    let mut continued_at = prompt.len();
    if let Some(lead) = lead {
        prompt.truncate(generation_at);
        prompt.push_str(&lead);
        continued_at = prompt.len();
    } else if let Some(ThoughtTags { open, close, .. }) = &tags {
        // The template may already have written the block, opened or
        // opened and closed, in its generation prompt. Cut the
        // generation prompt at its first opener and write the block
        // once, here, with the thought inside -- what llama.cpp's
        // generator does (`chat-auto-parser-generator.cpp:49-54`:
        // `generation_prompt.find(reasoning.start)`). Only the
        // generation prompt is searched: an opener in a message is the
        // conversation's, and cutting there drops the rest of the turn.
        // The tags come with the template's whitespace.
        // Muse's generation prompt is the start of its opener.
        let tail = &prompt[generation_at..];
        let at = match open.starts_with(tail) {
            true => Some(0),
            false => tail.find(open.as_str()),
        };
        if let Some(at) = at {
            prompt.truncate(generation_at + at);
        }
        prompt.push_str(open);
        continued_at = prompt.len();
        prompt.push_str(reasoning);
        if mode == Continuation::Content {
            prompt.push_str(close);
        }
    }
    if mode == Continuation::Content {
        prompt.push_str(&content);
    }
    // The tail written in place of the template's generation prompt is
    // this request's generation prompt, as llama.cpp's is
    // (`chat-auto-parser-generator.cpp:45-62`): whether the block is
    // open is read off it, and nothing before it.
    Ok(RenderedPrompt::new(prompt, generation_at).with_continued(continued_at))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chat_template::PromptTemplate;
    use crate::output::OutputPosture;
    use crate::MessageContent;

    /// An R1-distill-shaped template: closes a replayed assistant turn,
    /// strips its thinking, and opens the block in the generation
    /// prompt -- the exact shape a naive trailing-assistant render gets
    /// wrong.
    const R1: &str = "{% for m in messages %}{% if m.role == 'user' %}<|User|>{{ m.content }}{% else %}<|Assistant|>{{ m.content }}<|end▁of▁sentence|>{% endif %}{% endfor %}{% if add_generation_prompt %}<|Assistant|><think>\n{% endif %}";

    /// ChatML with no notion of thinking.
    const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    fn template(source: &str) -> PromptTemplate {
        PromptTemplate::from_gguf_metadata(Some(source), Some("llama"), false, true, None, None)
    }

    fn msg(role: &str, content: &str, reasoning: Option<&str>) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: Some(MessageContent::Text(content.to_string())),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: reasoning.map(str::to_string),
        }
    }

    fn render(
        source: &str,
        messages: &[ChatMessage],
        format: Option<ReasoningFormat>,
        mode: Continuation,
    ) -> Result<RenderedPrompt, ApiError> {
        prompt_continuing_final_message(
            messages,
            &template(source),
            &[],
            serde_json::Map::new(),
            format,
            mode,
        )
    }

    fn parse(value: serde_json::Value) -> Result<ContinueFinalMessage, String> {
        #[derive(Deserialize)]
        struct Body {
            #[serde(default, deserialize_with = "deserialize")]
            continue_final_message: ContinueFinalMessage,
        }
        serde_json::from_value::<Body>(serde_json::json!({ "continue_final_message": value }))
            .map(|b| b.continue_final_message)
            .map_err(|e| e.to_string())
    }

    /// The user's case: a thought cut off by `max_tokens`, sent back.
    /// The block is opened ONCE -- the template's own `<think>\n` is
    /// gone -- and left open, so the parser reads the continuation as
    /// reasoning.
    #[test]
    fn a_cut_off_thought_is_continued_inside_an_open_block() {
        let prompt = render(
            R1,
            &[
                msg("user", "why", None),
                msg("assistant", "", Some("Let me think about")),
            ],
            Some(ReasoningFormat::Think),
            Continuation::Auto,
        )
        .expect("renders");
        assert_eq!(
            prompt.text(),
            "<|User|>why<|Assistant|><think>Let me think about",
            "the template's own opener must not be doubled"
        );
        // The parser the server will read the stream with is built off
        // this prompt: the continuation's first tokens are reasoning.
        let split =
            OutputPosture::resolve("DeepSeek-R1-Distill-Qwen-1.5B", prompt.generation_prompt())
                .reasoning_parser()
                .expect("R1 has a format")
                .parse_complete(" this.</think>Because.");
        assert_eq!(
            split.reasoning, "this.",
            "the parser must pick up inside the block"
        );
        assert_eq!(split.content, "Because.");
    }

    /// A finished thought with a cut-off answer: the block is closed and
    /// the answer text follows it, so the parser reads the rest as
    /// content.
    #[test]
    fn a_cut_off_answer_is_continued_after_a_closed_block() {
        let prompt = render(
            R1,
            &[
                msg("user", "why", None),
                msg("assistant", "Because", Some("thought")),
            ],
            Some(ReasoningFormat::Think),
            Continuation::Auto,
        )
        .expect("renders");
        assert_eq!(
            prompt.text(),
            "<|User|>why<|Assistant|><think>thought</think>Because"
        );
        let split =
            OutputPosture::resolve("DeepSeek-R1-Distill-Qwen-1.5B", prompt.generation_prompt())
                .reasoning_parser()
                .expect("R1 has a format")
                .parse_complete(" it is so.");
        assert_eq!(
            split.reasoning, "",
            "the block is closed; nothing is reasoning"
        );
        // The continuation's own leading space is the answer's: it
        // follows "Because", not a closer.
        assert_eq!(split.content, " it is so.");
    }

    /// #679: an opener in a USER message is the conversation's. The old
    /// cut searched the whole prompt, found the user's `<think>`, and
    /// truncated there, losing the rest of the user turn and the
    /// assistant header: `"<|im_start|>user\nWhat does <think></think>It
    /// is"`. Only the generation prompt is searched now
    /// (`chat-auto-parser-generator.cpp:49-54`).
    ///
    /// Sabotage: search `prompt` instead of `prompt[generation_at..]`
    /// for the cut; this goes red.
    #[test]
    fn an_opener_in_a_user_message_does_not_cut_the_prompt() {
        // Prints a replayed thought with no whitespace of its own.
        let thinking = CHATML.replace(
            "{{ m.content }}",
            "{% if m.reasoning_content %}<think>{{ m.reasoning_content }}</think>{% endif %}{{ m.content }}",
        );
        assert_ne!(thinking, CHATML);
        let prompt = render(
            &thinking,
            &[
                msg("user", "What does <think> do? Explain.", None),
                msg("assistant", "It is", None),
            ],
            Some(ReasoningFormat::Think),
            Continuation::Content,
        )
        .expect("renders");
        assert_eq!(
            prompt.text(),
            "<|im_start|>user\nWhat does <think> do? Explain.<|im_end|>\n\
             <|im_start|>assistant\n<think></think>It is"
        );
        // The block the continuation wrote is closed, so the rest is
        // answer, quoted tags and all.
        let split = OutputPosture::resolve("Qwen3-8B", prompt.generation_prompt())
            .reasoning_parser()
            .expect("qwen3 has a format")
            .parse_complete(" a tag, <think>, that opens a block.");
        assert_eq!(split.reasoning, "");
        assert_eq!(split.content, " a tag, <think>, that opens a block.");

        // A template that opens the block itself is cut at ITS opener,
        // with the user's left alone.
        let prompt = render(
            R1,
            &[
                msg("user", "What does <think> do?", None),
                msg("assistant", "", Some("Let me")),
            ],
            Some(ReasoningFormat::Think),
            Continuation::Auto,
        )
        .expect("renders");
        assert_eq!(
            prompt.text(),
            "<|User|>What does <think> do?<|Assistant|><think>Let me"
        );
        assert!(ReasoningFormat::Think.prompt_opens_reasoning(prompt.generation_prompt()));
    }

    /// The explicit modes override auto's rule.
    #[test]
    fn an_explicit_mode_wins_over_the_auto_rule() {
        let messages = [
            msg("user", "why", None),
            msg("assistant", "Because", Some("thought")),
        ];
        let reasoning = render(
            R1,
            &messages,
            Some(ReasoningFormat::Think),
            Continuation::Reasoning,
        )
        .expect("renders");
        assert_eq!(reasoning.text(), "<|User|>why<|Assistant|><think>thought");
        let content = render(
            R1,
            &[
                msg("user", "why", None),
                msg("assistant", "", Some("thought")),
            ],
            Some(ReasoningFormat::Think),
            Continuation::Content,
        )
        .expect("renders");
        assert_eq!(
            content.text(),
            "<|User|>why<|Assistant|><think>thought</think>"
        );
    }

    /// A model with no reasoning format continues its text and nothing
    /// else is written.
    #[test]
    fn a_plain_model_continues_its_content() {
        let prompt = render(
            CHATML,
            &[msg("user", "hi", None), msg("assistant", "Hello, I", None)],
            None,
            Continuation::Auto,
        )
        .expect("renders");
        assert_eq!(
            prompt.text(),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nHello, I"
        );
    }

    /// A thought for a model that cannot have written one is refused,
    /// not folded into the content.
    #[test]
    fn reasoning_for_a_model_with_no_format_is_refused() {
        let err = render(
            CHATML,
            &[
                msg("user", "hi", None),
                msg("assistant", "", Some("thought")),
            ],
            None,
            Continuation::Auto,
        )
        .expect_err("refused");
        assert_eq!(err.0, axum::http::StatusCode::NOT_IMPLEMENTED);
    }

    /// The template's whitespace changes neither where the block stands,
    /// which the budget and `reasoning_tokens` start from, nor the first
    /// characters of the reply.
    ///
    /// Sabotage: write the bare tags, or search the bare opener; the
    /// prompts go red.
    #[test]
    fn the_templates_whitespace_stays_out_of_the_reply_and_its_count() {
        use crate::policy::parser::PromptBlock;
        let qwen3 = include_str!("../tests/llama_renders/Qwen-Qwen3-0.6B.jinja");
        let think = ReasoningFormat::Think;
        let tokens = |block, text: &str| {
            let ids: Vec<usize> = (0..text.len()).collect();
            crate::reasoning_tokens::count(Some(think), block, &ids, |id| {
                text[id[0]..id[0] + 1].to_string()
            })
        };
        let prompt_of = |content: &str| {
            let turn = [
                msg("user", "2+2?", None),
                msg("assistant", content, Some("Hm")),
            ];
            render(qwen3, &turn, Some(think), Continuation::Auto).expect("renders")
        };

        // As a route reads it: the message and its reply as one.
        let reply = |prompt: &RenderedPrompt, new: &str| {
            let (before, continued) = prompt.reply_parts();
            let posture = OutputPosture::resolve("Qwen3-8B", before).continuing(continued, false);
            let parsed = crate::output::parse_output(new, &[], posture);
            (parsed.reasoning.unwrap_or_default(), parsed.content)
        };

        let answer = prompt_of("It is");
        assert!(answer
            .text()
            .ends_with("assistant\n<think>\nHm\n</think>\n\nIt is"));
        let block = think.prompt_block(answer.generation_prompt());
        assert_eq!(block, PromptBlock::Closed);
        assert_eq!(tokens(block, " 4."), Some(0));
        let split = reply(&answer, " 4.");
        assert_eq!(split, ("Hm".to_string(), "It is 4.".to_string()));

        let thought = prompt_of("");
        assert!(thought.text().ends_with("assistant\n<think>\nHm"));
        let block = think.prompt_block(thought.generation_prompt());
        assert_eq!(block, PromptBlock::Open);
        // " so", the newline and the closer's eight characters.
        assert_eq!(tokens(block, " so\n</think>\n\n4."), Some(12));
        let split = reply(&thought, " so\n</think>\n\n4.");
        assert_eq!(split, ("Hm so".to_string(), "4.".to_string()));
    }

    /// The generation prompt is cut at the opener as the template writes
    /// it before a thought, whitespace included. Where its own opener is
    /// another, nothing is cut and the block is opened twice; libllama
    /// wrote this prompt on the same template.
    ///
    /// Sabotage: search for the trimmed opener.
    #[test]
    fn the_cut_is_at_the_opener_with_its_whitespace() {
        let replayed = "{% if m.reasoning_content %}<think>\n{{ m.reasoning_content }}\n</think>\n\n{% endif %}{{ m.content }}";
        let source = CHATML.replace("{{ m.content }}", replayed).replace(
            "<|im_start|>assistant\n{% endif %}",
            "<|im_start|>assistant\n<think>{% endif %}",
        );
        let turn = [msg("user", "hi", None), msg("assistant", "", Some("Two"))];
        let prompt = render(
            &source,
            &turn,
            Some(ReasoningFormat::Think),
            Continuation::Auto,
        )
        .expect("renders");
        assert!(
            prompt.text().ends_with("assistant\n<think><think>\nTwo"),
            "{}",
            prompt.text()
        );
    }

    /// A text without a thought stands after the thought, not in it, and
    /// its reply is read as text (#964).
    ///
    /// Sabotage: leave `text_lead` out; Cohere's text lands in the open
    /// thought and DeepSeek V4 gets an opener.
    #[test]
    fn a_text_alone_is_continued_outside_the_thought() {
        let read = |source: &str, lead: &str| {
            let template = PromptTemplate::as_served(source, "<s>", "</s>", Default::default());
            let turn = [msg("user", "2+2?", None), msg("assistant", "It is", None)];
            let format = template.reasoning_format("served");
            let prompt = prompt_continuing_final_message(
                &turn,
                &template,
                &[],
                Default::default(),
                format,
                Continuation::Auto,
            )
            .expect("renders");
            assert!(
                prompt.text().ends_with(&format!("{lead}It is")),
                "{}",
                prompt.text()
            );
            let (before, continued) = prompt.reply_parts();
            let tools = template.tool_call_format("served");
            let posture =
                OutputPosture::resolve_full(format, tools, before).continuing(continued, false);
            let parsed = crate::output::parse_output(" 4.", &[], posture);
            assert_eq!(parsed.reasoning.unwrap_or_default(), "");
            assert_eq!(parsed.content, "It is 4.");
        };
        read(
            include_str!("../tests/llama_renders/Cohere2MoE.jinja"),
            "<|CHATBOT_TOKEN|><|START_THINKING|><|END_THINKING|><|START_TEXT|>",
        );
        read(
            include_str!("../tests/llama_renders/deepseek-ai-DeepSeek-V4.jinja"),
            "<｜Assistant｜></think>",
        );
        read(
            include_str!("../tests/llama_renders/Qwen-Qwen3-0.6B.jinja"),
            "assistant\n<think>\n\n</think>\n\n",
        );
    }

    /// The families that cannot be continued by concatenation say so.
    #[test]
    fn channel_grammars_are_refused_by_name() {
        let messages = [msg("user", "hi", None), msg("assistant", "x", Some("t"))];
        for format in [ReasoningFormat::GptOss, ReasoningFormat::Inkling] {
            let err =
                render(CHATML, &messages, Some(format), Continuation::Auto).expect_err("refused");
            assert_eq!(err.0, axum::http::StatusCode::NOT_IMPLEMENTED, "{format:?}");
        }
    }

    #[test]
    fn the_last_message_must_be_a_lone_assistant_turn_without_tool_calls() {
        let bad_role = render(CHATML, &[msg("user", "hi", None)], None, Continuation::Auto)
            .expect_err("refused");
        assert_eq!(bad_role.0, axum::http::StatusCode::BAD_REQUEST);
        let two = render(
            CHATML,
            &[
                msg("user", "hi", None),
                msg("assistant", "a", None),
                msg("assistant", "b", None),
            ],
            None,
            Continuation::Auto,
        )
        .expect_err("refused");
        assert_eq!(two.0, axum::http::StatusCode::BAD_REQUEST);
        let empty = render(CHATML, &[], None, Continuation::Auto).expect_err("refused");
        assert_eq!(empty.0, axum::http::StatusCode::BAD_REQUEST);
    }

    /// llama.cpp's value set plus an explicit off: `false` is `Off`,
    /// absence and `null` are `Unset`, an unknown mode is a parse error
    /// rather than a guess.
    #[test]
    fn the_wire_value_set_is_llama_cpps_plus_an_explicit_off() {
        assert_eq!(
            parse(serde_json::json!(true)).unwrap(),
            ContinueFinalMessage::Mode(Continuation::Auto)
        );
        assert_eq!(
            parse(serde_json::json!(false)).unwrap(),
            ContinueFinalMessage::Off
        );
        assert_eq!(
            parse(serde_json::json!(null)).unwrap(),
            ContinueFinalMessage::Unset
        );
        assert_eq!(
            parse(serde_json::json!("reasoning_content")).unwrap(),
            ContinueFinalMessage::Mode(Continuation::Reasoning)
        );
        assert_eq!(
            parse(serde_json::json!("content")).unwrap(),
            ContinueFinalMessage::Mode(Continuation::Content)
        );
        assert!(parse(serde_json::json!("auto")).is_err());
        assert!(parse(serde_json::json!(1)).is_err());
        assert_eq!(ContinueFinalMessage::default(), ContinueFinalMessage::Unset);
    }

    /// llama.cpp's server default (`server-common.cpp:1046-1056`): a
    /// request that said nothing continues a trailing assistant
    /// message, and only one, and only while the server's prefill is
    /// on. An explicit mode or `false` is never overridden.
    #[test]
    fn a_trailing_assistant_message_is_continued_by_default() {
        let trailing = [msg("user", "why", None), msg("assistant", "Because", None)];
        let no_trailing = [msg("user", "why", None)];
        assert_eq!(
            ContinueFinalMessage::Unset.resolve_with(true, &trailing),
            Some((Continuation::Auto, true)),
            "implied, and marked as implied"
        );
        assert_eq!(
            ContinueFinalMessage::Unset.resolve_with(true, &no_trailing),
            None
        );
        assert_eq!(
            ContinueFinalMessage::Unset.resolve_with(false, &trailing),
            None,
            "--no-prefill-assistant"
        );
        assert_eq!(
            ContinueFinalMessage::Off.resolve_with(true, &trailing),
            None,
            "false opts out of the default"
        );
        assert_eq!(
            ContinueFinalMessage::Mode(Continuation::Content).resolve_with(false, &trailing),
            Some((Continuation::Content, false)),
            "a named mode stands whatever the server flag says"
        );
        assert!(prefill_assistant_from_env(None), "unset is on, as upstream");
        assert!(prefill_assistant_from_env(Some("1")));
        assert!(!prefill_assistant_from_env(Some("0")));
        assert!(!prefill_assistant_from_env(Some("false")));
    }

    /// The refusal a caller gets for a continuation they never asked
    /// for names both ways out.
    #[test]
    fn an_implied_refusal_says_how_to_turn_the_default_off() {
        let (status, body) = implied_by_default(unsupported_feature("not for this family"));
        assert_eq!(status, axum::http::StatusCode::NOT_IMPLEMENTED);
        let message = body.0["error"]["message"].as_str().unwrap();
        assert!(message.starts_with("not for this family"));
        assert!(message.contains("continue_final_message: false"));
        assert!(message.contains("--no-prefill-assistant"));
    }
}
