//! What the model actually said: splitting generated text into
//! reasoning, answer, and tool calls.
//!
//! Two things were previously missing here and are not any more.
//!
//! **A reasoning model's chain of thought was part of its answer.** A
//! checkpoint trained to think inside `<think>` emitted the whole
//! block into `content`, so a client rendered several paragraphs of
//! deliberation as the reply. It now goes to `reasoning_content`,
//! which is where every client in the ecosystem already looks for it.
//!
//! **Only one tool-call format was understood, and only the first
//! call.** This server prompt-engineers the Hermes-style
//! `<tool_call>{…}</tool_call>` marker (see `tool_preamble`), and a
//! model trained on a *different* format frequently answers in its own
//! anyway -- correctly, in its own terms, and then went unrecognized.
//! Parsing now tries the format the served checkpoint's family
//! implies, then the one the preamble asked for, and returns every
//! call rather than the first.
//!
//! Both parsers live in `frink-edge`; this module is the request-shaped
//! layer over them -- which tools were offered, which format the served
//! model implies, and how to say the answer in OpenAI's response
//! shape.

use crate::policy::parser::reasoning::ReasoningDelta;
use crate::policy::parser::tool_call::ToolSchema;
use crate::policy::parser::{
    PromptBlock, ReasoningFormat, ReasoningParser, ToolCallFormat, ToolCallParser,
};

use crate::{ToolDef, ToolFunctionDef};

/// One recognized call, in the shape the wire wants: the arguments as
/// a JSON-encoded *string*, which is OpenAI's real convention even
/// though the model writes literal JSON.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ParsedToolCall {
    pub(crate) name: String,
    pub(crate) arguments: String,
    /// The id the model wrote it, which a replay of the call has to carry:
    /// Mistral's templates refuse any other.
    pub(crate) id: Option<String>,
}

/// Everything a response body needs from the generated text.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub(crate) struct ParsedOutput {
    /// The chain of thought, when the checkpoint emitted one.
    pub(crate) reasoning: Option<String>,
    /// What is left once the reasoning and the calls are taken out.
    pub(crate) content: String,
    pub(crate) calls: Vec<ParsedToolCall>,
}

/// The tools a request offered, in the form the parser types values
/// against.
pub(crate) fn tool_schemas(tools: &[ToolDef]) -> Vec<ToolSchema> {
    tools
        .iter()
        .map(|tool| {
            let ToolFunctionDef {
                name, parameters, ..
            } = &tool.function;
            match parameters {
                Some(schema) => ToolSchema::with_parameters(name.clone(), schema.clone()),
                None => ToolSchema::new(name.clone()),
            }
        })
        .collect()
}

/// How this request's output has to be read, resolved once.
///
/// Two facts, and they come from different places.
///
/// The *format* comes from the served checkpoint's name, which is all
/// there is to infer a family from -- frink does not carry a
/// per-checkpoint parser declaration. A name that implies nothing simply
/// gets no reasoning parser, which is the right answer for a model that
/// does not reason: an unconditional `<think>` splitter would silently
/// eat a literal `<think>` a non-reasoning model wrote in a code block.
///
/// Where the block stands when the model starts comes from the
/// template's generation prompt, the tail it appended after the last
/// message. Now that `chat_template_kwargs` reaches the template, a
/// template asked to think can open the reasoning block there -- and
/// then the model's first token is reasoning and no opening marker will
/// ever arrive -- or open and close it, and then nothing the model
/// writes is reasoning. Reading it off that tail
/// (`ReasoningFormat::prompt_block`) is the only way to know that is
/// not a guess about a family, and reading only the tail is what keeps
/// a `<think>` in a user message from counting as the template's.
#[derive(Debug, Clone)]
pub(crate) struct OutputPosture {
    reasoning: Option<ReasoningFormat>,
    block: PromptBlock,
    /// The request's `reasoning_format: "none"`: the thought stays in
    /// `content`, after this prefix ([`crate::reasoning_format`]).
    /// `None` splits it out, the default.
    verbatim: Option<String>,
    /// Inkling's `reasoning_format: "none"`: its block reader still
    /// runs, and keeps the thinking block in `content` with its markers
    /// (`crate::policy::parser::inkling`).
    keep_thinking: bool,
    /// Whether the request offers tools that `tool_choice` has not
    /// turned off. Only Inkling's reader asks: without them its grammar
    /// has no call rule ([`Self::calls`]).
    calls: bool,
    tools: ToolCallFormat,
    /// The request's `parallel_tool_calls: false`: at most one call
    /// comes back ([`Self::one_call`]).
    one_call: bool,
    /// The assistant message this reply goes on from.
    continued: Option<Continued>,
}

/// The part of a reply that the client wrote: what follows the thought's
/// opener in the prompt, or the template's generation prompt where the
/// model has no thought.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Continued {
    pub(crate) text: String,
    /// The request's `echo`: a stream sends this part too.
    pub(crate) echo: bool,
}

impl OutputPosture {
    /// The posture for a name alone: what the live routes did before the
    /// template's evidence joined the decision. Tests that pin a family
    /// by name use it; every route goes through `ChatCompletionRequest::posture_for`.
    #[cfg(test)]
    pub(crate) fn resolve(model_name: &str, generation_prompt: &str) -> Self {
        Self::resolve_with(
            ReasoningFormat::infer(model_name),
            model_name,
            generation_prompt,
        )
    }

    /// The posture with the reasoning format decided elsewhere and the
    /// tool-call format taken from the NAME. Tests only: every route
    /// resolves through `ChatCompletionRequest::posture_for`, which
    /// reads the template, because a served name comes from `--alias`.
    #[cfg(test)]
    pub(crate) fn resolve_with(
        reasoning: Option<ReasoningFormat>,
        model_name: &str,
        generation_prompt: &str,
    ) -> Self {
        Self::resolve_full(
            reasoning,
            ToolCallFormat::infer(model_name),
            generation_prompt,
        )
    }

    /// The posture with BOTH formats decided elsewhere
    /// (`PromptTemplate::reasoning_format` and
    /// `PromptTemplate::tool_call_format`, each of which also reads the
    /// template). The serving path takes this one: a served name comes
    /// from `--alias` and cannot be trusted to name the family.
    pub(crate) fn resolve_full(
        reasoning: Option<ReasoningFormat>,
        tools: ToolCallFormat,
        generation_prompt: &str,
    ) -> Self {
        let reasoning = reasoning.map(|format| format.in_prompt(generation_prompt));
        OutputPosture {
            reasoning,
            block: reasoning
                .map(|f| f.prompt_block(generation_prompt))
                .unwrap_or(PromptBlock::Absent),
            verbatim: None,
            keep_thinking: false,
            calls: true,
            tools,
            one_call: false,
            continued: None,
        }
    }

    /// Whether this request's tools are live (`tools` non-empty and
    /// `tool_choice` not `none`). Inkling's grammar reads a call block
    /// only then, and ends the reply at one otherwise
    /// (`common/parsers/inkling.cpp`, `use_tools`).
    pub(crate) fn calls(mut self, active: bool) -> Self {
        self.calls = active;
        self
    }

    /// `reasoning_format: "none"` for the request whose template
    /// appended `generation_prompt`: no split, and `content` opens with
    /// that tail's own block, as llama.cpp's does
    /// ([`crate::reasoning_format::verbatim_prefix`]). A model with no
    /// reasoning format has nothing to leave in place.
    pub(crate) fn verbatim_reasoning(mut self, generation_prompt: &str) -> Self {
        if self.reasoning == Some(ReasoningFormat::Inkling) {
            // Its blocks still have to be read: upstream keeps the
            // thinking block in `content` and drops every header.
            self.keep_thinking = true;
        } else if self.reasoning.is_some() {
            let prefix =
                crate::reasoning_format::verbatim_prefix(self.reasoning, generation_prompt);
            // Upstream's Muse parser never returns the turn's opener.
            let prefix = prefix
                .strip_prefix(crate::policy::parser::muse::PROMPT)
                .unwrap_or(&prefix);
            self.verbatim = Some(prefix.to_string());
        }
        self
    }

    /// `parallel_tool_calls: false`. The caller asked for at most one
    /// call, so the first is returned and any after it are dropped, on
    /// the whole-answer parse and on the stream alike. The default,
    /// `true`, returns every call the model made.
    pub(crate) fn one_call(mut self, one: bool) -> Self {
        self.one_call = one;
        self
    }

    /// A reply that goes on from `text`, which the prompt ends with. The
    /// posture is otherwise that of the prompt before it.
    pub(crate) fn continuing(mut self, text: Option<&str>, echo: bool) -> Self {
        self.continued = text.map(|text| Continued {
            text: text.to_string(),
            echo,
        });
        self
    }

    pub(crate) fn continued(&self) -> Option<&Continued> {
        self.continued.as_ref()
    }

    /// Whether at most one call may come back.
    #[cfg(test)]
    pub(crate) fn is_one_call(&self) -> bool {
        self.one_call
    }

    /// The posture for text with no prompt behind it: a checkpoint's own
    /// output read on its own terms.
    #[cfg(test)]
    pub(crate) fn for_model(model_name: &str) -> Self {
        Self::resolve(model_name, "")
    }

    /// A parser positioned where this request's prompt left the model.
    pub(crate) fn reasoning_parser(&self) -> Option<ReasoningReader> {
        if let (Some(format @ ReasoningFormat::Ministral3), Some("")) =
            (self.reasoning, self.verbatim.as_deref())
        {
            return Some(ReasoningReader::Split(Box::new(
                ReasoningParser::answer_only(format),
            )));
        }
        if let (
            Some(
                format @ (ReasoningFormat::Olala
                | ReasoningFormat::Cohere2
                | ReasoningFormat::CommandR7b),
            ),
            Some(prefix),
        ) = (self.reasoning, &self.verbatim)
        {
            return Some(ReasoningReader::Split(Box::new(
                ReasoningParser::with_block(format, self.block, true)
                    .with_thought_kept(prefix.clone()),
            )));
        }
        // Upstream takes a Muse reply apart where it writes a grammar for it.
        if let (Some(format @ ReasoningFormat::MuseGlimmer), Some(_), true) =
            (self.reasoning, &self.verbatim, self.calls)
        {
            return Some(ReasoningReader::Split(Box::new(
                ReasoningParser::with_block(format, self.block, true)
                    .with_thought_kept(String::new()),
            )));
        }
        if let Some(prefix) = &self.verbatim {
            return Some(ReasoningReader::Verbatim(prefix.clone()));
        }
        self.reasoning.map(|format| {
            ReasoningReader::Split(Box::new(
                ReasoningParser::with_block(format, self.block, true)
                    .with_inkling_request(self.keep_thinking, self.calls)
                    .with_cut_opener_as_text(self.tools == ToolCallFormat::Lfm2),
            ))
        })
    }

    /// See [`ToolCallFormat::heads_text`].
    pub(crate) fn heads_text(&self) -> bool {
        self.tools.heads_text()
    }

    pub(crate) fn tool_call_parser(&self, tools: &[ToolDef]) -> ToolCallParser {
        ToolCallParser::new(self.tools, tool_schemas(tools)).one_call(self.one_call)
    }
}

/// How a request's output is read for reasoning: split by the family's
/// parser, or left in `content` behind the prefix llama.cpp's
/// `reasoning_format: "none"` keeps there. One type, so the stream and
/// the whole-answer parse cannot read a request two ways.
#[derive(Debug)]
pub(crate) enum ReasoningReader {
    Split(Box<ReasoningParser>),
    /// The prefix not yet sent; empty once it has gone out.
    Verbatim(String),
}

impl ReasoningReader {
    /// One increment of model output.
    pub(crate) fn push(&mut self, chunk: &str) -> ReasoningDelta {
        match self {
            ReasoningReader::Split(parser) => parser.push(chunk),
            ReasoningReader::Verbatim(prefix) => ReasoningDelta {
                reasoning: String::new(),
                content: std::mem::take(prefix) + chunk,
            },
        }
    }

    /// Whatever is still held when the stream ends.
    pub(crate) fn flush(&mut self) -> ReasoningDelta {
        match self {
            ReasoningReader::Split(parser) => parser.flush(),
            ReasoningReader::Verbatim(prefix) => ReasoningDelta {
                reasoning: String::new(),
                content: std::mem::take(prefix),
            },
        }
    }

    /// A complete response, read the way the stream reads it.
    pub(crate) fn parse_complete(&self, text: &str) -> ReasoningDelta {
        match self {
            ReasoningReader::Split(parser) => parser.parse_complete(text),
            ReasoningReader::Verbatim(prefix) => ReasoningDelta {
                reasoning: String::new(),
                content: format!("{prefix}{text}"),
            },
        }
    }
}

/// Split generated text. A reply that continues a message is read with
/// what it continues and is the whole message, as llama.cpp's is.
pub(crate) fn parse_output(text: &str, tools: &[ToolDef], posture: OutputPosture) -> ParsedOutput {
    let text = match &posture.continued {
        Some(continued) => std::borrow::Cow::Owned(format!("{}{text}", continued.text)),
        None => std::borrow::Cow::Borrowed(text),
    };
    let (reasoning, remainder) = split_reasoning(&text, &posture);
    let (content, mut calls) = extract_tool_calls(&remainder, tools, &posture);
    if posture.one_call {
        calls.truncate(1);
    }
    ParsedOutput {
        reasoning,
        content,
        calls,
    }
}

/// Cut the chain of thought off the front of the answer.
fn split_reasoning(text: &str, posture: &OutputPosture) -> (Option<String>, String) {
    let Some(parser) = posture.reasoning_parser() else {
        return (None, text.to_string());
    };
    let split = parser.parse_complete(text);
    if split.reasoning.is_empty() {
        return (None, split.content);
    }
    (Some(split.reasoning), split.content)
}

/// Find every tool call in `text`.
///
/// Two formats are tried, in this order and for this reason: the one
/// the served model's family emits natively, then the Hermes-style one
/// the preamble asked for. A model that ignores the preamble and
/// answers in its own format is the common case worth getting right,
/// and a model that follows the preamble is caught by the fallback --
/// so both work, and neither has to be configured.
fn extract_tool_calls(
    text: &str,
    tools: &[ToolDef],
    posture: &OutputPosture,
) -> (String, Vec<ParsedToolCall>) {
    let native = posture.tools;
    // The marker list is a shortcut, not the whole test: Llama 3 calls a
    // custom tool with a bare `{"name": …, "parameters": {…}}`.
    let bare_llama_call = native == ToolCallFormat::Llama3 && text.contains('{');
    // These readers decide what is text, call or no call. Two of them name
    // the tool in a channel's header.
    let channels = matches!(
        native,
        ToolCallFormat::MuseGlimmer
            | ToolCallFormat::GptOss
            | ToolCallFormat::Gemma4
            | ToolCallFormat::JsonList(_)
            | ToolCallFormat::MiniCpm5
            | ToolCallFormat::MiniMax
            | ToolCallFormat::SeedOss
            | ToolCallFormat::K2Horizon
            | ToolCallFormat::DeepSeekV32
            | ToolCallFormat::DeepSeekV4
            | ToolCallFormat::Glm47
            | ToolCallFormat::Ling3
            | ToolCallFormat::Qwen3Coder
    );
    if native.heads_text() {
        // Text has a head to take off, whatever was offered.
    } else if tools.is_empty()
        || !(bare_llama_call || channels || ToolCallParser::text_may_contain_call(text))
    {
        return (text.to_string(), Vec::new());
    }
    let schemas = tool_schemas(tools);
    let mut formats = vec![native];
    // Such a family's template reads the tools itself, so no preamble
    // asked for the Hermes marker, and upstream's grammar has no such
    // rule.
    if native != ToolCallFormat::Qwen25 && !native.reads_whole_reply() {
        formats.push(ToolCallFormat::Qwen25);
    }
    let parsers: Vec<_> = formats
        .into_iter()
        .map(|format| ToolCallParser::new(format, schemas.clone()))
        .collect();
    for parser in &parsers {
        let (content, calls) = parser.parse_complete(text);
        if !calls.is_empty() || native.reads_whole_reply() {
            // Upstream keeps such a family's text as written.
            let content = if native.reads_whole_reply() {
                content
            } else {
                content.trim().to_string()
            };
            return (
                content,
                calls
                    .into_iter()
                    .map(|call| ParsedToolCall {
                        name: call.name,
                        arguments: call.arguments,
                        id: call.id,
                    })
                    .collect(),
            );
        }
    }
    if channels {
        let (content, calls) = parsers[0].parse_complete(text);
        debug_assert!(calls.is_empty());
        return (content.trim().to_string(), Vec::new());
    }
    // Cut off before the tool was named: no call, and its opener is not
    // the answer.
    if let Some(at) = parsers.iter().find_map(|parser| parser.cut_opener(text)) {
        return (text[..at].trim().to_string(), Vec::new());
    }
    (text.to_string(), Vec::new())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn tools() -> Vec<ToolDef> {
        vec![ToolDef {
            kind: "function".to_string(),
            function: ToolFunctionDef {
                name: "get_weather".to_string(),
                description: None,
                parameters: Some(json!({
                    "type": "object",
                    "properties": {"city": {"type": "string"}}
                })),
            },
        }]
    }

    fn inkling(generation_prompt: &str) -> OutputPosture {
        OutputPosture::resolve_full(
            Some(ReasoningFormat::Inkling),
            ToolCallFormat::Inkling,
            generation_prompt,
        )
    }

    /// Inkling through the whole response path: thinking, text and a
    /// call, Inkling 1's header written by the prompt, `reasoning_format:
    /// "none"`, and a request whose tools are off.
    ///
    /// Sabotage: pass `.with_inkling_request(false, true)` in
    /// `reasoning_parser`, ignoring the request; red.
    #[test]
    fn inkling_output_reads_as_llama_cpp_reads_it() {
        let turn = "<|message_model|><|content_thinking|>need weather<|end_message|>\
                    <|message_model|><|content_text|>On it.<|end_message|>\
                    <|message_model|>get_weather<|content_invoke_tool_json|>\
                    {\"name\":\"get_weather\",\"args\":{\"city\": \"Rome\"}}<|end_message|>";
        let parsed = parse_output(turn, &tools(), inkling(""));
        assert_eq!(parsed.reasoning.as_deref(), Some("need weather"));
        assert_eq!(parsed.content, "On it.");
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "get_weather");
        assert_eq!(parsed.calls[0].arguments, r#"{"city": "Rome"}"#);

        // Inkling 1: the generation prompt wrote the first header.
        let parsed = parse_output(
            &turn["<|message_model|>".len()..],
            &tools(),
            inkling("<|message_user|><|content_text|>Hi<|end_message|><|message_model|>"),
        );
        assert_eq!(parsed.reasoning.as_deref(), Some("need weather"));
        assert_eq!(parsed.calls.len(), 1);

        // `reasoning_format: "none"` keeps the block, not the headers.
        let parsed = parse_output(turn, &tools(), inkling("").verbatim_reasoning(""));
        assert_eq!(parsed.reasoning, None);
        assert_eq!(
            parsed.content,
            "<|content_thinking|>need weather<|end_message|>On it."
        );
        assert_eq!(parsed.calls.len(), 1);

        // Tools off: the call block ends the reply.
        let parsed = parse_output(turn, &[], inkling("").calls(false));
        assert_eq!(parsed.content, "On it.");
        assert!(parsed.calls.is_empty());
    }

    /// The format the preamble asks for, from a model that has no
    /// format of its own.
    #[test]
    fn the_prompt_engineered_marker_is_still_understood() {
        let parsed = parse_output(
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}</tool_call>",
            &tools(),
            OutputPosture::for_model("some-random-7b"),
        );
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "get_weather");
        assert_eq!(parsed.calls[0].arguments, r#"{"city":"Rome"}"#);
    }

    /// A model answering in its own native format used to go
    /// unrecognized and be returned as prose.
    #[test]
    fn a_models_own_format_is_understood_too() {
        let parsed = parse_output(
            "<tool_call><function=get_weather><parameter=city>\nRome\n</parameter>\
             </function></tool_call>",
            &tools(),
            OutputPosture::for_model("Qwen3-Coder-30B"),
        );
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].name, "get_weather");
        assert_eq!(parsed.calls[0].arguments, r#"{"city":"Rome"}"#);
    }

    /// Llama 3.2 answers a custom tool with bare JSON and no
    /// `<|python_tag|>`, so no marker is present. It used to be returned
    /// to the client as prose.
    #[test]
    fn a_bare_llama_call_without_python_tag_is_a_call() {
        let parsed = parse_output(
            "{\"name\": \"get_weather\", \"parameters\": {\"city\": \"Rome\"}}",
            &tools(),
            OutputPosture::for_model("llama-3.2-3b-instruct"),
        );
        assert_eq!(parsed.calls.len(), 1, "{:?}", parsed.content);
        assert_eq!(parsed.calls[0].name, "get_weather");
        assert_eq!(parsed.calls[0].arguments, r#"{"city":"Rome"}"#);
        assert!(parsed.content.is_empty());

        // JSON that names no offered tool is still an answer.
        let parsed = parse_output(
            "{\"answer\": 42}",
            &tools(),
            OutputPosture::for_model("llama-3.2-3b-instruct"),
        );
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.content, "{\"answer\": 42}");
    }

    /// ... and a model whose family implies one format but which
    /// followed the preamble instead is still caught.
    #[test]
    fn a_native_family_that_followed_the_preamble_still_works() {
        let parsed = parse_output(
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}</tool_call>",
            &tools(),
            OutputPosture::for_model("Qwen3-Coder-30B"),
        );
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].arguments, r#"{"city":"Oslo"}"#);
    }

    /// A family whose template opens the reasoning block in the prompt
    /// emits its close and then its call, and both are recognized.
    #[test]
    fn a_family_that_always_thinks_first_still_has_its_call_found() {
        let parsed = parse_output(
            "I need the weather.</think>\
             <minimax:tool_call><invoke name=\"get_weather\">\
             <parameter name=\"city\">Rome</parameter></invoke></minimax:tool_call>",
            &tools(),
            OutputPosture::resolve("MiniMax-M2", "]~b]ai\n<think>\n"),
        );
        assert_eq!(parsed.reasoning.as_deref(), Some("I need the weather."));
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].arguments, r#"{"city":"Rome"}"#);
    }

    /// More than one call in a response is more than one call, not the
    /// first one.
    #[test]
    fn every_call_is_returned_not_just_the_first() {
        let parsed = parse_output(
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}</tool_call>\n\
             <tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}</tool_call>",
            &tools(),
            OutputPosture::for_model("qwen2.5-7b"),
        );
        assert_eq!(parsed.calls.len(), 2);
        assert_eq!(parsed.calls[1].arguments, r#"{"city":"Oslo"}"#);
    }

    /// `parallel_tool_calls: false` returns the first call and only the
    /// first, from the same text that returns both by default.
    #[test]
    fn one_call_returns_the_first_call_only() {
        let parsed = parse_output(
            "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}</tool_call>\n\
             <tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Oslo\"}}</tool_call>",
            &tools(),
            OutputPosture::for_model("qwen2.5-7b").one_call(true),
        );
        assert_eq!(parsed.calls.len(), 1);
        assert_eq!(parsed.calls[0].arguments, r#"{"city":"Rome"}"#);
    }

    #[test]
    fn a_plain_answer_with_tools_offered_stays_a_plain_answer() {
        let parsed = parse_output(
            "The weather is fine.",
            &tools(),
            OutputPosture::for_model("qwen2.5-7b"),
        );
        assert!(parsed.calls.is_empty());
        assert_eq!(parsed.content, "The weather is fine.");
        assert_eq!(parsed.reasoning, None);
    }

    /// A reasoning model's deliberation used to be returned as the
    /// answer.
    #[test]
    fn a_reasoning_block_leaves_the_answer() {
        let parsed = parse_output(
            "<think>The user wants weather. I should just say it.</think>It is sunny.",
            &[],
            OutputPosture::for_model("Qwen3-8B"),
        );
        assert_eq!(
            parsed.reasoning.as_deref(),
            Some("The user wants weather. I should just say it.")
        );
        assert_eq!(parsed.content, "It is sunny.");
    }

    /// A model with no reasoning format must not have one applied: a
    /// literal `<think>` in a code block is then just text.
    #[test]
    fn a_non_reasoning_model_keeps_its_markers_as_text() {
        let parsed = parse_output(
            "Use the tag <think> like this.",
            &[],
            OutputPosture::for_model("llama-3.1-8b-instruct"),
        );
        assert_eq!(parsed.reasoning, None);
        assert_eq!(parsed.content, "Use the tag <think> like this.");
    }

    /// Both at once: a reasoning model that thinks and then calls a
    /// tool.
    #[test]
    fn reasoning_and_a_call_are_separated_from_each_other() {
        let parsed = parse_output(
            "<think>I need the weather.</think>\
             <tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Rome\"}}</tool_call>",
            &tools(),
            OutputPosture::for_model("Qwen3-8B"),
        );
        assert_eq!(parsed.reasoning.as_deref(), Some("I need the weather."));
        assert_eq!(parsed.calls.len(), 1);
        assert!(parsed.content.is_empty(), "{:?}", parsed.content);
    }

    #[test]
    fn a_tool_the_request_never_offered_is_not_returned() {
        let parsed = parse_output(
            "<tool_call>{\"name\": \"rm_rf\", \"arguments\": {}}</tool_call>",
            &tools(),
            OutputPosture::for_model("qwen2.5-7b"),
        );
        assert!(parsed.calls.is_empty());
    }

    #[test]
    fn schemas_carry_the_declared_parameter_types() {
        let schemas = tool_schemas(&tools());
        assert_eq!(schemas.len(), 1);
        assert_eq!(schemas[0].name, "get_weather");
        assert!(schemas[0].parameters.is_some());
    }
}
