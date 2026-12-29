//! The served checkpoint's own chat template, evaluated.
//!
//! # What this replaced
//!
//! This module used to *sniff* `tokenizer.chat_template` for literal
//! markers -- `<|im_start|>`, `<|start_header_id|>`, `<start_of_turn>`
//! -- and pick one of six hand-written renderers. That was a disclosed
//! scope decision when there was no Jinja evaluator in the workspace.
//! There is one now (`frink_models::chat_template`, which compiles the
//! checkpoint's real template with minijinja), and it had no caller, so
//! the server was still serving Mistral-Instruct `user: hi` because
//! `[INST] … [/INST]` matches none of those markers. The sniffer's three
//! silent failure modes are written up in that module's doc comment; all
//! three are gone here by construction, because the template is now
//! evaluated rather than recognised.
//!
//! # What this adds on top of it
//!
//! Three things the evaluator deliberately leaves to its caller:
//!
//! 1. **Message shape.** [`PromptTemplate::render`] converts the
//!    server's `ChatMessage` into the OpenAI-shaped JSON a real template
//!    reads (`message.role`, `message.content`, `message.tool_calls`,
//!    `message.tool_call_id`, and a replayed chain of thought under all
//!    three spellings families use for it).
//! 2. **Who describes the tools.** A template that really consumes
//!    `tools` -- established by rendering with and without one, not by
//!    looking for the word -- gets them as structured JSON and owns the
//!    whole tool grammar. A template that does not gets the text
//!    preamble this server has always used (`tool_preamble` in
//!    `chat_prompt.rs`), and replayed calls are folded back into `content` as
//!    the same `<tool_call>{…}</tool_call>` marker text the preamble
//!    asks for -- so a conversation looks consistent to the model on
//!    every turn regardless of which half of that split it lands in.
//! 3. **The effort levels.** Probed once at load
//!    ([`crate::policy::effort::probe_effort_profile`], llama.cpp's
//!    `reasoning_effort_levels` rule) rather than per request, because
//!    it costs a handful of renders and never changes for a checkpoint.
//!    They decide what `/v1/models` advertises; a request's effort is
//!    rendered as sent.
//! 4. **The end-of-turn marker.** Derived by rendering a conversation
//!    whose assistant turn is closed and diffing it against one that is
//!    not ([`crate::policy::turn::probe_end_of_turn`]). Gemma IT ends a
//!    turn with `<end_of_turn>` and Yi-1.5 with `<|im_end|>`, neither of
//!    which is that checkpoint's EOS, so both need the string in their
//!    stop set or the model talks past the end of its own answer.
//!
//! All four probes run once, at load, which is what lets them be renders
//! rather than guesses.
//!
//! # Nothing here matches template source any more
//!
//! The last substring check was the end-of-turn marker, which had an arm
//! per family -- `<start_of_turn>`, `<|im_end|>`, `<|turn>` -- and so
//! reported nothing for a family nobody had yet written an arm for. It
//! is now derived from the render like the other three, which is both
//! the same mechanism and the same reason: what a template PRINTS is the
//! question, and its source is a proxy that answers a different one.

use std::sync::Arc;

#[cfg(test)]
use crate::policy::effort::EffortProfile;
use crate::policy::effort::{
    derive_think_gears, probe_effort_profile, probe_thinking_profile, thinking_state_kwargs,
    Effort, ThinkGears,
};
use crate::policy::turn::probe_end_of_turn;
use frink_models::chat_template::reshape::{Family, Reshape};
use frink_models::chat_template::{
    BuiltinTemplate, ChatTemplate as JinjaTemplate, RenderOptions, TemplateError,
};
use serde_json::{json, Map, Value};

use crate::thought_tags::ThoughtTags;
use crate::{ChatMessage, ToolDef};

/// Everything the server needs to turn a conversation into a prompt.
///
/// Cheap to clone: every `*Loaded` struct carries one and hands it to
/// each request.
#[derive(Clone)]
pub(crate) struct PromptTemplate {
    inner: Arc<Inner>,
}

struct Inner {
    template: JinjaTemplate,
    end_of_turn: Option<String>,
    bos_token: Option<String>,
    eos_token: Option<String>,
    thinking: crate::policy::effort::ThinkingProfile,
    handles_tools: bool,
    /// The reasoning format the template itself shows. Learned at load,
    /// like the gears, because the served NAME is not a family:
    /// Bonsai-2-27B's `general.name` is `Hf`, every Qwen3.5 export's is
    /// `Original`, and `--alias` can make it anything.
    implied_reasoning: Option<crate::policy::parser::ReasoningFormat>,
    /// A Qwen3-Coder template without `<think>`: the model has no
    /// thoughts, so the name is not asked either.
    never_thinks: bool,
    /// How the template writes a `<think>` block ([`ThoughtTags`]).
    think_tags: Option<ThoughtTags>,
    /// An empty thought between this template's own tags, whatever they
    /// are ([`crate::thought_tags::empty_thought`]).
    empty_thought: Option<(String, String)>,
    default_kwargs: Map<String, Value>,
    implied_tools: Option<crate::policy::parser::ToolCallFormat>,
    /// The grammar rule this template's calls have under `tool_choice:
    /// "auto"`, if this server has it.
    auto_calls: Option<crate::tool_grammar::auto::AutoCalls>,
    /// Whether llama.cpp calls the template thinking-capable, which is
    /// `enable_thinking`'s value in every render unless the request or a
    /// flag sets it ([`JinjaTemplate::supports_thinking`]). Probed once,
    /// at load, as llama-server does.
    supports_thinking: bool,
    /// What llama.cpp does to a conversation before rendering it with
    /// this template ([`Reshape`]).
    reshape: Reshape,
}

impl std::fmt::Debug for PromptTemplate {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "PromptTemplate({})", self.inner.template.describe())
    }
}

/// What `--chat-template` and `--chat-template-file` lower to: the
/// template's text.
pub(crate) const TEMPLATE_ENV: &str = "FRINK_CHAT_TEMPLATE";
/// What `--chat-template-kwargs`, `-rea` and `--reasoning-effort` lower
/// to: their merged JSON object.
pub(crate) const TEMPLATE_KWARGS_ENV: &str = "FRINK_CHAT_TEMPLATE_KWARGS";

impl PromptTemplate {
    /// The template a GGUF is served with: the operator's, or whatever
    /// `tokenizer.chat_template` holds, or a builtin when the checkpoint
    /// ships none at all (llama.cpp `--jinja` defaults to ChatML the same
    /// way).
    ///
    /// These three constructors are the only ones outside tests, so a
    /// load path cannot miss the flags.
    pub(crate) fn for_gguf(
        file: &frink_gguf::ShardedGguf,
        arch: Option<&str>,
        byte_tokenizer: bool,
    ) -> anyhow::Result<Self> {
        Self::served(
            JinjaTemplate::from_gguf_metadata(
                file.metadata_str("tokenizer.chat_template"),
                arch,
                byte_tokenizer,
                JinjaTemplate::vocab_has_chatml(file),
            ),
            file.token_text("tokenizer.ggml.bos_token_id"),
            file.token_text("tokenizer.ggml.eos_token_id"),
        )
    }

    /// For checkpoints that carry their template outside GGUF metadata:
    /// Kimi K3 keeps it as a top-level string in `tokenizer_config.json`,
    /// the real HuggingFace convention. No vocabulary here: this path
    /// always carries its own template, so the ChatML fallback is
    /// unreachable.
    pub(crate) fn for_tokenizer_config(source: Option<&str>) -> anyhow::Result<Self> {
        Self::served(
            JinjaTemplate::from_gguf_metadata(source, None, false, false),
            None,
            None,
        )
    }

    /// Role-labeled lines, no special tokens: the synthetic-weights demo
    /// path, where there is no real vocabulary for markers to live in.
    pub(crate) fn for_synthetic_weights() -> anyhow::Result<Self> {
        Self::served(JinjaTemplate::builtin(BuiltinTemplate::Plain), None, None)
    }

    fn served(
        native: JinjaTemplate,
        bos_token: Option<String>,
        eos_token: Option<String>,
    ) -> anyhow::Result<Self> {
        let flags = operator_flags()?;
        Ok(Self::build(
            flags.template.unwrap_or(native),
            bos_token,
            eos_token,
            flags.kwargs,
        ))
    }

    #[cfg(test)]
    pub(crate) fn from_gguf_metadata(
        source: Option<&str>,
        arch: Option<&str>,
        byte_tokenizer: bool,
        chatml_tokens_present: bool,
        bos_token: Option<String>,
        eos_token: Option<String>,
    ) -> Self {
        Self::build(
            JinjaTemplate::from_gguf_metadata(source, arch, byte_tokenizer, chatml_tokens_present),
            bos_token,
            eos_token,
            Map::new(),
        )
    }

    /// A template from text, as `for_tokenizer_config` has one, with the
    /// special tokens a test needs.
    #[cfg(test)]
    pub(crate) fn from_source(
        source: Option<&str>,
        bos_token: Option<String>,
        eos_token: Option<String>,
    ) -> Self {
        Self::build(
            JinjaTemplate::from_gguf_metadata(source, None, false, false),
            bos_token,
            eos_token,
            Map::new(),
        )
    }

    #[cfg(test)]
    pub(crate) fn plain() -> Self {
        Self::build(
            JinjaTemplate::builtin(BuiltinTemplate::Plain),
            None,
            None,
            Map::new(),
        )
    }

    /// A template with these server-wide kwargs, as flags would set them.
    #[cfg(test)]
    pub(crate) fn with_default_kwargs(source: &str, default_kwargs: Map<String, Value>) -> Self {
        let template = JinjaTemplate::from_gguf_metadata(Some(source), None, false, true);
        Self::build(template, None, None, default_kwargs)
    }

    /// A GGUF's template with its tokens and the server-wide kwargs, as
    /// [`Self::for_gguf`] builds it, without reading the environment.
    #[cfg(test)]
    pub(crate) fn as_served(
        source: &str,
        bos_token: &str,
        eos_token: &str,
        default_kwargs: Map<String, Value>,
    ) -> Self {
        Self::build(
            JinjaTemplate::from_gguf_metadata(Some(source), None, false, false),
            Some(bos_token.to_string()),
            Some(eos_token.to_string()),
            default_kwargs,
        )
    }

    fn build(
        template: JinjaTemplate,
        bos_token: Option<String>,
        eos_token: Option<String>,
        default_kwargs: Map<String, Value>,
    ) -> Self {
        let (bos, eos) = (bos_token.as_deref(), eos_token.as_deref());
        // First, because the probes below render as a request would, and
        // a request's render carries its answer.
        let supports_thinking = template.supports_thinking(bos, eos);
        let thinking = probe_thinking_profile(
            probe_render(&template, bos, eos, supports_thinking),
            probe_effort_profile(template.source().unwrap_or(""), effort_render(&template)),
        );
        let handles_tools = probe_tools_consumed(&template, bos, eos);
        // Inkling is chosen by the template's TEXT, as llama.cpp chooses
        // it (`common/chat.cpp`, `is_inkling_template`), before any
        // render probe: both of its parsers are its own.
        let inkling = template
            .source()
            .is_some_and(crate::policy::parser::inkling::is_inkling_template);
        let reshape = Reshape::for_template(&template, bos, eos);
        let render_probe = |messages: &[Value], opts: RenderOptions| {
            let opts = RenderOptions {
                bos_token: bos_token.clone(),
                eos_token: eos_token.clone(),
                ..opts
            };
            template.render(messages, &opts).ok()
        };
        let source = template.source().unwrap_or("");
        let think_tags = ThoughtTags::of(
            source,
            if source.contains(crate::policy::parser::reasoning::SEED_TAGS.0) {
                crate::policy::parser::reasoning::SEED_TAGS
            } else {
                crate::policy::parser::ReasoningFormat::THINK_TAGS
            },
            render_probe,
        );
        let empty_thought = crate::thought_tags::empty_thought(source, render_probe);
        let olala = crate::policy::parser::olala::is_olala_template(source);
        let muse = crate::policy::parser::muse::is_muse_template(source);
        let mut never_thinks = false;
        let (implied_reasoning, implied_tools) = if inkling {
            (
                Some(crate::policy::parser::ReasoningFormat::Inkling),
                Some(crate::policy::parser::ToolCallFormat::Inkling),
            )
        // So is Ministral 3, by the rule its messages are reshaped under.
        } else if reshape.family == Some(Family::Ministral3) {
            (
                Some(crate::policy::parser::ReasoningFormat::Ministral3),
                Some(crate::policy::parser::ToolCallFormat::Ministral3),
            )
        } else if template
            .source()
            .is_some_and(crate::policy::parser::harmony::is_harmony_template)
        {
            (
                Some(crate::policy::parser::ReasoningFormat::GptOss),
                Some(crate::policy::parser::ToolCallFormat::GptOss),
            )
        } else if template
            .source()
            .is_some_and(crate::policy::parser::gemma::is_gemma_template)
        {
            (
                Some(crate::policy::parser::ReasoningFormat::Gemma4),
                Some(crate::policy::parser::ToolCallFormat::Gemma4),
            )
        } else if template
            .source()
            .is_some_and(crate::policy::parser::kimi::is_kimi_k2_template)
        {
            (
                Some(crate::policy::parser::ReasoningFormat::KimiK2),
                Some(crate::policy::parser::ToolCallFormat::KimiK2),
            )
        } else if template
            .source()
            .is_some_and(crate::policy::parser::mistral_small::is_mistral_small_template)
        {
            (
                None,
                Some(crate::policy::parser::ToolCallFormat::MistralSmall32),
            )
        } else if crate::policy::parser::functionary::is_functionary_template(source) {
            (
                None,
                Some(crate::policy::parser::ToolCallFormat::FunctionaryV31),
            )
        } else if crate::policy::parser::solar::is_solar_template(source) {
            (None, Some(crate::policy::parser::ToolCallFormat::Solar))
        } else if crate::policy::parser::recipient::is_recipient_template(source) {
            (
                None,
                Some(crate::policy::parser::ToolCallFormat::FunctionaryV32),
            )
        } else if olala {
            (
                Some(crate::policy::parser::ReasoningFormat::Olala),
                Some(crate::policy::parser::ToolCallFormat::Olala),
            )
        } else if muse {
            (
                Some(crate::policy::parser::ReasoningFormat::MuseGlimmer),
                Some(crate::policy::parser::ToolCallFormat::MuseGlimmer),
            )
        } else if crate::policy::parser::lfm2::is_lfm2_template(source)
            // LFM3 lists its tools this way and calls them as Qwen3-Coder.
            && !crate::tool_grammar::auto::is_coder_template(source)
        {
            // llama.cpp reads a thought where the template has the tag
            // (`common/parsers/lfm2.cpp`), and a call in one is part of it.
            let thinks = source.contains(crate::policy::parser::ReasoningFormat::THINK_TAGS.0);
            never_thinks = !thinks;
            (
                thinks.then_some(crate::policy::parser::ReasoningFormat::Think),
                Some(crate::policy::parser::ToolCallFormat::Lfm2),
            )
        } else {
            use crate::policy::parser::{ReasoningFormat, ToolCallFormat};
            let ling3 = template
                .source()
                .is_some_and(crate::tool_grammar::auto::is_ling3_template)
                .then_some(ToolCallFormat::Ling3);
            let shown = || probe_implied_tool_format(&template, bos, eos);
            // Before what is shown: Apriel 1.5 speaks of `<tool_call>`.
            let json_list = || {
                crate::policy::parser::json_list::Wrapper::of_template(source)
                    .map(ToolCallFormat::JsonList)
            };
            let minicpm5 = || {
                crate::policy::parser::minicpm5::is_minicpm5_template(source)
                    .then_some(ToolCallFormat::MiniCpm5)
            };
            let seed = || {
                source
                    .contains(crate::policy::parser::tool_call::SEED_OPEN)
                    .then_some(ToolCallFormat::SeedOss)
            };
            let horizon = crate::policy::parser::k2_horizon::is_template(source);
            let tools = horizon
                .then_some(ToolCallFormat::K2Horizon)
                .or(ling3)
                .or_else(minicpm5)
                .or_else(seed)
                .or_else(json_list)
                .or_else(shown)
                .or_else(|| {
                    // LFM3 lists its tools without showing a call, so only
                    // the text says how one is written.
                    template
                        .source()
                        .is_some_and(crate::tool_grammar::auto::is_coder_template)
                        .then_some(ToolCallFormat::Qwen3Coder)
                });
            let has_think = source.contains(ReasoningFormat::THINK_TAGS.0);
            let opened = || probe_opens_think(probe_render(&template, bos, eos, supports_thinking));
            let cohere = crate::policy::parser::cohere::of_template(source);
            let reasoning = if horizon {
                use crate::policy::parser::k2_horizon::Effort;
                Some(ReasoningFormat::K2Horizon(Effort::High))
            } else if cohere.is_some() {
                cohere
            } else if source.contains("<mm:think>") {
                Some(ReasoningFormat::MiniMaxM3)
            } else if source.contains(crate::policy::parser::reasoning::SEED_TAGS.0) {
                Some(ReasoningFormat::SeedOss)
            } else if crate::policy::parser::reasoning::is_apriel_template(source) {
                Some(ReasoningFormat::Apriel)
            } else if reshape.family == Some(Family::Apertus15) {
                Some(ReasoningFormat::Apertus)
            } else if think_tags.as_ref().is_some_and(|tags| tags.used) || opened() {
                Some(match tools {
                    // A `<tool_call>` ends this family's thought.
                    Some(ToolCallFormat::Qwen3Coder | ToolCallFormat::Ling3) => {
                        ReasoningFormat::Qwen3Coder
                    }
                    _ if source.contains("｜DSML｜") => ReasoningFormat::DeepSeekV32,
                    _ => ReasoningFormat::Think,
                })
            } else {
                None
            };
            // llama.cpp reads no thoughts on a Qwen3-Coder template
            // without the tag (`common/parsers/qwen3-coder.cpp`).
            never_thinks = !has_think && crate::tool_grammar::auto::is_coder_template(source);
            (reasoning, tools)
        };
        let auto_calls = crate::tool_grammar::auto::AutoCalls::of(
            implied_tools,
            template.source().unwrap_or(""),
            |messages, tools| {
                template.render(
                    messages,
                    &RenderOptions {
                        bos_token: bos_token.clone(),
                        eos_token: eos_token.clone(),
                        tools: tools.to_vec(),
                        ..Default::default()
                    },
                )
            },
        );
        let ends_in_a_call = matches!(
            implied_tools,
            Some(crate::policy::parser::ToolCallFormat::JsonList(wrapper))
                if wrapper.opens_with_the_end_of_an_answer()
        );
        let implied_tools = implied_tools.or(auto_calls.as_ref().map(|calls| calls.format()));
        Self {
            inner: Arc::new(Inner {
                // A terminator that IS the EOS adds nothing to the stop
                // set: decoding already stops on that token, and
                // repeating it as a string only makes the withhold
                // buffer hold text it never has to.
                //
                // Inkling has none: `<|end_message|>` closes every block
                // of a turn (thinking, text, call), so stopping on it
                // ends the reply after its first block. Upstream's
                // `common_chat_params_init_inkling` adds no stop string;
                // the turn ends on the vocabulary's EOG. Olala's channels and
                // Muse's messages are the same, and GigaChat 3's marker also begins a call.
                end_of_turn: probe_end_of_turn(turn_render(&template, bos, eos), bos).filter(
                    |marker| {
                        !inkling
                            && !olala
                            && !muse
                            && !ends_in_a_call
                            && Some(marker.as_str()) != eos
                    },
                ),
                template,
                bos_token,
                eos_token,
                thinking,
                handles_tools,
                implied_reasoning,
                never_thinks,
                implied_tools,
                auto_calls,
                think_tags,
                empty_thought,
                default_kwargs,
                supports_thinking,
                reshape,
            }),
        }
    }

    /// `--chat-template-kwargs` and friends: what every render starts
    /// from, under anything the request says.
    pub(crate) fn default_kwargs(&self) -> &Map<String, Value> {
        &self.inner.default_kwargs
    }

    /// The reasoning parser for a checkpoint served under `served_model`:
    /// what the template shows, as in llama.cpp, and the name's family
    /// ([`crate::policy::parser::ReasoningFormat::infer`]) only where the
    /// template says nothing. ONE accessor, because the split, the token
    /// count, the budget and the continuation writer all have to agree
    /// about which family this is.
    pub(crate) fn reasoning_format(
        &self,
        served_model: &str,
    ) -> Option<crate::policy::parser::ReasoningFormat> {
        use crate::policy::parser::ReasoningFormat;
        match self.inner.implied_reasoning {
            None if !self.inner.never_thinks => ReasoningFormat::infer(served_model),
            implied => implied,
        }
    }

    /// The tags to write a continued thought of `format` between, or
    /// `None` where this template writes no such block, whatever the
    /// checkpoint's name says. Families other than `<think>` are read by
    /// upstream's hand-written grammars, which have the tags in them.
    pub(crate) fn thought_tags(
        &self,
        format: crate::policy::parser::ReasoningFormat,
    ) -> Option<ThoughtTags> {
        // The template writes the thought back without the sentence that
        // opens it, so nothing in the prompt would say that it is open.
        if format == crate::policy::parser::ReasoningFormat::Apriel {
            return None;
        }
        let (open, mut close) = format.continuation_markers()?;
        if format == crate::policy::parser::ReasoningFormat::Olala {
            close = crate::policy::parser::olala::ANALYSIS_TO_FINAL;
        }
        if format == crate::policy::parser::ReasoningFormat::MuseGlimmer {
            close = crate::policy::parser::muse::THOUGHT_TO_ANSWER;
        }
        if format == crate::policy::parser::ReasoningFormat::Cohere2 {
            close = crate::policy::parser::cohere::THOUGHT_TO_TEXT;
        }
        if let crate::policy::parser::ReasoningFormat::K2Horizon(_) = format {
            return Some(ThoughtTags {
                open: format!("{open}\n"),
                close: close.to_string(),
                used: true,
            });
        }
        // Measured, with the newlines the template writes around them.
        if (open, close) == crate::policy::parser::ReasoningFormat::THINK_TAGS
            || format == crate::policy::parser::ReasoningFormat::SeedOss
        {
            return self.inner.think_tags.clone();
        }
        Some(ThoughtTags {
            open: open.to_string(),
            close: close.to_string(),
            used: true,
        })
    }

    /// The generation prompt to write before a continued text that has no
    /// thought, in place of the template's `own`.
    pub(crate) fn text_lead(&self, own: &str) -> Option<String> {
        crate::text_lead::of_reader(self.source().unwrap_or(""), own).or_else(|| {
            let think = self.inner.think_tags.as_ref().filter(|tags| tags.used);
            let (open, close) = match think {
                Some(tags) => (&tags.open, &tags.close),
                None => {
                    let (open, close) = self.inner.empty_thought.as_ref()?;
                    (open, close)
                }
            };
            let before = own.find(open.as_str()).map_or(own, |at| &own[..at]);
            Some(format!("{before}{open}{close}"))
        })
    }

    /// The tool-call grammar for a checkpoint served under
    /// `served_model`: what the TEMPLATE asks for when it asks for
    /// anything, else the name's family.
    ///
    /// Template first, as in [`Self::reasoning_format`]: a served name comes from `--alias` and can
    /// be anything, while a template that prints `<function=` has
    /// stated the grammar it will emit.
    pub(crate) fn tool_call_format(
        &self,
        served_model: &str,
    ) -> crate::policy::parser::ToolCallFormat {
        self.inner
            .implied_tools
            .unwrap_or_else(|| crate::policy::parser::ToolCallFormat::infer(served_model))
    }

    /// How this template's calls are constrained under `tool_choice:
    /// "auto"`, or `None` where they are sampled freely.
    pub(crate) fn auto_calls(&self) -> Option<&crate::tool_grammar::auto::AutoCalls> {
        self.inner.auto_calls.as_ref()
    }

    /// Short human-readable identity, for the load-time log line.
    pub(crate) fn describe(&self) -> String {
        self.inner.template.describe()
    }

    /// The Jinja source this checkpoint is served with, or `None` for a
    /// builtin, which has no source text to show (`/props`).
    pub(crate) fn source(&self) -> Option<&str> {
        self.inner.template.source()
    }

    /// The BOS and EOS texts the template renders with, which are the
    /// vocabulary entries the GGUF names (`/props`).
    pub(crate) fn bos_token(&self) -> Option<&str> {
        self.inner.bos_token.as_deref()
    }

    pub(crate) fn eos_token(&self) -> Option<&str> {
        self.inner.eos_token.as_deref()
    }

    /// The end-of-turn string this family emits before EOS, if it has
    /// one worth adding to the stop set.
    pub(crate) fn end_of_turn(&self) -> Option<&str> {
        self.inner.end_of_turn.as_deref()
    }

    /// Whether the template consumes `tools` itself. When it does not,
    /// the caller owes the model a text preamble describing them.
    pub(crate) fn handles_tools(&self) -> bool {
        self.inner.handles_tools
    }

    /// Whether this checkpoint's template renders `level` distinctly,
    /// as probed at load.
    pub(crate) fn lists_effort(&self, level: Effort) -> bool {
        self.inner.thinking.efforts.lists(level)
    }

    /// Why this checkpoint refuses `effort`, when it does
    /// ([`EffortProfile::refusal`]).
    pub(crate) fn effort_refusal(&self, effort: &str) -> Option<String> {
        self.inner.thinking.efforts.refusal(effort)
    }

    /// The effort levels this checkpoint's template renders distinctly,
    /// probed at load.
    #[cfg(test)]
    pub(crate) fn efforts(&self) -> &EffortProfile {
        &self.inner.thinking.efforts
    }

    /// The kwargs a `reasoning_effort` naming a thinking state (`off`,
    /// `on`, `adaptive`) selects on this template, the same ones the
    /// advertised gear carries; `None` when the value is an effort to
    /// render as sent ([`thinking_state_kwargs`]).
    pub(crate) fn thinking_state_kwargs(&self, name: &str) -> Option<Map<String, Value>> {
        thinking_state_kwargs(&self.inner.thinking, name)
    }

    /// The thinking controls to advertise on `/v1/models`, so a client
    /// picks a gear instead of guessing one.
    ///
    /// `parser_configured` covers the one case the template cannot
    /// speak for: an always-thinking family whose template has no
    /// observable knob, but whose output really is being split into
    /// `reasoning_content`. Such a checkpoint advertises a single `on`
    /// gear with no kwargs -- there is nothing to send, and the point is
    /// only to stop a reasoning model looking like one with no gears.
    pub(crate) fn think_gears(&self, parser_configured: bool) -> ThinkGears {
        let mut gears = derive_think_gears(&self.inner.thinking, parser_configured);
        if let Some(default) = self.flagged_default(&gears) {
            gears.default = Some(default);
        }
        gears
    }

    /// The gear a request with no thinking knob really renders in when
    /// the server's own flags (`-rea`, `--reasoning-effort`,
    /// `--chat-template-kwargs`) set a thinking variable. The load-time
    /// probe renders the bare template, so without this a server started
    /// with `-rea off` advertised `on` as its default while every such
    /// request rendered `off`, and a client that labels the default gear
    /// labelled the wrong one.
    ///
    /// The answer is read off the prompt rather than off the flags: the
    /// default is the gear whose kwargs, layered over the flags exactly
    /// as a request's are, render the same probe prompt as the flags
    /// alone. Highest gear wins a tie, as in the effort probe. `None`
    /// (no flag touches thinking, the probe does not render, or no gear
    /// reproduces the flags) leaves the probed default, which is chosen
    /// by the same fallback a flagless server uses.
    fn flagged_default(&self, gears: &ThinkGears) -> Option<String> {
        let flags = &self.inner.default_kwargs;
        if !crate::THINKING_KWARG_KEYS
            .iter()
            .any(|k| flags.contains_key(*k))
        {
            return None;
        }
        let probe = [ChatMessage {
            role: "user".to_string(),
            content: Some(crate::MessageContent::Text("probe".to_string())),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }];
        let render = |gear: &Map<String, Value>| {
            let mut kwargs = flags.clone();
            kwargs.extend(gear.clone());
            self.render(&probe, &[], kwargs).ok()
        };
        let bare = render(&Map::new())?;
        gears
            .supported
            .iter()
            .rev()
            .find(|gear| {
                gears
                    .kwargs_for(gear)
                    .and_then(render)
                    .is_some_and(|text| text == bare)
            })
            .cloned()
    }

    /// Render a conversation into a prompt.
    ///
    /// `extra` is the request's `chat_template_kwargs`, as the caller
    /// resolved them (`ChatCompletionRequest::resolve_template_kwargs`,
    /// the one resolver every render path shares).
    pub(crate) fn render(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDef],
        extra: Map<String, Value>,
    ) -> Result<String, TemplateError> {
        self.render_with(messages, tools, extra, None, true)
    }

    /// Render, and find where the generation prompt begins in the
    /// result: llama.cpp's `common_chat_template_generation_prompt_impl`
    /// (`common/chat.cpp:1124-1144`), which renders the conversation
    /// with and without `add_generation_prompt` and takes what follows
    /// their common prefix. Only that tail says whether the template
    /// opened a reasoning block; a `<think>` in a message is the
    /// conversation's.
    pub(crate) fn render_split(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDef],
        extra: Map<String, Value>,
        hint: Option<&str>,
    ) -> Result<(String, usize), TemplateError> {
        let without = self.render_with(messages, tools, extra.clone(), hint, false)?;
        let with = self.render_with(messages, tools, extra, hint, true)?;
        let common = with
            .bytes()
            .zip(without.bytes())
            .take_while(|(a, b)| a == b)
            .count();
        Ok((with, common))
    }

    fn render_with(
        &self,
        messages: &[ChatMessage],
        tools: &[ToolDef],
        extra: Map<String, Value>,
        hint: Option<&str>,
        add_generation_prompt: bool,
    ) -> Result<String, TemplateError> {
        let structured = self.handles_tools() && !tools.is_empty();
        let mut json: Vec<Value> = messages
            .iter()
            .map(|m| message_json(m, structured))
            .collect();
        self.inner
            .reshape
            .apply_hinted(&mut json, &extra, hint)
            .map_err(TemplateError::Render)?;
        let opts = RenderOptions {
            add_generation_prompt,
            bos_token: self.inner.bos_token.clone(),
            eos_token: self.inner.eos_token.clone(),
            tools: if structured {
                tools.iter().map(tool_json).collect()
            } else {
                Vec::new()
            },
            extra,
            enable_thinking: Some(self.inner.supports_thinking),
        };
        self.inner.template.render(&json, &opts)
    }
}

/// What the operator's flags say, read from the variables they lower to
/// so that setting those directly is held to the same checks.
fn operator_flags() -> anyhow::Result<frink_models::template_flags::TemplateFlags> {
    let template = std::env::var(TEMPLATE_ENV).ok();
    let kwargs: Vec<String> = std::env::var(TEMPLATE_KWARGS_ENV)
        .ok()
        .into_iter()
        .collect();
    frink_models::template_flags::TemplateFlags::resolve(
        frink_models::template_flags::TemplateFlagValues {
            template: template.as_deref(),
            kwargs: &kwargs,
            ..Default::default()
        },
    )
    .map_err(anyhow::Error::msg)
}

/// One OpenAI-shaped message, as a template reads it.
///
/// `structured` says whether the template is going to iterate
/// `message.tool_calls` itself. When it is not, a replayed assistant
/// turn's calls are folded back into `content` as the marker text the
/// text preamble asked the model to produce -- otherwise a multi-turn
/// tool conversation would show the model its own past calls in a shape
/// it was never asked for.
fn message_json(m: &ChatMessage, structured: bool) -> Value {
    let mut obj = Map::new();
    obj.insert("role".into(), json!(m.role));
    let content = || match &m.content {
        Some(content) => content.as_json(),
        None => json!(""),
    };
    // Keys in llama.cpp's order (`common_chat_msg::to_json_oaicompat`):
    // role, content, the reasoning, `tool_call_id`, `tool_calls`. A
    // template that prints a message, or walks its items, shows it.
    let tool_calls = match (&m.tool_calls, structured) {
        (Some(calls), true) => {
            obj.insert("content".into(), content());
            Some(Value::Array(calls.iter().map(tool_call_json).collect()))
        }
        (Some(_), false) => {
            obj.insert("content".into(), json!(m.rendered_content()));
            None
        }
        (None, _) => {
            obj.insert("content".into(), content());
            None
        }
    };
    // Under every spelling, because templates disagree and a template
    // reads a key it does not know as undefined rather than erroring:
    // the DeepSeek/GLM family iterates `message.reasoning_content`, the
    // Qwen lineage `message.reasoning`, harmony `message.thinking`.
    // Emitting all three costs two keys and means a replayed chain of
    // thought reaches whichever one the served checkpoint was written
    // against, instead of being silently dropped by the others.
    //
    // Empty is not the same as absent and is skipped: a template that
    // tests `if message.reasoning_content` would otherwise open the
    // family's thinking markers around nothing.
    if let Some(reasoning) = m.reasoning_content.as_deref().filter(|r| !r.is_empty()) {
        obj.insert("reasoning_content".into(), json!(reasoning));
        obj.insert("reasoning".into(), json!(reasoning));
        // What a family cannot take beside it, `Reshape` removes.
        obj.insert("thinking".into(), json!(reasoning));
    }
    if let Some(id) = &m.tool_call_id {
        obj.insert("tool_call_id".into(), json!(id));
    }
    if let Some(calls) = tool_calls {
        obj.insert("tool_calls".into(), calls);
    }
    Value::Object(obj)
}

/// A replayed tool call, with `arguments` as the JSON string the
/// request carried, as llama.cpp builds it
/// (`common_chat_msg::to_json_oaicompat`). [`Reshape`] parses it into an
/// object for a template that reads one, as llama.cpp's
/// `func_args_not_string` does.
fn tool_call_json(call: &crate::ToolCallIn) -> Value {
    let args = json!(call.function.arguments);
    // llama.cpp's order (`common_chat_msg::to_json_oaicompat`), which a
    // template printing the call shows: the id last, and only when there
    // is one.
    let mut out = json!({
        "type": "function",
        "function": {"name": call.function.name, "arguments": args},
    });
    if !call.id.is_empty() {
        out["id"] = json!(call.id);
    }
    out
}

/// Whether a tool's `parameters` say anything. Null and `{}` mean, as
/// their absence does, a call that takes none
/// (`common_chat_tool_parameters`, `common/chat.cpp`).
pub(crate) fn states_parameters(parameters: &Value) -> bool {
    !parameters.is_null() && parameters.as_object().is_none_or(|o| !o.is_empty())
}

pub(crate) fn tool_json(t: &ToolDef) -> Value {
    json!({
        "type": "function",
        "function": {
            "name": t.function.name,
            "description": t.function.description.as_deref().unwrap_or(""),
            "parameters": t.function.parameters.clone().filter(states_parameters).unwrap_or_else(|| json!({
                "type": "object",
                "properties": {},
            })),
        },
    })
}

/// Does this template actually *consume* the tools it is handed?
///
/// `frink_models`'s own `handles_tools` is a substring check on the
/// template source, and its doc comment says as much -- llama.cpp
/// probes by rendering and keeps the source check only because it is
/// cheap enough to run per call. This runs once, at load, so it can
/// afford the real answer: render the same conversation with and
/// without a tool and see whether the template did anything with it.
///
/// The difference is not cosmetic. A template that merely *mentions*
/// the word (in a comment, or in prose it prints) would claim to handle
/// tools, the text preamble would be skipped on that basis, and the
/// model would be offered tools nobody ever described to it -- a
/// request that silently cannot call anything. A template that errors
/// when handed tools has not handled them either.
fn probe_tools_consumed(
    template: &JinjaTemplate,
    bos_token: Option<&str>,
    eos_token: Option<&str>,
) -> bool {
    let messages = vec![json!({"role": "user", "content": "probe"})];
    let render = |tools: Vec<Value>| {
        template.render(
            &messages,
            &RenderOptions {
                add_generation_prompt: true,
                bos_token: bos_token.map(str::to_string),
                eos_token: eos_token.map(str::to_string),
                tools,
                extra: Map::new(),
                enable_thinking: None,
            },
        )
    };
    let probe = json!({
        "type": "function",
        "function": {
            "name": "frink_probe_tool",
            "description": "No-op probe tool.",
            "parameters": {"type": "object", "properties": {}},
        },
    });
    match (render(Vec::new()), render(vec![probe])) {
        // It did something with them, or it did not.
        (Ok(without), Ok(with)) => with != without,
        // Handed tools, it failed: it cannot express them.
        (_, Err(_)) => false,
        // It renders *only* when tools are present, which is as strong
        // a statement of dependence as a template can make.
        (Err(_), Ok(_)) => true,
    }
}

/// Which tool-call grammar the TEMPLATE itself asks for, rendered with
/// a tool in hand, or `None` when it names none.
///
/// The served name is a guess and the template is a statement. A
/// checkpoint served under `--alias bonsai-2-27b` is a Qwen3.5 file
/// whose template prints, verbatim, `<tool_call>\n<function=…>\n
/// <parameter=…>`; `ToolCallFormat::infer` sees a name with no "qwen"
/// in it and falls through to the Llama 3 fallback, which reads none
/// of those calls. Every call the model made then reached the client
/// as raw markup in `content` with `tool_calls` null, which is exactly
/// the failure that file's own comment records for Gemma 4.
///
/// Order is load-bearing for the same reason it is in `infer`: the
/// specific families have to be tested before the general ones they
/// look like. `<function=` is Qwen3-Coder's and appears INSIDE a
/// `<tool_call>`, so plain `<tool_call>` means Hermes JSON only once
/// that has been ruled out.
fn probe_implied_tool_format(
    template: &JinjaTemplate,
    bos_token: Option<&str>,
    eos_token: Option<&str>,
) -> Option<crate::policy::parser::ToolCallFormat> {
    use crate::policy::parser::ToolCallFormat as F;
    let messages = vec![json!({"role": "user", "content": "probe"})];
    let probe = json!({
        "type": "function",
        "function": {
            "name": "frink_probe_tool",
            "description": "No-op probe tool.",
            "parameters": {"type": "object", "properties": {}},
        },
    });
    let text = template
        .render(
            &messages,
            &RenderOptions {
                add_generation_prompt: true,
                bos_token: bos_token.map(str::to_string),
                eos_token: eos_token.map(str::to_string),
                tools: vec![probe],
                extra: Map::new(),
                enable_thinking: None,
            },
        )
        .ok()?;
    let has = |needle: &str| text.contains(needle);
    let format = if has("]<]minimax[>[") {
        F::MiniMaxM3
    } else if has("<minimax:tool_call>") {
        F::MiniMax
    } else if has("<arg_key>") {
        F::Glm47
    } else if has("<function=") && has("<parameter=") {
        F::Qwen3Coder
    } else if has("[TOOL_CALLS]") {
        F::Mistral
    } else if has("<|python_tag|>") {
        F::Llama3
    } else if has("<tool_call>") {
        F::Qwen25
    } else {
        return None;
    };
    Some(format)
}

/// One render closure over a fixed probe conversation.
///
/// Both probes take the same shape -- vary one thing, render, compare
/// -- so they share the conversation as well as the closure. Fixed, so
/// the only thing that differs between two renders is the thing the
/// probe varied.
fn probe_render<'a>(
    template: &'a JinjaTemplate,
    bos_token: Option<&'a str>,
    eos_token: Option<&'a str>,
    supports_thinking: bool,
) -> impl FnMut(&Map<String, Value>, Option<&[Value]>) -> Result<String, TemplateError> + 'a {
    let messages = vec![json!({"role": "user", "content": "probe"})];
    move |kwargs, tools| {
        let opts = RenderOptions {
            add_generation_prompt: true,
            bos_token: bos_token.map(str::to_string),
            eos_token: eos_token.map(str::to_string),
            tools: tools.map(<[Value]>::to_vec).unwrap_or_default(),
            extra: kwargs.clone(),
            enable_thinking: Some(supports_thinking),
        };
        template.render(&messages, &opts)
    }
}

/// Whether a render with thinking on holds `<think>`. This finds the
/// templates that open the block themselves and never replay one.
fn probe_opens_think(
    mut render: impl FnMut(&Map<String, Value>, Option<&[Value]>) -> Result<String, TemplateError>,
) -> bool {
    render(&crate::policy::effort::thinking_on_kwargs(), None)
        .is_ok_and(|on| on.contains(crate::policy::parser::ReasoningFormat::THINK_TAGS.0))
}

/// The render llama.cpp probes effort levels with
/// (`common/jinja/caps.cpp`): one user turn, a generation prompt, empty
/// `bos_token` / `eos_token`, no tools, thinking on, and the level as
/// `reasoning_effort` (`reasoning_strength` follows it, as in every
/// render). `None` renders the same turn with no effort.
fn effort_render(
    template: &JinjaTemplate,
) -> impl FnMut(Option<&str>) -> Result<String, TemplateError> + '_ {
    let messages = vec![json!({"role": "user", "content": "User message"})];
    move |effort| {
        let mut extra = Map::new();
        if let Some(effort) = effort {
            extra.insert("reasoning_effort".into(), json!(effort));
        }
        let opts = RenderOptions {
            add_generation_prompt: true,
            bos_token: Some(String::new()),
            eos_token: Some(String::new()),
            tools: Vec::new(),
            extra,
            enable_thinking: Some(true),
        };
        template.render(&messages, &opts)
    }
}

/// A render closure that varies the CONVERSATION, for
/// [`probe_end_of_turn`].
///
/// The other two probes hold the conversation fixed and vary a kwarg or
/// the tool list; this one is the other way round, so it takes messages
/// instead. `add_generation_prompt` is always false: the probe is asking
/// what CLOSES an assistant turn, and a generation prompt opens one.
pub(crate) fn turn_render<'a>(
    template: &'a JinjaTemplate,
    bos_token: Option<&'a str>,
    eos_token: Option<&'a str>,
) -> impl FnMut(&[Value]) -> Result<String, TemplateError> + 'a {
    move |messages: &[Value]| {
        template.render(
            messages,
            &RenderOptions {
                add_generation_prompt: false,
                bos_token: bos_token.map(str::to_string),
                eos_token: eos_token.map(str::to_string),
                tools: Vec::new(),
                extra: Map::new(),
                enable_thinking: None,
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MessageContent;

    fn tool_def(name: &str) -> ToolDef {
        serde_json::from_value(json!({
            "type": "function",
            "function": {
                "name": name,
                "description": "a tool",
                "parameters": {"type": "object", "properties": {}},
            },
        }))
        .expect("tool def")
    }

    fn tool_call_in(name: &str, arguments: &str) -> crate::ToolCallIn {
        serde_json::from_value(json!({
            "id": "call_0",
            "type": "function",
            "function": {"name": name, "arguments": arguments},
        }))
        .expect("tool call")
    }

    fn msg(role: &str, content: &str) -> ChatMessage {
        ChatMessage {
            role: role.to_string(),
            content: Some(MessageContent::Text(content.to_string())),
            tool_calls: None,
            tool_call_id: None,
            reasoning_content: None,
        }
    }

    const CHATML: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}";

    /// The whole reason this module was rewritten: `[INST] … [/INST]`
    /// matches none of the old sniffer's markers, so a real Mistral
    /// checkpoint was served role-labeled lines it has never seen.
    /// The TEMPLATE decides the tool-call grammar, because the served
    /// name is whatever `--alias` said.
    ///
    /// Bonsai is the case that found this: a Qwen3.5 file served as
    /// `bonsai-2-27b`, whose template prints
    /// `<tool_call><function=…><parameter=…>` while
    /// `ToolCallFormat::infer` sees no "qwen" in the name and falls
    /// through to the Llama 3 fallback, which reads none of those
    /// calls. Every call reached the client as raw markup in `content`
    /// with `tool_calls` null.
    #[test]
    fn the_template_decides_the_tool_call_grammar_not_the_served_name() {
        use crate::policy::parser::ToolCallFormat;

        let qwen3_coder = "{% for m in messages %}{{ m.content }}{% endfor %}\
             {% if tools %}If you call a function reply as:\n<tool_call>\n\
             <function=name>\n<parameter=arg>\nvalue\n</parameter>\n\
             </function>\n</tool_call>{% endif %}";
        let tmpl =
            PromptTemplate::from_gguf_metadata(Some(qwen3_coder), None, false, true, None, None);
        // The name says nothing; the template says everything.
        assert_eq!(
            tmpl.tool_call_format("bonsai-2-27b"),
            ToolCallFormat::Qwen3Coder,
            "an alias that names no family must not decide the grammar"
        );
        assert_eq!(
            ToolCallFormat::infer("bonsai-2-27b"),
            ToolCallFormat::Llama3,
            "and the name alone really does resolve to the wrong one"
        );

        // Hermes JSON: a `<tool_call>` with no `<function=` inside it.
        let hermes = "{% for m in messages %}{{ m.content }}{% endfor %}\
             {% if tools %}Reply with <tool_call>{\"name\": …}</tool_call>{% endif %}";
        let tmpl = PromptTemplate::from_gguf_metadata(Some(hermes), None, false, true, None, None);
        assert_eq!(
            tmpl.tool_call_format("bonsai-2-27b"),
            ToolCallFormat::Qwen25
        );

        // A template that names no grammar leaves the name to decide.
        let silent = "{% for m in messages %}{{ m.content }}{% endfor %}";
        let tmpl = PromptTemplate::from_gguf_metadata(Some(silent), None, false, true, None, None);
        assert_eq!(
            tmpl.tool_call_format("Qwen3-Coder-30B"),
            ToolCallFormat::Qwen3Coder
        );
    }

    #[test]
    fn a_template_the_old_sniffer_could_not_recognise_now_renders_correctly() {
        let mistral = "{% for m in messages %}{% if m.role == 'user' %}[INST] {{ m.content }} [/INST]{% else %}{{ m.content }}</s>{% endif %}{% endfor %}";
        let tmpl = PromptTemplate::from_gguf_metadata(
            Some(mistral),
            Some("llama"),
            false,
            true,
            None,
            None,
        );
        let rendered = tmpl
            .render(&[msg("user", "hi")], &[], Map::new())
            .expect("renders");
        assert_eq!(rendered, "[INST] hi [/INST]");
    }

    #[test]
    fn a_checkpoint_with_no_template_falls_back_to_chatml_like_llama_cpp() {
        let tmpl = PromptTemplate::from_gguf_metadata(None, Some("olmoe"), false, true, None, None);
        let rendered = tmpl
            .render(&[msg("user", "hi")], &[], Map::new())
            .expect("renders");
        assert_eq!(
            rendered,
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"
        );
    }

    #[test]
    fn a_byte_tokenizer_checkpoint_falls_back_to_role_labeled_lines() {
        let tmpl = PromptTemplate::from_gguf_metadata(None, Some("olmoe"), true, true, None, None);
        let rendered = tmpl
            .render(
                &[msg("user", "hello"), msg("assistant", "hi back")],
                &[],
                Map::new(),
            )
            .expect("renders");
        assert_eq!(rendered, "user: hello\nassistant: hi back");
    }

    #[test]
    fn chat_template_kwargs_reach_the_template() {
        let src = "{% if enable_thinking %}THINK{% endif %}{{ messages[0].content }}";
        let tmpl =
            PromptTemplate::from_gguf_metadata(Some(src), Some("qwen3"), false, true, None, None);
        let mut extra = Map::new();
        extra.insert("enable_thinking".into(), json!(true));
        assert_eq!(
            tmpl.render(&[msg("user", "hi")], &[], extra)
                .expect("renders"),
            "THINKhi"
        );
        assert_eq!(
            tmpl.render(&[msg("user", "hi")], &[], Map::new())
                .expect("renders"),
            "hi"
        );
    }

    /// The parser comes from the template when the name says nothing.
    /// Bonsai-2-27B is served as `Hf` and every Qwen3.5 export as
    /// `Original`; both templates open a `<think>` block, and before
    /// this the thinking landed in `content` for both.
    #[test]
    fn a_think_template_implies_the_think_parser_whatever_the_name() {
        use crate::policy::parser::ReasoningFormat;
        let src = "{{ messages[0].content }}{% if enable_thinking %}<think>\n{% endif %}";
        let tmpl =
            PromptTemplate::from_gguf_metadata(Some(src), Some("qwen3"), false, true, None, None);
        assert_eq!(tmpl.reasoning_format("Hf"), Some(ReasoningFormat::Think));
        assert_eq!(
            tmpl.reasoning_format("Original"),
            Some(ReasoningFormat::Think)
        );
        // A name of another family does not override what it shows.
        assert_eq!(
            tmpl.reasoning_format("gpt-oss-20b"),
            Some(ReasoningFormat::Think)
        );
        let plain = PromptTemplate::from_gguf_metadata(
            Some("{{ messages[0].content }}"),
            Some("llama"),
            false,
            true,
            None,
            None,
        );
        assert_eq!(plain.reasoning_format("Hf"), None);
        assert_eq!(plain.reasoning_format("llama-3.1-8b"), None);
    }

    /// Inkling is chosen by its template text, as llama.cpp chooses it,
    /// whatever `--alias` called the checkpoint -- even a name that
    /// names another family. Its effort levels are the template's own
    /// map (`xhigh` and `max` both render 0.99, so one gear stands for
    /// both, as `common/jinja/caps.cpp` reports), `none` included since
    /// #715 probes it.
    ///
    /// Sabotage: return `infer(served_model).or(implied)` for Inkling
    /// too; the "qwen3-alias" assert goes red.
    #[test]
    fn the_inkling_template_selects_its_parsers_whatever_the_name() {
        use crate::policy::parser::{ReasoningFormat, ToolCallFormat};
        for src in [
            include_str!("../tests/llama_renders/thinkingmachines-Inkling-2-Small.jinja"),
            include_str!("../tests/llama_renders/thinkingmachines-Inkling.jinja"),
        ] {
            let tmpl = PromptTemplate::as_served(src, "", "", Map::new());
            for name in ["oracle", "qwen3-alias", "gpt-oss-20b"] {
                assert_eq!(
                    tmpl.reasoning_format(name),
                    Some(ReasoningFormat::Inkling),
                    "{name}"
                );
                assert_eq!(
                    tmpl.tool_call_format(name),
                    ToolCallFormat::Inkling,
                    "{name}"
                );
            }
            assert!(tmpl.handles_tools());
            assert_eq!(
                tmpl.efforts()
                    .levels
                    .iter()
                    .map(|e| e.as_str())
                    .collect::<Vec<_>>(),
                vec!["none", "minimal", "low", "medium", "high", "max"]
            );
        }
    }

    /// An Inkling turn is a list of blocks, every one closed by
    /// `<|end_message|>`, and the turn ends on the vocabulary's EOG
    /// (`<|content_model_end_sampling|>`). llama.cpp's
    /// `common_chat_params_init_inkling` adds no stop string, so neither
    /// does this server: a probed end-of-turn ended every reply at the
    /// close of its thinking block, with the answer never generated.
    ///
    /// Sabotage: drop the `!inkling` filter on `end_of_turn`, and the
    /// assert goes red.
    #[test]
    fn an_inkling_turn_has_no_stop_string_of_its_own() {
        for (src, eos) in [
            (
                include_str!("../tests/llama_renders/thinkingmachines-Inkling-2-Small.jinja"),
                "<|content_model_end_sampling|>",
            ),
            (
                include_str!("../tests/llama_renders/thinkingmachines-Inkling.jinja"),
                "<|content_model_end_sampling|>",
            ),
        ] {
            let tmpl = PromptTemplate::as_served(src, "", eos, Map::new());
            assert_eq!(tmpl.end_of_turn(), None);
        }
    }

    #[test]
    fn a_template_that_reads_tools_is_given_them_structurally() {
        let src =
            "{% for t in tools %}TOOL:{{ t.function.name }}{% endfor %}{{ messages[0].content }}";
        let tmpl =
            PromptTemplate::from_gguf_metadata(Some(src), Some("qwen3"), false, true, None, None);
        assert!(tmpl.handles_tools());
        let tools = vec![tool_def("get_weather")];
        assert_eq!(
            tmpl.render(&[msg("user", "hi")], &tools, Map::new())
                .expect("renders"),
            "TOOL:get_weatherhi"
        );
    }

    /// A source check says this template handles tools; rendering it
    /// says otherwise. The preamble is what the model would lose.
    #[test]
    fn a_template_that_only_mentions_tools_does_not_count_as_handling_them() {
        let mentions = "{# tools are described by the system prompt #}\
             {% for m in messages %}{{ m.role }}: {{ m.content }}\n{% endfor %}";
        let tmpl = PromptTemplate::from_gguf_metadata(
            Some(mentions),
            Some("qwen2"),
            false,
            true,
            None,
            None,
        );
        assert!(
            !tmpl.handles_tools(),
            "the word alone must not skip the preamble"
        );
    }

    /// A template that never mentions `tools` cannot describe them, so
    /// the caller keeps the text preamble -- and a replayed call has to
    /// come back as the marker text that preamble asked for.
    #[test]
    fn a_template_that_ignores_tools_sees_replayed_calls_as_marker_text() {
        let tmpl = PromptTemplate::from_gguf_metadata(
            Some(CHATML),
            Some("qwen2"),
            false,
            true,
            None,
            None,
        );
        assert!(!tmpl.handles_tools());
        let replayed = ChatMessage {
            role: "assistant".to_string(),
            content: None,
            tool_calls: Some(vec![tool_call_in("get_weather", r#"{"city":"Paris"}"#)]),
            tool_call_id: None,
            reasoning_content: None,
        };
        let rendered = tmpl.render(&[replayed], &[], Map::new()).expect("renders");
        assert!(
            rendered.contains(
                r#"<tool_call>{"name": "get_weather", "arguments": {"city":"Paris"}}</tool_call>"#
            ),
            "{rendered}"
        );
    }

    /// The wire form of `arguments` is a string; a template written
    /// against HuggingFace's `apply_chat_template` expects the parsed
    /// object, and `| tojson` on the string form would double-encode it.
    /// A template that reads the arguments' members gets an object, and
    /// one that concatenates them gets the request's JSON string, as
    /// llama.cpp decides per template (#509).
    #[test]
    fn replayed_call_arguments_are_an_object_only_where_the_template_reads_one() {
        let render = |src: &str| {
            let tmpl = PromptTemplate::from_gguf_metadata(
                Some(src),
                Some("qwen3"),
                false,
                true,
                None,
                None,
            );
            let replayed = ChatMessage {
                role: "assistant".to_string(),
                content: None,
                tool_calls: Some(vec![tool_call_in("get_weather", r#"{"city":"Paris"}"#)]),
                tool_call_id: None,
                reasoning_content: None,
            };
            tmpl.render(&[replayed], &[tool_def("get_weather")], Map::new())
                .expect("renders")
        };
        let reads = "{% for m in messages %}{% for c in m.tool_calls %}\
                     {% for k, v in c.function.arguments.items() %}{{ k }}={{ v }}{% endfor %}\
                     {% endfor %}{% endfor %}tools:{{ tools | length }}";
        assert_eq!(render(reads), "city=Paristools:1");
        let concatenates = "{% for m in messages %}{% for c in m.tool_calls %}\
                            {{ '>>>' + c.function.name + '\\n' + c.function.arguments }}\
                            {% endfor %}{% endfor %}tools:{{ tools | length }}";
        assert_eq!(
            render(concatenates),
            ">>>get_weather\n{\"city\":\"Paris\"}tools:1"
        );
    }

    /// A message and a replayed call reach the template with their keys
    /// in llama.cpp's order, the call's id last and only when it has one.
    #[test]
    fn a_replayed_turn_keeps_llama_cpps_key_order() {
        let src = "{% for m in messages %}{{ m | tojson }}\n\
                   {% for c in m.tool_calls %}{% endfor %}{% endfor %}{{ tools | length }}";
        let tmpl =
            PromptTemplate::from_gguf_metadata(Some(src), Some("qwen3"), false, true, None, None);
        let mut no_id = tool_call_in("g", "{}");
        no_id.id.clear();
        let replayed = ChatMessage {
            role: "assistant".to_string(),
            content: Some(MessageContent::Text("hi".to_string())),
            tool_calls: Some(vec![tool_call_in("f", r#"{"b":1,"a":2}"#), no_id]),
            tool_call_id: None,
            reasoning_content: Some("why".to_string()),
        };
        let result = ChatMessage {
            tool_call_id: Some("call_0".to_string()),
            ..msg("tool", "18C")
        };
        let tools = vec![tool_def("f")];
        assert_eq!(
            tmpl.render(&[replayed, result], &tools, Map::new())
                .expect("renders"),
            concat!(
                r#"{"role": "assistant", "content": "hi", "reasoning_content": "why", "#,
                r#""reasoning": "why", "thinking": "why", "tool_calls": ["#,
                r#"{"type": "function", "function": {"name": "f", "arguments": {"b": 1, "a": 2}}, "id": "call_0"}, "#,
                r#"{"type": "function", "function": {"name": "g", "arguments": {}}}]}"#,
                "\n",
                r#"{"role": "tool", "content": "18C", "tool_call_id": "call_0"}"#,
                "\n1",
            )
        );
    }

    /// A template that raises on a system turn, as Gemma 2's does, gets
    /// it folded into the user's turn, as llama.cpp folds it. One that
    /// prints it keeps it.
    #[test]
    fn a_system_turn_the_template_refuses_is_folded_into_the_next() {
        let gemma2 = "{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}\
                      {% for m in messages %}<{{ m.role }}>{{ m.content }}{% endfor %}";
        let conversation = [msg("system", "Be brief."), msg("user", "Hi")];
        let folded = PromptTemplate::from_gguf_metadata(
            Some(gemma2),
            Some("gemma2"),
            false,
            true,
            None,
            None,
        );
        assert_eq!(
            folded
                .render(&conversation, &[], Map::new())
                .expect("renders"),
            "<user>Be brief.\nHi"
        );
        let chatml = PromptTemplate::from_gguf_metadata(
            Some(CHATML),
            Some("qwen2"),
            false,
            true,
            None,
            None,
        );
        assert!(chatml
            .render(&conversation, &[], Map::new())
            .expect("renders")
            .starts_with("<|im_start|>system\nBe brief.<|im_end|>"));
    }

    #[test]
    fn a_broken_template_fails_the_request_instead_of_guessing() {
        let tmpl = PromptTemplate::from_gguf_metadata(
            Some("{% for m in messages %}"),
            None,
            false,
            true,
            None,
            None,
        );
        assert!(tmpl.render(&[msg("user", "hi")], &[], Map::new()).is_err());
    }

    /// Qwen3's generation prompt, reduced: it opens nothing by default
    /// and writes a closed block when thinking is off.
    const QWEN3_GEN: &str = "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% if enable_thinking is defined and enable_thinking is false %}<think>\n\n</think>\n\n{% endif %}{% endif %}";

    /// #679 item 1: the opener is read off what the template appended
    /// after the last message, never off a message. Live, a user asking
    /// "What is the `<think>` tag used for?" had the reasoning budget
    /// force its closer at once, and an Instruct checkpoint's whole
    /// answer went to `reasoning_content`, because the old check ran
    /// `rfind("<think>")` over the whole prompt.
    ///
    /// Sabotage: return offset 0 from `render_split`, so the whole
    /// prompt is read as the generation prompt (the old behaviour); this
    /// goes red.
    #[test]
    fn the_generation_prompt_is_what_follows_the_last_message() {
        use crate::policy::parser::{PromptBlock, ReasoningFormat};
        let tmpl = PromptTemplate::from_gguf_metadata(
            Some(QWEN3_GEN),
            Some("qwen3"),
            false,
            true,
            None,
            None,
        );
        let think = ReasoningFormat::Think;
        let asked = [
            msg("system", "Never print <think> tags."),
            msg("user", "What is the <think> tag used for?"),
        ];
        let (text, at) = tmpl
            .render_split(&asked, &[], Map::new(), None)
            .expect("renders");
        assert_eq!(&text[at..], "<|im_start|>assistant\n");
        assert_eq!(think.prompt_block(&text[at..]), PromptBlock::Absent);
        assert!(
            text.contains("What is the <think> tag"),
            "the message is still in the prompt, just not in its tail"
        );

        let mut off = Map::new();
        off.insert("enable_thinking".into(), Value::Bool(false));
        let (text, at) = tmpl.render_split(&asked, &[], off, None).expect("renders");
        assert_eq!(
            &text[at..],
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        );
        assert_eq!(think.prompt_block(&text[at..]), PromptBlock::Closed);
    }

    /// Every one of these used to need its own arm in a substring
    /// sniffer, and a family without an arm got no stop string at all.
    /// They are now derived from the render, so this test is about the
    /// families rather than about the list.
    #[test]
    fn the_end_of_turn_marker_is_derived_from_the_render() {
        let marker = |src: Option<&str>, arch: Option<&str>, eos: Option<&str>| {
            PromptTemplate::from_gguf_metadata(
                src,
                arch,
                false,
                true,
                Some("<bos>".to_string()),
                eos.map(str::to_string),
            )
            .end_of_turn()
            .map(str::to_string)
        };
        let turns = |open: &str, close: &str| {
            format!(
                "{{{{ bos_token }}}}{{% for m in messages %}}{open}{{{{ m.role }}}}\n\
                 {{{{ m.content }}}}{close}\n{{% endfor %}}"
            )
        };

        // Gemma IT: `<end_of_turn>` before `<eos>`, so decoding does not
        // stop on it and the stop set must.
        assert_eq!(
            marker(
                Some(&turns("<start_of_turn>", "<end_of_turn>")),
                None,
                Some("<eos>")
            ),
            Some("<end_of_turn>".to_string())
        );
        // gemma-4, a different marker in the same shape.
        assert_eq!(
            marker(Some(&turns("<|turn>", "<turn|>")), None, Some("<eos>")),
            Some("<turn|>".to_string())
        );
        // A marker no version of the sniffer ever had an arm for. This
        // is the point: nothing in the code names it.
        assert_eq!(
            marker(Some(&turns("[[", "]]/turn")), None, Some("<eos>")),
            Some("]]/turn".to_string())
        );

        // ChatML ends a turn with `<|im_end|>`, and MOST checkpoints
        // make that their EOS so decoding stops on it for free. Yi-1.5
        // does not: its template uses `<|im_end|>` (id 7) while
        // `eos_token_id` is 2, so nothing stopped and the marker was
        // emitted as literal text mid-answer.
        assert_eq!(
            marker(Some(CHATML), None, Some("</s>")),
            Some("<|im_end|>".to_string())
        );
        // The same template on a checkpoint that DOES make the marker
        // its EOS contributes nothing, because decoding already stops.
        assert_eq!(marker(Some(CHATML), None, Some("<|im_end|>")), None);

        // Mistral-Instruct, which has no per-turn marker at all: the
        // assistant turn is closed by `</s>`, which IS the EOS, so there
        // is nothing to add. The old sniffer reached the same answer by
        // recognising none of its markers, which is the right answer for
        // the wrong reason -- give the same template a different EOS and
        // the derivation still finds the terminator.
        const MISTRAL: &str = "{% for m in messages %}{% if m.role == 'user' %}\
             [INST] {{ m.content }} [/INST]{% else %}{{ m.content }}</s>{% endif %}{% endfor %}";
        assert_eq!(marker(Some(MISTRAL), None, Some("</s>")), None);
        assert_eq!(
            marker(Some(MISTRAL), None, Some("<eos>")),
            Some("</s>".to_string())
        );

        // No template at all, so the builtin prints `user:` /
        // `assistant:` lines and a base model continues that pattern to
        // the token cap because it has no EOS for a turn it never saw.
        // OLMoE-1B-7B answered "Paris." correctly and then wrote the
        // next `user:` line itself for 512 tokens. The marker the
        // builtin prints is the stop, and it is derived too.
        // `chatml_tokens_present: false` is what makes this Plain: a
        // vocabulary with no `<|im_start|>` cannot be wrapped in ChatML.
        let plain =
            PromptTemplate::from_gguf_metadata(None, Some("olmoe"), false, false, None, None);
        assert_eq!(plain.end_of_turn(), Some("\nuser:"));
    }

    /// The advertised default is the gear a knob-less request renders
    /// in, server flags included: `-rea off` makes it `off`, and
    /// `--reasoning-effort high` makes it `high`. Without the flags the
    /// probed default stands.
    #[test]
    fn the_advertised_default_follows_the_server_flags() {
        // The toggle follows the user's turn, as Qwen3's does, which is
        // what llama.cpp's `supports_thinking` asks for.
        let toggle = "{{ messages[0].content }}<|assistant|>\
             {% if enable_thinking is false %}<think></think>{% endif %}";
        let flags = |v: Value| v.as_object().cloned().unwrap();
        let plain = PromptTemplate::with_default_kwargs(toggle, Map::new());
        let gears = plain.think_gears(false);
        assert_eq!(gears.supported, vec!["off", "on"]);
        assert_eq!(gears.default.as_deref(), Some("on"));

        let off =
            PromptTemplate::with_default_kwargs(toggle, flags(json!({"enable_thinking": false})));
        assert_eq!(off.think_gears(false).default.as_deref(), Some("off"));

        let graded = "{{ messages[0].content }}<|assistant|>\
             {% if enable_thinking %}<think>{% endif %}\
             {% if reasoning_effort %}\
               {% if reasoning_effort not in ['low','medium','high'] %}\
                 {{ raise_exception('bad effort') }}\
               {% endif %}[{{ reasoning_effort }}]\
             {% endif %}";
        let unflagged = PromptTemplate::with_default_kwargs(graded, Map::new());
        let gears = unflagged.think_gears(false);
        // No level renders the template's own thinking-on prompt (each
        // adds its bracket), so `on` names it and is the default.
        assert_eq!(gears.supported, vec!["off", "on", "low", "medium", "high"]);
        assert_eq!(gears.default.as_deref(), Some("on"));
        let high =
            PromptTemplate::with_default_kwargs(graded, flags(json!({"reasoning_effort": "high"})));
        assert_eq!(high.think_gears(false).default.as_deref(), Some("high"));
        let off =
            PromptTemplate::with_default_kwargs(graded, flags(json!({"enable_thinking": false})));
        assert_eq!(off.think_gears(false).default.as_deref(), Some("off"));

        // Thinking on with no effort is the `on` gear's render.
        let bare_on =
            PromptTemplate::with_default_kwargs(graded, flags(json!({"enable_thinking": true})));
        assert_eq!(bare_on.think_gears(false).default.as_deref(), Some("on"));

        // A flag that is not about thinking leaves the probe's answer.
        let unrelated =
            PromptTemplate::with_default_kwargs(toggle, flags(json!({"custom_var": 1})));
        assert_eq!(unrelated.think_gears(false).default.as_deref(), Some("on"));
    }

    /// The levels are probed at load, through the served template: one
    /// that raises on everything outside the OpenAI triple renders just
    /// those three distinctly, and ChatML renders none.
    #[test]
    fn the_effort_levels_are_probed_at_load() {
        let graded = "{% set allowed = ['low','medium','high'] %}\
             {% if reasoning_effort %}\
               {% if reasoning_effort not in allowed %}{{ raise_exception('bad effort') }}{% endif %}\
               E:{{ reasoning_effort }}\
             {% endif %}{{ messages[0].content }}";
        let tmpl = PromptTemplate::from_gguf_metadata(
            Some(graded),
            Some("qwen3"),
            false,
            true,
            None,
            None,
        );
        let profile = tmpl.efforts();
        assert_eq!(
            profile
                .levels
                .iter()
                .map(|e| e.as_str())
                .collect::<Vec<_>>(),
            vec!["low", "medium", "high"]
        );

        let inert = PromptTemplate::from_gguf_metadata(
            Some(CHATML),
            Some("qwen2"),
            false,
            true,
            None,
            None,
        );
        assert_eq!(*inert.efforts(), EffortProfile::inert());
    }

    /// Templates disagree about the key, so both are emitted. The
    /// DeepSeek/GLM lineage iterates `message.reasoning_content`, Qwen
    /// and gpt-oss `message.reasoning`; a template reads the one it
    /// does not know as undefined, so emitting both costs a key and
    /// loses nothing, while emitting one drops a replayed chain of
    /// thought on every checkpoint written against the other.
    #[test]
    fn a_replayed_chain_of_thought_reaches_a_template_under_both_spellings() {
        let mut m = msg("assistant", "the answer is 4");
        m.reasoning_content = Some("2 + 2".to_string());

        let json = message_json(&m, false);
        assert_eq!(json["reasoning_content"], "2 + 2");
        assert_eq!(json["reasoning"], "2 + 2");
        assert_eq!(json["thinking"], "2 + 2");
        assert_eq!(
            json["content"], "the answer is 4",
            "reasoning must never be folded into what the model said"
        );
    }

    /// A turn with a thought, text and a call keeps all three: LFM2.5 reads
    /// only `thinking`, and prints it beside the text. Harmony, which cannot,
    /// is `Reshape`'s to handle.
    #[test]
    fn a_tool_call_turn_with_visible_text_keeps_its_thought() {
        let mut m = msg("assistant", "checking the weather");
        m.reasoning_content = Some("I should call the tool".to_string());
        m.tool_calls = Some(vec![tool_call_in("get_weather", "{}")]);
        let json = message_json(&m, true);
        assert_eq!(json["content"], "checking the weather");
        for key in ["reasoning_content", "reasoning", "thinking"] {
            assert_eq!(json[key], "I should call the tool", "{key}");
        }
    }

    /// Empty is not absent. A template that opens the family's thinking
    /// markers on `if message.reasoning_content` would wrap them around
    /// nothing, so an empty string is skipped exactly like `None` --
    /// which also keeps a plain message's rendering byte-identical to
    /// what it was before the field existed.
    #[test]
    fn an_empty_or_absent_chain_of_thought_puts_no_key_in_front_of_a_template() {
        for empty in [None, Some(String::new())] {
            let mut m = msg("assistant", "hi");
            m.reasoning_content = empty;
            let json = message_json(&m, false);
            assert!(json.get("reasoning_content").is_none());
            assert!(json.get("reasoning").is_none());
            assert!(json.get("thinking").is_none());
        }
    }

    /// Both spellings are accepted on the way in, too. A client that
    /// received `reasoning` from `/v1/responses` or `/v1/messages` and
    /// replays the turn verbatim must not have it silently ignored
    /// because the chat surface spells the key the other way.
    #[test]
    fn a_replayed_turn_is_accepted_under_either_spelling_of_the_key() {
        for key in ["reasoning_content", "reasoning"] {
            let m: ChatMessage = serde_json::from_value(json!({
                "role": "assistant",
                "content": "4",
                key: "2 + 2",
            }))
            .expect("deserializes");
            assert_eq!(m.reasoning_content.as_deref(), Some("2 + 2"), "{key}");
        }
    }
}
