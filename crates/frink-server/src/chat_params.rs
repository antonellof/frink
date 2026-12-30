//! What one `/v1/chat/completions` body resolves to before anything
//! decodes: the prompt it renders, and the [`GenerationParams`] it runs
//! under.
//!
//! Split out of `lib.rs` under the "a new file beats a new section"
//! rule when the reasoning budget and the continuation default were
//! added, because both are properties of exactly this seam: the prompt
//! is where a trailing assistant message is continued (one rule for
//! every chat-shaped route), and the params are where the budget is
//! carried, refused for a family that cannot honour it, and keyed for
//! the response cache. The methods are `pub(crate)` so `/v1/messages`
//! and `/v1/responses`, which lower to the same request type, resolve
//! through the same functions rather than their own copies.

use crate::chat_template;
use crate::continuation;
use crate::generate::GenerationParams;
use std::sync::Arc;

use crate::off_worker::{off_worker, OffWorker};
use crate::policy;
use crate::reasoning_budget;
use crate::response_cache::{self, CacheKey};
use crate::tool_grammar;
use crate::{
    grammar_request, unsupported_feature, ApiError, ChatCompletionRequest, ChatMessage, ToolDef,
};

impl ChatCompletionRequest {
    /// The prompt this request decodes from: the history rendered
    /// whole, or continued from its last message -- when the caller
    /// asked for that by name, or by the server default when the last
    /// message is an assistant turn (`ContinueFinalMessage::resolve`).
    /// ONE call for every chat-shaped route -- both chat handlers,
    /// `/v1/messages`, `/v1/responses` and `count_tokens` -- so no two
    /// of them can disagree about what a trailing assistant message
    /// means.
    ///
    /// `tools` is a parameter rather than `self.tools` because the
    /// Responses route offers the template a narrowed list.
    /// `served_model` is the name `OutputPosture::resolve` will read the
    /// output with, so the continuation is written in the same family's
    /// markers the parser will look for.
    pub(crate) fn render_prompt(
        &self,
        history: &[ChatMessage],
        template: &chat_template::PromptTemplate,
        tools: &[ToolDef],
        kwargs: serde_json::Map<String, serde_json::Value>,
        served_model: &str,
    ) -> Result<crate::prompt_input::RenderedPrompt, ApiError> {
        // A message holding an image is rendered as its text with a
        // marker where the image was (`crate::media::take_images`), and
        // the decoded image rides with the render to the decode.
        let media_path = crate::media::media_path();
        let Some((history, media)) = crate::media::take_images(history, media_path.as_deref())?
        else {
            return self.render_text(history, template, tools, kwargs, served_model);
        };
        let rendered = self.render_text(&history, template, tools, kwargs, served_model)?;
        crate::media::attach(rendered, media)
    }

    fn render_text(
        &self,
        history: &[ChatMessage],
        template: &chat_template::PromptTemplate,
        tools: &[ToolDef],
        kwargs: serde_json::Map<String, serde_json::Value>,
        served_model: &str,
    ) -> Result<crate::prompt_input::RenderedPrompt, ApiError> {
        match self.continue_final_message.resolve(history) {
            None => {
                let hints =
                    !self.tools.is_empty() && crate::prompt_hint::enabled(self.prompt_hints);
                let hint = hints
                    .then(|| crate::prompt_hint::hint(self.tool_choice.as_ref()))
                    .flatten();
                crate::chat_prompt::hinted_prompt(history, template, tools, kwargs, hint.as_deref())
            }
            Some((mode, implied)) => continuation::prompt_continuing_final_message(
                history,
                template,
                tools,
                kwargs,
                template.reasoning_format(served_model),
                mode,
            )
            .map_err(|e| {
                if implied {
                    continuation::implied_by_default(e)
                } else {
                    e
                }
            }),
        }
    }

    /// Fallible because a constraint is compiled here: an unparseable
    /// grammar, or a `response_format` this server cannot honour, is a
    /// refusal rather than a request served without the constraint it
    /// asked for.
    pub(crate) fn generation_params(
        &self,
        off: &OffWorker,
        model: crate::sampling_knobs::SamplerModel<'_>,
        cap: crate::api_keys::PriorityCap,
    ) -> Result<GenerationParams, ApiError> {
        // The request's own constraint, else the server's `--grammar` /
        // `-j` (`crate::request_defaults`).
        let (grammar, grammar_type) = match grammar_request::for_request(
            off,
            self.grammar.as_deref(),
            self.response_format.as_ref(),
        )? {
            Some(own) => (
                Some(own),
                grammar_request::type_for(self.grammar.as_deref()),
            ),
            None => match model.request.chat_grammar(self.tools_active()) {
                Some((default, kind)) => (Some(default), kind),
                None => (None, grammar_request::GrammarType::User),
            },
        };
        let crate::unimplemented_fields::SharedParams {
            n,
            ranks_candidates,
            post_sampling_probs,
            priority,
            keep_special_tokens,
            truncate_prompt_tokens,
            token_mask,
            cache_salt,
        } = self.unimplemented.params(cap, model.request)?;
        Ok(GenerationParams {
            cache_salt,
            prompt_logprobs: None,
            // The prompt is prefilled once and the KV forked per
            // choice (`crate::generate`).
            // `best_of` decides how many are GENERATED, `n` how many
            // come back (`crate::best_of`).
            n,
            // Set by the STREAMING routes, which are the only ones whose
            // delivery order a client can observe (`crate::round_robin`).
            interleave_choices: false,
            // Scheduling hint only: orders batcher admission and
            // preemption, never what comes back. `None` is arrival order.
            priority,
            // `allowed_token_ids` and `bad_words`, both steering the
            // draw. The bad words are still STRINGS here; the layer
            // with the tokenizer resolves them (`run_generation_emit`).
            // The request's own, else `-l` and `--ignore-eos`'s bans.
            logit_bias: model.request.logit_bias(
                self.logit_bias.as_ref(),
                self.ignore_eos,
                "/v1/chat/completions",
            )?,
            keep_special_tokens,
            // Parsed below this seam, so written whatever `--special`.
            control_text: crate::control_text::ControlText::Written,
            truncate_prompt_tokens,
            token_mask,
            // Reporting costs the greedy fast path, so only a request
            // that will render them asks for them.
            reports: crate::token_probs::Reports::wanted(
                self.n_logprobs().is_ok_and(|n| n.is_some()) || ranks_candidates,
                post_sampling_probs,
            ),
            // Set by `generation_params_for_template`, which is the only
            // caller that knows the SERVED model name. Left `None` here
            // so a path that never resolves it reports the field absent
            // rather than claiming the model did not think.
            reasoning: None,
            max_tokens: self.output_budget(),
            sampling: self.sampling_params(model)?,
            seed: model.request.seed(self.seed),
            stop: self.effective_stop_sequences(),
            // Resolved by `run_generation_emit`, the layer that holds a
            // tokenizer: a request body names stop strings, and only
            // the model can say which of them are single tokens.
            stop_token_ids: Vec::new(),
            grammar,
            grammar_type,
            // Filled in by the handler that owns the request id --
            // the request body cannot name its own cancel token.
            cancel: None,
            serving: None,
            live: None,
            ignore_eos: model.request.ignore_eos(self.ignore_eos),
            // The number only; it is tokenized against the checkpoint
            // at `run_generation_emit`, beside `stop_token_ids`.
            reasoning_budget: reasoning_budget::ReasoningBudget::from_tokens(
                reasoning_budget::BudgetTokens::effective(self.reasoning_budget_tokens),
                self.reasoning_budget_message.as_deref(),
            ),
            // Resolved by the handler against the loaded adapters
            // (`crate::lora::resolve_request`), which the request body
            // cannot see.
            lora: None,
        })
    }

    /// Whether the thought of this request can be ended while it runs.
    pub(crate) fn controls_thought(&self) -> bool {
        self.reasoning_control == Some(true) && self.stream == Some(true)
    }

    /// Whether its grammar is the request's to choose
    /// ([`crate::off_worker::off_worker`]).
    pub(crate) fn is_constrained(&self) -> bool {
        self.grammar.is_some() || self.response_format.is_some() || !self.tools.is_empty()
    }

    /// [`Self::generation_params_for_template`] for the model a handler has
    /// pinned and the prompt it has rendered, off the async workers.
    pub(crate) async fn served_params(
        self: &Arc<Self>,
        active: &Arc<crate::ActiveModel>,
        prompt: &crate::prompt_input::RenderedPrompt,
        cap: crate::api_keys::PriorityCap,
    ) -> Result<GenerationParams, ApiError> {
        let (req, active) = (Arc::clone(self), Arc::clone(active));
        let reply = prompt.generation_prompt().to_string();
        off_worker(self.is_constrained(), move |off| {
            req.generation_params_for_template(
                off,
                &active.generative()?.chat_template(),
                active.name(),
                &reply,
                active.sampler_model(),
                cap,
            )
        })
        .await
    }

    /// Like [`Self::generation_params`], plus architecture-default stop
    /// strings (Gemma IT emits `<end_of_turn>` before `<eos>`) and, for a
    /// forced `tool_choice`, the grammar that makes it forced.
    ///
    /// `served_model` is the name of the checkpoint this generation will
    /// actually run against -- `active.name()`, the same string
    /// [`output::OutputPosture::resolve`] reads the answer back with, and
    /// NOT the `model` field of the request. The two can differ, and a
    /// grammar built for one wire format while the response is parsed in
    /// another would force a call this server then cannot read.
    ///
    /// `generation_prompt` is the rendered prompt's own
    /// ([`crate::prompt_input::RenderedPrompt::generation_prompt`]): the
    /// tail [`continuation`] writes for a continued message, so the
    /// grammar of the calls starts where that message stops.
    pub(crate) fn generation_params_for_template(
        &self,
        off: &OffWorker,
        template: &chat_template::PromptTemplate,
        served_model: &str,
        generation_prompt: &str,
        model: crate::sampling_knobs::SamplerModel<'_>,
        cap: crate::api_keys::PriorityCap,
    ) -> Result<GenerationParams, ApiError> {
        let mut params = self.generation_params(off, model, cap)?;
        // The served model, not the request's `model` field -- see this
        // function's doc. Same name `OutputPosture::resolve` reads the
        // answer back with, so the count and the split cannot disagree
        // about which family this checkpoint is.
        params.reasoning = template.reasoning_format(served_model);
        // Only a stream says the id a control request has to name.
        if self.controls_thought() {
            params.reasoning_budget = params.reasoning_budget.controllable(params.reasoning);
        }
        // A budget the served family cannot honour is a 501 here, before
        // any prompt is rendered, and by name: the same rule the
        // tokenizer seam applies, so the two cannot disagree about
        // which families those are.
        if params.reasoning_budget.needs_vocab_logits() {
            if let Some(why) = reasoning_budget::ReasoningBudget::unsupported_for(params.reasoning)
            {
                return Err(unsupported_feature(&why));
            }
        }
        // `reasoning_format: "none"` on a channel grammar: refused by
        // name before rendering, as the budget is above.
        if self.reasoning_format == Some(crate::reasoning_format::RequestReasoningFormat::None) {
            if let Some(why) = crate::reasoning_format::unsupported_none_for(params.reasoning) {
                return Err(unsupported_feature(&why));
            }
        }
        // A `response_format` on Inkling: upstream writes the schema
        // INTO its block grammar (thinking blocks, then one text block
        // holding the JSON), and this server's output grammar applies
        // from the first token, where it would forbid the header every
        // Inkling block opens with and the reply would read back empty.
        // So does Muse, whose answer has a header too.
        let headed = params.reasoning.filter(|format| {
            use policy::parser::ReasoningFormat::{Inkling, MuseGlimmer};
            matches!(format, Inkling | MuseGlimmer)
        });
        if let (Some(format), Some(_), grammar_request::GrammarType::OutputFormat) =
            (headed, &params.grammar, params.grammar_type)
        {
            return Err(unsupported_feature(&format!(
                "response_format (or the server's -j / --json-schema) is not implemented for \
                 the {} chat format: llama.cpp writes the schema into the grammar of the whole \
                 turn (an answer with a header, after the thoughts), which this server's output \
                 grammar does not. Ask for JSON in the prompt instead.",
                format.as_str()
            )));
        }
        if let Some(stop) = template.end_of_turn() {
            if !params.stop.iter().any(|s| s == stop) {
                params.stop.push(stop.to_string());
            }
        }
        if self.tools_active() && !self.stops_at_a_call(template, served_model) {
            params.stop = self.stop_under_call_grammar(template);
        }
        if let Some(forced) = self.forced_tool_choice()? {
            // `validate_supported_fields` has already refused the
            // combinations that would put two constraints on one
            // generation, so there is nothing here to overwrite.
            // The format the reply is READ in, the template's when it
            // names one: a grammar for any other would force a call
            // this server then reads as text.
            let layout = template.auto_calls();
            let parallel = match layout {
                Some(layout) => layout.parallel(self.parallel_tool_calls),
                None => self.parallel_tool_calls == Some(true),
            };
            let format = template.tool_call_format(served_model);
            params.grammar = Some(tool_grammar::build(
                off,
                forced,
                &self.tool_specs(),
                format,
                layout,
                parallel,
                generation_prompt,
            )?);
            params.grammar_type = grammar_request::GrammarType::ToolCalls;
            if format == policy::parser::ToolCallFormat::Qwen3Coder {
                params.stop = self.stop_under_call_grammar(template);
            }
        } else if let (true, None, Some(auto)) =
            (self.tools_active(), &params.grammar, template.auto_calls())
        {
            // `auto`, as llama-server runs it. A request that states a
            // constraint of its own keeps that one.
            let parallel = auto.parallel(self.parallel_tool_calls);
            params.grammar = tool_grammar::auto::build(
                off,
                auto,
                &self.tool_specs(),
                parallel,
                generation_prompt,
            )?;
            if params.grammar.is_some() {
                params.grammar_type = grammar_request::GrammarType::ToolCalls;
                if parallel || auto.format() == policy::parser::ToolCallFormat::Qwen3Coder {
                    params.stop = self.stop_under_call_grammar(template);
                }
            }
        }
        Ok(params)
    }

    /// Whether `</tool_call>` ends the turn. It is this server's own stop:
    /// llama.cpp has none. It stays where a turn makes one Hermes call,
    /// and where the template shows no tools, so that the prompt is this
    /// server's and asks for one. Anywhere else it would cut a turn at
    /// its first call, take the only mark of a whole GLM call, or end one
    /// inside an argument that holds the text.
    fn stops_at_a_call(
        &self,
        template: &chat_template::PromptTemplate,
        served_model: &str,
    ) -> bool {
        if !template.handles_tools() {
            return true;
        }
        let parallel = match template.auto_calls() {
            Some(layout) => layout.parallel(self.parallel_tool_calls),
            None => self.parallel_tool_calls != Some(false),
        };
        !parallel
            && template.tool_call_format(served_model) == policy::parser::ToolCallFormat::Qwen25
    }

    /// The stop strings of a turn whose grammar ends its calls: without
    /// `</tool_call>`, which would end the turn at the first call, or
    /// inside a Qwen3-Coder argument that holds that text.
    fn stop_under_call_grammar(&self, template: &chat_template::PromptTemplate) -> Vec<String> {
        let mut stop = self.stop_sequences();
        if let Some(end) = template.end_of_turn() {
            if !stop.iter().any(|s| s == end) {
                stop.push(end.to_string());
            }
        }
        stop
    }

    /// A request only has a deterministic outcome -- and therefore is
    /// only safe to serve from or populate into the whole-response
    /// cache -- when it RESOLVED to greedy decode (temperature <= 0) or
    /// its seed is fixed, by the request or by `-s`. Anything else must
    /// always regenerate: a "cache hit" for an unseeded sampled request
    /// would silently replay one random draw forever, defeating the
    /// purpose of sampling and surprising any client expecting fresh
    /// output per call.
    ///
    /// The resolved temperature, not the request's field: a request with
    /// no `temperature` samples under `--temp` or the GGUF's
    /// `general.sampling.temp` (`crate::sampling_defaults`), and reading
    /// the field alone would cache that draw as if it were greedy.
    pub(crate) fn is_cacheable(&self, params: &GenerationParams, fixed_seed: Option<u64>) -> bool {
        // A request that asked for logprobs must MISS and must not
        // store: `CachedCompletion` holds text and finish reasons, not
        // distributions, so replaying an entry for it would answer a
        // logprobs request with no logprobs and a 200 -- the
        // silent-wrong class. Making it uncacheable is the honest
        // answer while the entry cannot carry them; storing them is a
        // row of its own, and the note is on `CachedCompletion`.
        //
        // `n_logprobs` rather than the raw fields, so this and the
        // renderer cannot disagree about what "asked for logprobs"
        // means.
        if self.n_logprobs().is_ok_and(|n| n.is_some()) {
            return false;
        }
        params.sampling.temperature <= 0.0 || fixed_seed.is_some()
    }

    /// The cache key for this request under the parameters it will
    /// actually be generated with.
    ///
    /// `params` is taken rather than rebuilt because the RESOLVED
    /// parameters are the only honest thing to key on: this function
    /// used to re-state a handful of the request's fields, complete with
    /// its own copy of every `unwrap_or` default, and then keyed on a
    /// configuration that was only nearly the one that ran. Three fields
    /// of that hand-written list were simply missing (#35).
    ///
    /// `params` must be the ones from
    /// [`Self::generation_params_for_template`], not
    /// [`Self::generation_params`]: the template's end-of-turn stop and
    /// a forced `tool_choice`'s grammar are added there, and both change
    /// the answer. `fixed_seed` is the request's seed, else `-s`
    /// (`RequestDefaults::fixed_seed`): the one the run used.
    pub(crate) fn cache_key(
        &self,
        load: crate::loaded::LoadId,
        prompt: &str,
        params: &GenerationParams,
        fixed_seed: Option<u64>,
    ) -> CacheKey {
        CacheKey {
            load,
            prompt: prompt.to_string(),
            generation: response_cache::generation_key(params),
            seed: fixed_seed,
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::chat_template;
    use crate::ChatCompletionRequest;
    use axum::http::StatusCode;

    fn chat_request(value: serde_json::Value) -> ChatCompletionRequest {
        serde_json::from_value(value).expect("request")
    }

    /// The reasoning split is resolved from the SERVED model, and it is
    /// what decides whether `usage.completion_tokens_details` exists at
    /// all. Resolved from the request's `model` field instead, a client
    /// naming an alias would silently get no count -- and `None` here is
    /// indistinguishable on the wire from "this model did not think",
    /// which is the confusion #120 is about.
    #[test]
    fn the_reasoning_split_is_resolved_from_the_served_model_not_the_request() {
        let req = chat_request(serde_json::json!({
            // Deliberately a name that infers NOTHING, so a pass can only
            // come from the served name below.
            "model": "some-alias",
            "messages": [{"role": "user", "content": "hi"}],
        }));
        let template = chat_template::PromptTemplate::plain();

        let thinks = req
            .generation_params_for_template(
                crate::off_worker::OffWorker::TEST,
                &template,
                "Qwen3-8B",
                "",
                crate::sampling_knobs::SamplerModel::absent(),
                crate::api_keys::PriorityCap::NONE,
            )
            .expect("params");
        assert!(
            thinks.reasoning.is_some(),
            "a thinking checkpoint must carry its format into generation"
        );

        let plain = req
            .generation_params_for_template(
                crate::off_worker::OffWorker::TEST,
                &template,
                "Llama-3.2-1B-Instruct",
                "",
                crate::sampling_knobs::SamplerModel::absent(),
                crate::api_keys::PriorityCap::NONE,
            )
            .expect("params");
        assert!(
            plain.reasoning.is_none(),
            "a checkpoint with no reasoning format must carry none, so the \
             usage field stays absent rather than becoming a zero"
        );
    }

    /// Each grammar is tagged with where it came from, because that
    /// decides whether it waits for the reasoning block (#680): the
    /// caller's GBNF does not, a `response_format` schema and a forced
    /// tool call do, and JSON mode does with no grammar at all.
    ///
    /// Sabotage: tagging the forced tool grammar `OutputFormat` fails the
    /// third row.
    #[test]
    fn a_grammar_says_whether_it_waits_for_the_reasoning_block() {
        use crate::grammar_request::GrammarType;
        let template = chat_template::PromptTemplate::plain();
        let base = || {
            serde_json::json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
            })
        };
        let resolve = |extra: serde_json::Value| {
            let mut body = base();
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            chat_request(body)
                .generation_params_for_template(
                    crate::off_worker::OffWorker::TEST,
                    &template,
                    "Qwen3-8B",
                    "",
                    crate::sampling_knobs::SamplerModel::absent(),
                    crate::api_keys::PriorityCap::NONE,
                )
                .expect("params")
        };
        let user = resolve(serde_json::json!({"grammar": "root ::= \"a\""}));
        assert_eq!(user.grammar_type, GrammarType::User);
        assert!(!user.constraint_waits_for_reasoning());

        let schema = resolve(serde_json::json!({"response_format": {
            "type": "json_schema",
            "json_schema": {"name": "x", "schema": {"type": "object"}},
        }}));
        assert_eq!(schema.grammar_type, GrammarType::OutputFormat);
        assert!(schema.constraint_waits_for_reasoning());

        let forced = resolve(serde_json::json!({
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            "tool_choice": "required",
        }));
        assert_eq!(forced.grammar_type, GrammarType::ToolCalls);
        assert!(forced.constraint_waits_for_reasoning());

        let json_mode = resolve(serde_json::json!({"response_format": {"type": "json_object"}}));
        assert!(json_mode.constraint_waits_for_reasoning());
    }

    /// On an Inkling template, under a name that says nothing about it:
    /// a forced call is written in Inkling's block (the format the reply
    /// is read in, from the template), and a `response_format` is
    /// refused by name rather than served as a grammar that forbids the
    /// header every block opens with.
    ///
    /// Sabotage: build the forced grammar from `ToolCallFormat::infer`
    /// again; the Llama 3 grammar it picks for "oracle" rejects the
    /// Inkling call and the first assert goes red.
    #[test]
    fn an_inkling_template_forces_its_own_call_block_and_refuses_response_format() {
        let template = chat_template::PromptTemplate::as_served(
            include_str!("../tests/llama_renders/thinkingmachines-Inkling-2-Small.jinja"),
            "",
            "",
            serde_json::Map::new(),
        );
        let params = |extra: serde_json::Value| {
            let mut body = serde_json::json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
            });
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            chat_request(body).generation_params_for_template(
                crate::off_worker::OffWorker::TEST,
                &template,
                "oracle",
                "",
                crate::sampling_knobs::SamplerModel::absent(),
                crate::api_keys::PriorityCap::NONE,
            )
        };
        let forced = params(serde_json::json!({
            "tools": [{"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}}],
            "tool_choice": "required",
        }))
        .expect("params");
        let mut grammar = (**forced.grammar.as_ref().expect("a forced grammar")).clone();
        grammar
            .accept_token(
                0,
                b"<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{}}<|end_message|>",
            )
            .expect("the Inkling call block is the forced call");
        assert!(grammar.allows_eog());

        let Err((status, axum::Json(body))) = params(serde_json::json!({
            "response_format": {"type": "json_object"},
        })) else {
            panic!("response_format on inkling must be refused");
        };
        assert_eq!(status, axum::http::StatusCode::NOT_IMPLEMENTED);
        assert!(body.to_string().contains("inkling"), "{body}");
    }

    /// Muse's answer has a header an output grammar does not write.
    ///
    /// Sabotage: leave `MuseGlimmer` out of the refusal; red.
    #[test]
    fn a_muse_template_refuses_response_format() {
        let template = chat_template::PromptTemplate::as_served(
            include_str!("../tests/llama_grammars/muse-glimmer-1.5.jinja"),
            "",
            "",
            serde_json::Map::new(),
        );
        let refused = chat_request(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "response_format": {"type": "json_object"},
        }))
        .generation_params_for_template(
            crate::off_worker::OffWorker::TEST,
            &template,
            "oracle",
            "",
            crate::sampling_knobs::SamplerModel::absent(),
            crate::api_keys::PriorityCap::NONE,
        );
        let Err((status, axum::Json(body))) = refused else {
            panic!("response_format on Muse must be refused");
        };
        assert_eq!(status, axum::http::StatusCode::NOT_IMPLEMENTED);
        assert!(body.to_string().contains("muse_glimmer"), "{body}");
    }

    /// The request-level half of `continuation`: the field reaches the
    /// render, and the family is taken from the SERVED model, the same
    /// name the output parser reads. A trailing assistant turn WITHOUT
    /// the field is continued too -- llama.cpp's server default
    /// (`server-common.cpp:1046-1056`) -- and `false` is the one way a
    /// request renders it as history plus a fresh turn.
    #[test]
    fn continue_final_message_reaches_the_render_under_the_served_models_family() {
        let r1 = chat_template::PromptTemplate::from_gguf_metadata(
            Some("{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}{% if add_generation_prompt %}<|assistant|><think>\n{% endif %}"),
            Some("qwen2"),
            false,
            true,
            None,
            None,
        );
        let body = serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "why"},
                {"role": "assistant", "content": "", "reasoning_content": "Let me"},
            ],
        });
        let mut closed = body.clone();
        closed["continue_final_message"] = serde_json::json!(false);
        let plain = chat_request(closed);
        let prompt = plain
            .render_prompt(
                &plain.messages,
                &r1,
                &plain.tools,
                serde_json::Map::new(),
                "DeepSeek-R1-Distill",
            )
            .expect("renders");
        assert_eq!(
            prompt.text(),
            "<|user|>why<|assistant|><|assistant|><think>\n"
        );

        let implied = chat_request(body.clone());
        let prompt = implied
            .render_prompt(
                &implied.messages,
                &r1,
                &implied.tools,
                serde_json::Map::new(),
                "DeepSeek-R1-Distill",
            )
            .expect("renders");
        assert_eq!(
            prompt.text(),
            "<|user|>why<|assistant|><think>Let me",
            "a trailing assistant message is continued by default"
        );

        let mut continued = body;
        continued["continue_final_message"] = serde_json::json!(true);
        let req = chat_request(continued);
        let prompt = req
            .render_prompt(
                &req.messages,
                &r1,
                &req.tools,
                serde_json::Map::new(),
                "DeepSeek-R1-Distill",
            )
            .expect("renders");
        assert_eq!(prompt.text(), "<|user|>why<|assistant|><think>Let me");
        // Under a served model with no reasoning family the same body
        // is a refusal, not a guess. The family comes from the name OR
        // the template, so the template here must be silent about
        // thinking too: `r1`'s opens `<think>` itself and would (rightly)
        // imply the parser for any name.
        let bare = chat_template::PromptTemplate::from_gguf_metadata(
            Some("{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}{% if add_generation_prompt %}<|assistant|>{% endif %}"),
            Some("llama"),
            false,
            true,
            None,
            None,
        );
        let (status, _) = req
            .render_prompt(
                &req.messages,
                &bare,
                &req.tools,
                serde_json::Map::new(),
                "Llama-3.2-3B",
            )
            .expect_err("no family to write the thought in");
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        // The same refusal reached by DEFAULT names the way out, because
        // the caller never asked for a continuation by name.
        let (status, body) = implied
            .render_prompt(
                &implied.messages,
                &bare,
                &implied.tools,
                serde_json::Map::new(),
                "Llama-3.2-3B",
            )
            .expect_err("no family to write the thought in");
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert!(body.0["error"]["message"]
            .as_str()
            .unwrap()
            .contains("--no-prefill-assistant"));
    }

    /// `reasoning_budget_message` rides with the number to the seam
    /// that tokenizes it (`server-common.cpp:1529`).
    #[test]
    fn a_reasoning_budget_message_reaches_the_generation() {
        use crate::reasoning_budget::ReasoningBudget;
        let req = chat_request(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_budget_tokens": 8,
            "reasoning_budget_message": "time is up",
        }));
        let params = req
            .generation_params_for_template(
                crate::off_worker::OffWorker::TEST,
                &chat_template::PromptTemplate::plain(),
                "DeepSeek-R1-Distill-Qwen-1.5B",
                "",
                crate::sampling_knobs::SamplerModel::absent(),
                crate::api_keys::PriorityCap::NONE,
            )
            .expect("params");
        assert!(
            matches!(
                &params.reasoning_budget,
                ReasoningBudget::Requested(8, Some(m)) if &**m == "time is up"
            ),
            "{:?}",
            params.reasoning_budget
        );
    }

    /// llama.cpp's budget field, under both of its spellings, reaches
    /// the generation as a `Requested` number: the tokenizer seam turns
    /// it into a plan, and the sampler refuses to run without one.
    /// `-1` and absence are `Unrestricted`, which builds no machine
    /// (`common/sampling.cpp:316`). An out-of-range value is a 400 at
    /// deserialization, naming the field (`arg.cpp:3611`,
    /// `server-schema.cpp:384`).
    #[test]
    fn a_reasoning_budget_reaches_the_generation_under_both_spellings() {
        use crate::reasoning_budget::ReasoningBudget;
        let template = chat_template::PromptTemplate::plain();
        for key in ["reasoning_budget_tokens", "thinking_budget_tokens"] {
            let req = chat_request(serde_json::json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                key: 2000,
            }));
            req.validate_supported_fields(crate::off_worker::OffWorker::TEST)
                .expect("accepted");
            let params = req
                .generation_params_for_template(
                    crate::off_worker::OffWorker::TEST,
                    &template,
                    "DeepSeek-R1-Distill-Qwen-1.5B",
                    "",
                    crate::sampling_knobs::SamplerModel::absent(),
                    crate::api_keys::PriorityCap::NONE,
                )
                .expect("params");
            assert!(
                matches!(
                    params.reasoning_budget,
                    ReasoningBudget::Requested(2000, None)
                ),
                "{key}: {:?}",
                params.reasoning_budget
            );
            assert!(
                params.needs_vocab_logits(),
                "{key}: forcing the closer needs every logit, so the device argmax fold is off"
            );
        }
        for value in [None, Some(-1)] {
            let mut body = serde_json::json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
            });
            if let Some(v) = value {
                body["reasoning_budget_tokens"] = serde_json::json!(v);
            }
            let req = chat_request(body);
            let params = req
                .generation_params_for_template(
                    crate::off_worker::OffWorker::TEST,
                    &template,
                    "DeepSeek-R1-Distill-Qwen-1.5B",
                    "",
                    crate::sampling_knobs::SamplerModel::absent(),
                    crate::api_keys::PriorityCap::NONE,
                )
                .expect("params");
            assert!(
                matches!(params.reasoning_budget, ReasoningBudget::Unrestricted),
                "{value:?}"
            );
        }
        let Err(err) = serde_json::from_value::<ChatCompletionRequest>(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_budget_tokens": -2,
        })) else {
            panic!("below -1 is out of llama.cpp's range");
        };
        assert!(err.to_string().contains("reasoning_budget_tokens"), "{err}");
    }

    /// A budget on a channel-grammar family is a 501 by name before any
    /// prompt is rendered; on a plain checkpoint it is vacuous
    /// (llama.cpp builds no sampler without thinking tags,
    /// `server-common.cpp:1134`).
    #[test]
    fn a_reasoning_budget_on_a_channel_grammar_is_refused_before_rendering() {
        let template = chat_template::PromptTemplate::plain();
        let req = chat_request(serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_budget_tokens": 0,
        }));
        let Err((status, body)) = req.generation_params_for_template(
            crate::off_worker::OffWorker::TEST,
            &template,
            "gpt-oss-20b",
            "",
            crate::sampling_knobs::SamplerModel::absent(),
            crate::api_keys::PriorityCap::NONE,
        ) else {
            panic!("harmony has no closer to force");
        };
        assert_eq!(status, StatusCode::NOT_IMPLEMENTED);
        assert!(body.0["error"]["message"]
            .as_str()
            .unwrap()
            .contains("reasoning_budget_tokens"));
        req.generation_params_for_template(
            crate::off_worker::OffWorker::TEST,
            &template,
            "Llama-3.2-1B-Instruct",
            "",
            crate::sampling_knobs::SamplerModel::absent(),
            crate::api_keys::PriorityCap::NONE,
        )
        .expect("no thought to bound");
    }
}
