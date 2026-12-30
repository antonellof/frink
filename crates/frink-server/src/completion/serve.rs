//! The one serving path behind llama.cpp's `/completion` and `/infill`.
//!
//! Upstream hands both routes to `handle_completions_impl`
//! (`tools/server/server-context.cpp`): `/infill` assembles its prompt
//! and then IS a completion, with the same options, the same response
//! object and the same stream. So this module is that function once,
//! taking the prompt as a parameter, and the two handlers differ only in
//! how they build it (ADR 0004).

use std::convert::Infallible;
use std::sync::Arc;

use axum::response::sse::{Event, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_util::StreamExt;

use super::wire::{final_body, frame, partial_body};
use super::{Budget, CompletionRequest};
use crate::attribution::Attribution;
use crate::decode_task::{self, DecodeHandles};
use crate::generate::GenerationParams;
use crate::prompt_input::{Prompt, RenderedPrompt};
use crate::{sse, stats, unsupported_feature, ActiveModel, ApiError, AppState};

/// What the decode prefills, and what the response echoes as `prompt`.
///
/// Ids on both routes, so the echo is a statement about exactly what
/// was prefilled. Upstream's `prompt` is never the request's text: it
/// is `slot.task->tokens.detokenize(ctx_tgt, true)`
/// (`server-context.cpp:2425`), the prompt's ids rendered back with the
/// BOS and every special written out and the vocabulary's own spacing
/// rules applied ([`crate::Model::render`]). The two differ whenever
/// tokenization is not a round trip (#731).
///
/// A prompt with images is its text and images ([`crate::media`] makes
/// the rows), and echoes its text ids alone: `detokenize` skips an
/// image's null tokens (`server-common.cpp:835`).
pub(crate) struct CompletionPrompt {
    input: Input,
    /// The cache rows it takes, every image's included.
    rows: usize,
    echo: String,
}

enum Input {
    Ids(Vec<usize>),
    Media(RenderedPrompt),
}

impl CompletionPrompt {
    /// `/completion`'s text, tokenized as the decode would tokenize it
    /// (`tokenize_input_prompts(..., add_special = true, parse_special
    /// = true)` upstream, [`Prompt::Text`] here).
    pub(crate) fn text(model: &crate::Model, text: &str) -> Self {
        Self::ids(model, Prompt::Text(text).tokens(model, model.bos_id()))
    }

    /// Ids a route already assembled (`/infill`), prefilled as given.
    pub(crate) fn ids(model: &crate::Model, ids: Vec<usize>) -> Self {
        CompletionPrompt {
            rows: ids.len(),
            echo: model.render(&ids),
            input: Input::Ids(ids),
        }
    }

    /// `/completion`'s `prompt_string` with its `multimodal_data`.
    pub(crate) fn media(
        model: &crate::Model,
        text: &str,
        data: &serde_json::Value,
    ) -> Result<Self, ApiError> {
        let rendered = crate::media::raw_prompt(model, text, data)?;
        let size = crate::media::prompt_size(model, Prompt::Chat(&rendered))
            .map_err(crate::decode_error_response)?;
        Ok(CompletionPrompt {
            rows: size.rows,
            echo: model.render(&size.text_ids),
            input: Input::Media(rendered),
        })
    }

    /// Describes the prompt `truncate_prompt_tokens` will leave of this
    /// one: what is echoed, and what `n_predict: -1` is measured against.
    /// The decode makes the cut (`Prompt::cut`), and refuses it for a
    /// prompt with an image.
    fn will_keep(&mut self, model: &crate::Model, k: usize) {
        if let Input::Ids(ids) = &self.input {
            let kept = crate::prompt_input::last_tokens(ids, k);
            self.rows = kept.len();
            self.echo = model.render(kept);
        }
    }

    fn echo(&self) -> &str {
        &self.echo
    }
}

impl<'a> From<&'a CompletionPrompt> for Prompt<'a> {
    fn from(prompt: &'a CompletionPrompt) -> Self {
        match &prompt.input {
            Input::Ids(ids) => Prompt::Ids(ids),
            Input::Media(rendered) => Prompt::Chat(rendered),
        }
    }
}

/// The request's bookkeeping, taken when it arrived so the timings and
/// the ring cover the route's own work as well as the decode.
pub(crate) struct Arrival {
    pub(crate) request_id: String,
    pub(crate) started: std::time::Instant,
    pub(crate) attribution: Attribution,
    /// Whichever path the client called: `/completion` and
    /// `/completions` share a handler.
    pub(crate) route: String,
}

impl Arrival {
    pub(crate) fn now(
        state: &AppState,
        matched: Option<&axum::extract::MatchedPath>,
        headers: &axum::http::HeaderMap,
        fallback: &str,
    ) -> Self {
        Arrival {
            request_id: frink_api::next_request_id(),
            started: std::time::Instant::now(),
            attribution: Attribution::of(state, headers),
            route: matched
                .map(|m| m.as_str().to_string())
                .unwrap_or_else(|| fallback.to_string()),
        }
    }
}

/// Generate `prompt` under `req`'s options and answer in llama.cpp's
/// native shape, buffered or streamed. `req` has been validated.
pub(crate) async fn serve(
    state: Arc<AppState>,
    active: Arc<ActiveModel>,
    handles: DecodeHandles,
    req: Arc<CompletionRequest>,
    mut prompt: CompletionPrompt,
    arrival: Arrival,
) -> Result<Response, ApiError> {
    let checked = Arc::clone(&req);
    let own =
        crate::off_worker::off_worker(req.is_constrained(), move |off| checked.constraint(off))
            .await?;
    let defaults = active.sampler_model();
    // The request's `grammar` / `json_schema`, else the server's
    // `--grammar` / `-j` (`crate::request_defaults`).
    let (grammar, grammar_type) = match own {
        // No reasoning format on a raw completion, so the type gates
        // nothing here; stated for what it is (`json_schema` is
        // upstream's OUTPUT_FORMAT, `grammar` its USER).
        Some(own) if req.json_schema.is_some() => {
            (Some(own), crate::grammar_request::GrammarType::OutputFormat)
        }
        Some(own) => (Some(own), crate::grammar_request::GrammarType::User),
        None => defaults.request.completion_grammar().map_or(
            (None, crate::grammar_request::GrammarType::User),
            |(g, kind)| (Some(g), kind),
        ),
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
    } = req
        .unimplemented
        .params(arrival.attribution.priority_cap, defaults.request)?;
    if let Some(k) = truncate_prompt_tokens {
        prompt.will_keep(handles.model(), k);
    }
    let mut params = GenerationParams {
        cache_salt,
        prompt_logprobs: None,
        // `n_probs` is refused by name (`completion::mod`), and so are `n`
        // and `best_of` (`crate::unimplemented_fields`): this answer has no
        // array to return several in.
        reports: crate::token_probs::Reports::wanted(ranks_candidates, post_sampling_probs),
        n,
        // Set by the STREAMING routes, which are the only ones whose
        // delivery order a client can observe (`crate::round_robin`).
        interleave_choices: false,
        // Scheduling hint only: orders batcher admission and preemption,
        // never what comes back. `None` is arrival order.
        priority,
        // The request's own, else `-l` and `--ignore-eos`'s bans.
        logit_bias: defaults.request.logit_bias(
            req.logit_bias.as_ref(),
            req.ignore_eos,
            "/completion",
        )?,
        keep_special_tokens,
        control_text: crate::control_text::ControlText::raw(keep_special_tokens),
        truncate_prompt_tokens,
        token_mask,
        // This endpoint returns the text verbatim and never splits a
        // reasoning block out of it, so counting one would describe a
        // split that did not happen.
        reasoning: None,
        max_tokens: 0,
        sampling: req
            .sampling_knobs()?
            .resolve(defaults)
            .map_err(|e| e.refusal("/completion"))?,
        seed: req.seed(defaults.request),
        stop: req.stop.clone().unwrap_or_default(),
        grammar,
        grammar_type,
        stop_token_ids: Vec::new(),
        cancel: None,
        serving: None,
        live: None,
        ignore_eos: defaults.request.ignore_eos(req.ignore_eos),
        // A raw completion has no reasoning format (`reasoning: None`
        // above), so there is no block for a budget to bound.
        reasoning_budget: crate::reasoning_budget::ReasoningBudget::Unrestricted,
        lora: crate::lora::resolve_request(handles.model(), req.lora.as_deref())?,
    };
    params.max_tokens = match req.budget()? {
        Budget::Fixed(n) => n,
        // `-1` means "until the context is full", so it needs a context
        // to be full of. Resolving it against the ceiling is the only
        // reading that is not an invention: the prompt is tokenized
        // with the model's own tokenizer, and what is left of the
        // ceiling is the budget.
        Budget::UntilContextFull => {
            let limit = active
                .ceiling
                .as_ref()
                .and_then(|c| c.limit())
                .ok_or_else(|| {
                    unsupported_feature(
                        "`n_predict: -1` means \"generate until the context is full\", and this \
                         server has no context ceiling for the loaded model to be full of -- it \
                         could not be priced at load (see the startup log). Send an explicit \
                         n_predict, or set FRINK_CB_MAX_CONTEXT so -1 has a bound. Note that \
                         an ABSENT n_predict is -1 too: that is llama.cpp's default, and this \
                         server does not quietly substitute a smaller one",
                    )
                })?;
            limit.saturating_sub(prompt.rows)
        }
    };

    let model_name = handles.model().name().to_string();
    if req.wants_stream() {
        return stream(state, handles, params, prompt, model_name, arrival).await;
    }

    let echo = prompt.echo().to_string();
    let produced = decode_task::buffered(handles, prompt, params.clone()).await?;
    let usage = produced.usage;
    // Choice 0: this wire has no `n`, and `crate::unimplemented_fields`
    // refuses the field.
    let one = produced
        .choices
        .into_iter()
        .next()
        .expect("a generation produces at least one choice");
    let (finish, content) = (one.finish, one.text);

    state.record_request(stats::Record {
        request_id: &arrival.request_id,
        route: &arrival.route,
        model: Some(model_name.clone()),
        status: 200,
        stream: false,
        duration_ms: arrival.started.elapsed().as_millis() as u64,
        usage: Some(&usage),
        attribution: &arrival.attribution,
    });
    Ok(Json(final_body(
        &content,
        &finish,
        &usage,
        &params,
        &model_name,
        &echo,
    ))
    .into_response())
}

/// The native stream: `data: <partial>` per token, then the same
/// terminal object the buffered response returns with `"stop": true`,
/// and **no `[DONE]`** -- upstream terminates the native stream with
/// nothing at all (`server-context.cpp:4285-4291`, where only the
/// OpenAI dialects get the sentinel). A client waiting for `[DONE]`
/// here would hang, and one that got it would try to parse it as JSON.
async fn stream(
    state: Arc<AppState>,
    handles: DecodeHandles,
    mut params: GenerationParams,
    prompt: CompletionPrompt,
    model_name: String,
    arrival: Arrival,
) -> Result<Response, ApiError> {
    let Arrival {
        request_id,
        started,
        attribution,
        route,
    } = arrival;
    // The same two-tier cancellation the other streams have: the guard
    // rides with the generation task and deregisters however that task
    // ends, panic included.
    let (cancel_token, cancel_guard) = state.cancels.register(&request_id);
    params.cancel = Some(cancel_token.clone());
    let stats_state = Arc::clone(&state);
    let stats_request_id = request_id.clone();

    let (tx, mut rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
    let (refuse, refused) = tokio::sync::oneshot::channel();
    // A partial with empty content: a concatenating client adds nothing
    // and the transport sees traffic. See `sse::with_keepalive` for why
    // this is a data frame rather than an SSE comment.
    let keepalive = sse::keepalive_event(&partial_body(""));

    let gone = crate::cancel::cancel_when_gone(&tx, &cancel_token);
    tokio::task::spawn_blocking(move || {
        let _cancel_guard = cancel_guard;
        let _gone = gone;
        let orphan = sse::orphan_timeout_from_env();
        let send = |event: Event| {
            if sse::send_or_orphan(&tx, Ok(event), orphan).is_err() {
                // The reader is gone or has stopped reading, and this
                // stream keeps no replay buffer, so there is nothing
                // left to generate for.
                cancel_token.cancel();
            }
        };
        let mut started_answer = false;
        let result = handles.run_emit((&prompt).into(), &params, |_choice, chunk| {
            if !chunk.is_empty() {
                started_answer = true;
                send(frame(&partial_body(chunk)));
            }
        });
        match result {
            // Streaming, so exactly one choice.
            Ok(generated) => {
                let usage = generated.usage;
                let one = generated
                    .choices
                    .into_iter()
                    .next()
                    .expect("a generation produces at least one choice");
                let (finish, content) = (one.finish, one.text);
                stats_state.record_request(stats::Record {
                    request_id: &stats_request_id,
                    route: &route,
                    model: Some(model_name.clone()),
                    status: 200,
                    stream: true,
                    duration_ms: started.elapsed().as_millis() as u64,
                    usage: Some(&usage),
                    attribution: &attribution,
                });
                send(frame(&final_body(
                    &content,
                    &finish,
                    &usage,
                    &params,
                    &model_name,
                    prompt.echo(),
                )));
            }
            Err(e) => {
                tracing::warn!("decode error on streamed completion {stats_request_id}: {e}");
                let error = crate::decode_error_response(e);
                stats_state.record_request(stats::Record {
                    request_id: &stats_request_id,
                    route: &route,
                    model: Some(model_name.clone()),
                    status: error.0.as_u16(),
                    stream: true,
                    duration_ms: started.elapsed().as_millis() as u64,
                    usage: None,
                    attribution: &attribution,
                });
                let late = if started_answer {
                    Some(error)
                } else {
                    refuse.send(error).err()
                };
                if let Some(error) = late {
                    send(frame(&sse::failure_frame(&error)));
                }
            }
        }
    });

    let first = sse::first_event(&mut rx, refused, sse::KEEPALIVE_INTERVAL).await?;
    let stream = futures_util::stream::iter(first).chain(sse::with_keepalive(
        rx,
        keepalive,
        sse::KEEPALIVE_INTERVAL,
    ));
    Ok((
        // See `chat_completions_stream`: nginx and the proxies that
        // copied it buffer `text/event-stream` by default, which turns
        // a token stream into one silent wait.
        [(
            axum::http::HeaderName::from_static("x-accel-buffering"),
            axum::http::HeaderValue::from_static("no"),
        )],
        Sse::new(stream),
    )
        .into_response())
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Duration;

    use axum::http::StatusCode;
    use serde_json::json;

    use crate::model::ServerTokenizer;
    use crate::response_cache::ResponseCache;
    use crate::tests::{
        post_json_uri, post_sse_raw_uri, test_app_with_state, test_model_with_vocab, test_state,
    };

    fn fixture(name: &str) -> frink_gguf::GgufFile {
        let path = format!("{}/../../tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
        frink_gguf::GgufFile::open(path).expect("vocab fixture must open")
    }

    fn spm() -> crate::Model {
        let t =
            frink_models::GgufSpmTokenizer::from_gguf(&fixture("llama-spm-vocab.gguf")).unwrap();
        test_model_with_vocab(ServerTokenizer::Spm(t), Some(1), 32000)
    }

    fn bpe() -> crate::Model {
        let t =
            frink_models::GgufBpeTokenizer::from_gguf(&fixture("llama-bpe-vocab.gguf")).unwrap();
        test_model_with_vocab(ServerTokenizer::Bpe(Box::new(t)), Some(128000), 128256)
    }

    /// `prompt` and `tokens_evaluated` of `/completion` on `model`,
    /// buffered and from the last frame of a stream.
    async fn echo(model: crate::Model, prompt: &str) -> [(String, u64); 2] {
        let state = Arc::new(test_state(
            model,
            ResponseCache::new(1000, Duration::from_secs(3600)),
        ));
        let app = test_app_with_state(state);
        let body = json!({"prompt": prompt, "n_predict": 1});
        let (status, buffered) =
            post_json_uri(&app, frink_api::routes::COMPLETION, body.clone()).await;
        assert_eq!(status, StatusCode::OK, "{buffered}");
        let mut streamed_body = body;
        streamed_body["stream"] = json!(true);
        let raw = post_sse_raw_uri(&app, frink_api::routes::COMPLETION, streamed_body).await;
        let last: serde_json::Value = raw
            .lines()
            .rev()
            .find_map(|line| line.strip_prefix("data: "))
            .map(|json| serde_json::from_str(json).unwrap())
            .expect("a final frame");
        assert_eq!(last["stop"], true, "{raw}");
        [buffered, last].map(|b| {
            (
                b["prompt"].as_str().unwrap().to_string(),
                b["tokens_evaluated"].as_u64().unwrap(),
            )
        })
    }

    /// `/completion` echoes the prompt's ids detokenized with the
    /// specials written out, as llama-server at the pin does
    /// (`server-context.cpp:2425`), not the request's text (#731). The
    /// expected strings are libllama's (`llama_tokenize(add_special,
    /// parse_special)` then `llama_detokenize(false, true)`), and the
    /// buffered answer and the stream's last frame agree. The two rows
    /// whose text opens with the BOS are one BOS short of libllama's
    /// (`<s><s> Hi`): `frink_models::tokenizer::prepend_bos` declines to
    /// double it, so the echo says what frink prefilled.
    ///
    /// Sabotage: echo the request text in `CompletionPrompt::text`
    /// (`echo: text.to_string()`); every row goes red.
    #[tokio::test]
    async fn the_prompt_echo_is_libllamas_detokenized_prompt() {
        for (model, text, want, n) in [
            // SPM: the BOS, and the space the prefix rule put in front.
            (spm(), "Hello world", "<s> Hello world", 3),
            // A special in the text is parsed and written back.
            (spm(), "<s>Hi</s> there", "<s> Hi</s>  there", 5),
            // BPE (llama3): the BOS's text and `clean_spaces`.
            (
                bpe(),
                "Hello , world . isn ' t it 's",
                "<|begin_of_text|>Hello, world. isn't it's",
                11,
            ),
            (
                bpe(),
                "<|begin_of_text|>Hi<|eot_id|>",
                "<|begin_of_text|>Hi<|eot_id|>",
                3,
            ),
        ] {
            for (got, evaluated) in echo(model, text).await {
                assert_eq!(got, want, "{text:?}");
                assert_eq!(evaluated, n, "{text:?}");
            }
        }
    }
}
