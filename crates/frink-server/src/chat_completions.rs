//! The handlers of `POST /v1/chat/completions`.

use std::sync::atomic::{AtomicBool, Ordering};

use super::*;

pub(crate) async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: axum::http::HeaderMap,
    Json(req): Json<ChatCompletionRequest>,
) -> Response {
    let attribution = attribution::Attribution::of(&state, &headers);
    state.requests_total.fetch_add(1, Ordering::Relaxed);
    let started = std::time::Instant::now();

    // One id per request, assigned before any work starts -- including
    // before validation -- so the streaming and non-streaming paths
    // agree and a rejected request is still nameable in the monitor.
    let request_id = frink_api::next_request_id();
    let stream = req.stream.unwrap_or(false);

    // The maintenance gate comes before validation: while the cache is
    // being resized or the server is draining, the honest answer is
    // "not now" whichever fields the body carries, and admitting a
    // request into a pool that is being rebuilt under it is worse than
    // refusing one that would have 400'd anyway.
    let req = Arc::new(req);
    let refusal = match cache_admin::check_admission(&state) {
        Err(closed) => Some(closed),
        Ok(_) => {
            let checked = Arc::clone(&req);
            let check = move |off: &OffWorker| checked.validate_supported_fields(off);
            off_worker(req.is_constrained(), check).await.err()
        }
    };
    if let Some(err) = refusal {
        state.request_errors_total.fetch_add(1, Ordering::Relaxed);
        let response = err.into_response();
        state.record_request(stats::Record {
            request_id: &request_id,
            route: frink_api::routes::V1_CHAT_COMPLETIONS,
            model: state.active_model_name(),
            status: response.status().as_u16(),
            stream,
            duration_ms: started.elapsed().as_millis() as u64,
            usage: None,
            attribution: &attribution,
        });
        return response;
    }

    let response = if stream {
        chat_completions_stream(
            Arc::clone(&state),
            req,
            request_id.clone(),
            started,
            attribution.clone(),
        )
        .await
        .into_response()
    } else {
        chat_completions_full(
            Arc::clone(&state),
            req,
            request_id.clone(),
            started,
            attribution.clone(),
        )
        .await
        .into_response()
    };

    if response.status().is_client_error() || response.status().is_server_error() {
        state.request_errors_total.fetch_add(1, Ordering::Relaxed);
        // Only failures are recorded here. A success has already
        // recorded itself from the path that knows the token counts --
        // and, for a stream, that has not even happened yet.
        state.record_request(stats::Record {
            request_id: &request_id,
            route: frink_api::routes::V1_CHAT_COMPLETIONS,
            // `None` here is the 503 case and says so: nothing was
            // loaded, so nothing served it.
            model: state.active_model_name(),
            status: response.status().as_u16(),
            stream,
            duration_ms: started.elapsed().as_millis() as u64,
            usage: None,
            attribution: &attribution,
        });
    }
    state.mark_request_finished();

    response
}

pub(crate) async fn chat_completions_full(
    state: Arc<AppState>,
    req: Arc<ChatCompletionRequest>,
    request_id: String,
    started: std::time::Instant,
    attribution: attribution::Attribution,
) -> Result<Json<ChatCompletionResponse>, ApiError> {
    let tools_active = req.tools_active();
    // Cloned once, up front: this request decodes against exactly this
    // model even if `/admin/models/load` swaps a different one in
    // halfway through (see `AppState::active`).
    let active = state.require_active()?;
    let history = resolve_history(&state, &req);
    let template = active.generative()?.chat_template();
    let kwargs = req.resolve_template_kwargs(&template)?;
    let prompt = req.render_prompt(&history, &template, &req.tools, kwargs, active.name())?;
    // Resolved BEFORE the lookup, because the constraint is part of the
    // key: a grammar, JSON mode and `ignore_eos` all change the answer
    // and none of them changes the prompt, so a cache consulted first
    // would answer a constrained request with an unconstrained
    // completion (#35). It also means an unparseable grammar is a 400
    // for the second caller too, rather than a 200 carrying prose
    // generated under no grammar at all.
    let mut params = req
        .served_params(&active, &prompt, attribution.priority_cap)
        .await?;
    params.lora = lora::resolve_request(active.generative()?, req.lora.as_deref())?;
    let fixed_seed = active.sampler_model().request.fixed_seed(req.seed);
    // A prompt holding an image is keyed by nothing: its text carries a
    // marker drawn for this request, and the image is not in the text.
    let key = (req.is_cacheable(&params, fixed_seed) && prompt.media().is_none())
        .then(|| req.cache_key(active.load, prompt.text(), &params, fixed_seed));

    // Per choice, alongside `completion`: a cache HIT carries none,
    // and cannot -- which is safe only because a request that asked
    // for logprobs is uncacheable (`is_cacheable`).
    let mut generated_logprobs: Vec<crate::token_probs::PerTokenProbs> = Vec::new();
    // Parsed before the generation so a bad `top_logprobs` is a 400
    // rather than a wasted decode.
    let n_logprobs = req.n_logprobs()?;
    // The same detokenizer `/v1/detokenize` answers with.
    let decode_any = |id: usize| active.decode_any(&[id]);
    let (completion, cache_status) = if let Some(cached) = key
        .as_ref()
        .and_then(|key| lock_cache(&state.response_cache).get(key))
    {
        tracing::debug!("cache hit for key {}", key.as_ref().unwrap().digest());
        (cached, "hit")
    } else {
        let produced = decode_task::buffered(
            decode_task::DecodeHandles::take(&state, &active)?,
            prompt.clone(),
            params,
        )
        .await?;
        let usage = produced.usage;
        let choices = produced.choices;

        // The distributions do not go into the cache (see
        // `CachedCompletion`) and do not need to: a request that asked
        // for them is uncacheable, so this branch only ever stores
        // entries nobody will ask logprobs of.
        generated_logprobs = choices.iter().map(|c| c.logprobs.clone()).collect();
        let completion = response_cache::CachedCompletion {
            choices: choices.into_iter().map(|c| (c.finish, c.text)).collect(),
            usage,
        };
        // A cacheable KEY is not on its own permission to store an
        // answer: `cacheable` refuses a generation that did not run to
        // its own end, and is the only way to build the value `put`
        // takes, so a cancelled partial cannot become the cached answer
        // for the next caller (#57).
        let cache_status = match key {
            // Nothing is cloned unless there is a key to store it
            // under: the common path here is a sampled request, which
            // has none.
            Some(key) => match completion.clone().cacheable() {
                Some(cacheable) => {
                    tracing::debug!("cache miss for key {}", key.digest());
                    lock_cache(&state.response_cache).put(key, cacheable);
                    "miss"
                }
                None => "skip",
            },
            None => "skip",
        };
        (completion, cache_status)
    };
    let posture = req.posture_for(&active, &prompt);
    // Choice 0's ANSWER is what JSON mode validates, not the reply: the
    // constraint waits for the reasoning block to close (#680), so the
    // thought before the object is prose and not what the mode promised.
    if req.json_object_mode() {
        json_mode::validate_json_object_output(
            &output::parse_output(completion.first_text(), &[], posture.clone()).content,
        )?;
    }

    // One `choices[]` entry per generated choice, each parsed for tool
    // calls and reasoning in its own right: a tool call in choice 2 is
    // a tool call, and reading only choice 0 would return the others
    // as raw marker text. `posture` is resolved above.
    let tools: &[_] = if tools_active { &req.tools } else { &[] };
    // The winners when `best_of` generated more than were asked back.
    // Scored on the DISTRIBUTIONS, which is why `reports` is on
    // whenever `best_of` ranks even if the caller never sees them.
    let wanted = req.unimplemented.n.unwrap_or(1).max(1) as usize;
    let ranked: Vec<(generate::FinishReason, String)> = if completion.choices.len() > wanted {
        let scored: Vec<crate::generate::GeneratedChoice> = completion
            .choices
            .into_iter()
            .zip(
                generated_logprobs
                    .iter()
                    .cloned()
                    .chain(std::iter::repeat(Vec::new())),
            )
            .map(
                |((finish, text), logprobs)| crate::generate::GeneratedChoice {
                    finish,
                    text,
                    logprobs,
                },
            )
            .collect();
        let best = crate::best_of::take_best(scored, wanted);
        generated_logprobs = best.iter().map(|c| c.logprobs.clone()).collect();
        best.into_iter().map(|c| (c.finish, c.text)).collect()
    } else {
        completion.choices
    };
    // `return_tokens_as_token_ids`: a reported token is spelled by its
    // id rather than its text (`crate::logprobs::piece_renderer`).
    // Built HERE rather than beside `decode_any` above, because a
    // trait object held across the `await` would have to be `Send` and
    // this one has nothing to gain from being it.
    let render_piece =
        crate::logprobs::piece_renderer(req.unimplemented.tokens_as_ids(), &decode_any);
    let rendered: Vec<ChatCompletionChoice> = ranked
        .into_iter()
        .enumerate()
        .map(|(index, (finish, text))| {
            let (message, finish_reason) =
                build_response_message(text, tools, posture.clone(), finish.as_str());
            ChatCompletionChoice {
                index,
                message,
                finish_reason,
                logprobs: n_logprobs.map(|k| {
                    crate::logprobs::render_chat(
                        generated_logprobs.get(index).unwrap_or(&Vec::new()),
                        Some(k),
                        req.unimplemented.post_sampling_probs(),
                        render_piece.as_ref(),
                    )
                }),
            }
        })
        .collect();

    // Stored regardless of cache hit/miss, so a session's history is
    // always consistent with what a client would see, whether or not
    // this exact prompt happened to be served from cache. Choice 0 as
    // RETURNED (`session_turn`): after `best_of` ranking, and split.
    if let (Some(id), Some(first)) = (&req.session_id, rendered.first()) {
        let continued = posture.continued().is_some();
        state
            .sessions
            .store_reply(id, first.message.session_turn(), continued);
    }

    state.record_request(stats::Record {
        request_id: &request_id,
        route: frink_api::routes::V1_CHAT_COMPLETIONS,
        // The handle this request decoded against: a
        // swap mid-flight does not change which weights answered.
        model: Some(active.name().to_string()),
        status: 200,
        stream: false,
        duration_ms: started.elapsed().as_millis() as u64,
        usage: Some(&completion.usage),
        attribution: &attribution,
    });

    Ok(Json(ChatCompletionResponse {
        id: request_id.clone(),
        request_id,
        object: "chat.completion",
        model: active.name().to_string(),
        choices: rendered,
        usage: completion.usage,
        frink_cache: cache_status,
    }))
}

pub(crate) async fn chat_completions_stream(
    state: Arc<AppState>,
    req: Arc<ChatCompletionRequest>,
    request_id: String,
    started: std::time::Instant,
    attribution: attribution::Attribution,
) -> Result<Response, ApiError> {
    // Streaming requests are never served from or written to the response cache.
    let tools_active = req.tools_active();
    // See `chat_completions_full`: the handle is taken once and the
    // whole stream runs against it, so a mid-stream model swap cannot
    // splice two checkpoints into one completion.
    let active = state.require_active()?;
    let history = resolve_history(&state, &req);
    let template = active.generative()?.chat_template();
    let kwargs = req.resolve_template_kwargs(&template)?;
    let prompt = req.render_prompt(&history, &template, &req.tools, kwargs, active.name())?;
    let session_id = req.session_id.clone();
    let sessions = state.sessions.clone();

    let model = Arc::clone(active.generative()?);
    let kv_pool = state.kv_pool.clone();
    let paged_kv = state.paged_kv.clone();
    let prefix_cache = state.prefix_cache.clone();
    let batcher = active.batcher.clone();
    let ceiling = active.ceiling.clone();
    let metal_private_decode_gate = state.metal_private_decode_gate.clone();
    let mut params = req
        .served_params(&active, &prompt, attribution.priority_cap)
        .await?;
    params.lora = lora::resolve_request(active.generative()?, req.lora.as_deref())?;
    // A client reading `choices[].index` asked for the choices
    // together, so they are decoded a token at a time rather than one
    // completion after another (`crate::round_robin`). Set HERE and
    // nowhere else: a buffered request collects in an order nobody can
    // observe, and the interleaved schedule costs it the drafter.
    params.interleave_choices = params.n > 1;
    // Asked here too, while the refusal can still be the status.
    field_support::refuse_unserved(&model, batcher.as_ref(), &params)
        .map_err(decode_error_response)?;
    let stats_state = Arc::clone(&state);
    // Read now, off the handle this stream will decode against. Read
    // later it would name whatever a swap had made current by then.
    let served_model = active.name().to_string();
    let model_name = served_model.clone();
    // How to read this stream, fixed before the first token: the family
    // from the served checkpoint, and whether the prompt that was
    // actually rendered left the model inside a reasoning block.
    let posture = req.posture_for(&active, &prompt);
    // The offered tools, captured for the terminal parse: the request
    // itself does not outlive the closure that consumes it.
    let offered_tools: Vec<ToolDef> = if tools_active {
        req.tools.clone()
    } else {
        Vec::new()
    };

    // Tier two of cancellation: the id is already on the wire, so the
    // client can name it. The guard rides with the generation task and
    // deregisters however that task ends, panic included -- see the
    // `cancel` module.
    let (cancel_token, cancel_guard) = state.cancels.register(&request_id);
    if req.controls_thought() && params.reasoning_budget.needs_vocab_logits() {
        cancel_token.allow_thought_control();
    }
    params.cancel = Some(cancel_token.clone());

    // Opt-in replay. Registering a buffer is also what decides whether a
    // dropped socket cancels this generation -- see `resume`'s module
    // doc for why that is the caller's call and not the server's.
    let slot = req
        .stream_resumable
        .unwrap_or(false)
        .then(|| state.streams.register(&request_id));
    let emitter = Arc::new(resume::Emitter::new(slot));

    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Event, Infallible>>(64);
    // Whether the request id has gone out yet. It names the REQUEST, so it
    // rides the first chunk of the whole stream rather than the first chunk
    // of each choice.
    let announced = Arc::new(AtomicBool::new(false));
    let timed = req.timings_per_token == Some(true);
    if timed || req.return_progress == Some(true) {
        let report = (req.return_progress == Some(true)).then(|| {
            // Weak, both: the batch worker may hold this request a little
            // longer than the stream lasts, and neither the socket nor the
            // replay buffer may stay open for that.
            let (tx, emitter) = (tx.downgrade(), Arc::downgrade(&emitter));
            let announced = Arc::clone(&announced);
            let (id, model) = (request_id.clone(), model_name.clone());
            Box::new(move |progress| {
                let (Some(tx), Some(emitter)) = (tx.upgrade(), emitter.upgrade()) else {
                    return;
                };
                // A client that reads too slowly misses an update. The
                // thread that computes the prompt never waits for it.
                let Ok(room) = tx.try_reserve() else {
                    return;
                };
                let first = !announced.swap(true, Ordering::Relaxed);
                room.send(Ok(emitter.event(&ChatCompletionChunk {
                    id: id.clone(),
                    request_id: first.then(|| id.clone()),
                    object: "chat.completion.chunk",
                    model: model.clone(),
                    choices: vec![ChatCompletionChunkChoice {
                        index: 0,
                        delta: ChatCompletionChunkDelta {
                            role: Some("assistant"),
                            content: None,
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        finish_reason: None,
                    }],
                    usage: None,
                    live: ChunkLive {
                        prompt_progress: Some(progress),
                        timings: None,
                    },
                })));
            }) as Box<dyn Fn(frink_api::PromptProgress) + Send + Sync>
        });
        params.live = Some(crate::live::LiveHandle::new(report));
    }
    // Built here, where the id and model name are still owned by this
    // frame: the generation task takes both. Serialized once, because
    // it is byte-identical every time it goes out.
    let keepalive = sse::keepalive_event(&ChatCompletionChunk {
        id: request_id.clone(),
        request_id: None,
        object: "chat.completion.chunk",
        model: model_name.clone(),
        choices: vec![ChatCompletionChunkChoice {
            index: 0,
            delta: ChatCompletionChunkDelta {
                role: None,
                content: None,
                reasoning_content: None,
                tool_calls: None,
            },
            finish_reason: None,
        }],
        usage: None,
        live: ChunkLive::default(),
    });

    // A resumable stream's client may come back, so its going away stops
    // nothing (see the emit closure below).
    let gone = (!emitter.is_resumable()).then(|| cancel::cancel_when_gone(&tx, &cancel_token));
    tokio::task::spawn_blocking(move || {
        let _gone = gone;
        // Held for the whole generation; dropping it is what takes the
        // id back out of the cancel registry.
        let _cancel_guard = cancel_guard;
        let tx_chunks = tx.clone();
        // The orphan deadline (see `crate::sse`): a client that is
        // neither reading nor disconnected must not park this blocking
        // thread -- and the model handle and cancel guard it holds --
        // for the life of the process.
        let orphan_timeout = sse::orphan_timeout_from_env();
        let head_request_id = request_id.clone();
        let timings_of = |choice: usize| {
            let live = params.live.as_ref().filter(|_| timed)?;
            let usage = live.for_choice(choice).usage()?;
            Some(completion::wire::timings(&usage))
        };
        // One parser set per choice. A streamed `n` interleaves the
        // choices a token at a time (`crate::round_robin`), so the
        // reasoning split, the tool parser and the opened-call count
        // are per COMPLETION rather than per request: two choices can
        // be mid-marker in different places.
        let emitters: Rc<RefCell<Vec<crate::chat_stream_choice::ChoiceEmitter>>> =
            Rc::new(RefCell::new(
                (0..params.n.max(1))
                    .map(|_| {
                        crate::chat_stream_choice::ChoiceEmitter::new(&posture, &offered_tools)
                    })
                    .collect(),
            ));
        let emit_choices = Rc::clone(&emitters);
        let result = run_generation_emit(
            &model,
            prompt_input::Prompt::Chat(&prompt),
            &params,
            kv_pool.as_ref(),
            paged_kv.as_ref(),
            prefix_cache.as_deref(),
            batcher.as_ref(),
            ceiling.as_deref(),
            metal_private_decode_gate.as_deref(),
            Some(&stats_state.serving),
            |choice, chunk| {
                if chunk.is_empty() {
                    return;
                }
                let mut held = emit_choices.borrow_mut();
                let Some(emitter_state) = held.get_mut(choice) else {
                    return;
                };
                let delta = emitter_state.push(chunk);
                if delta.is_empty() {
                    return;
                }
                // The request id rides the first chunk of the whole
                // STREAM, not of each choice: it names the request.
                let request_id =
                    (!announced.swap(true, Ordering::Relaxed)).then(|| head_request_id.clone());
                let wire = delta.into_choice(choice, emitter_state.start());
                drop(held);
                let payload = ChatCompletionChunk {
                    id: head_request_id.clone(),
                    request_id,
                    object: "chat.completion.chunk",
                    model: model_name.clone(),
                    choices: vec![wire],
                    usage: None,
                    live: ChunkLive {
                        prompt_progress: None,
                        timings: timings_of(choice),
                    },
                };
                // Tier one of cancellation. A failed send means the SSE
                // receiver is gone -- the browser tab closed, the
                // client aborted, the connection dropped -- and until
                // this was checked the return value was discarded and
                // the decode loop happily generated the remaining
                // hundreds of tokens into nothing. Flipping the same
                // flag `/v1/cancel` sets means there is one stop path,
                // not two.
                if let Err(why) =
                    sse::send_or_orphan(&tx_chunks, Ok(emitter.event(&payload)), orphan_timeout)
                {
                    if why == sse::SendFailure::Orphaned {
                        tracing::warn!(
                            "SSE stream {head_request_id} accepted nothing for the orphan \
                             deadline; treating it as abandoned"
                        );
                    }
                    // Two features met here and only one of them may
                    // win. The orphan deadline exists to stop work
                    // nobody is reading. A resumable stream is exactly
                    // the case where a gone receiver must NOT stop the
                    // work: the client said it may come back, the
                    // buffer is still being filled for it, and
                    // cancelling would make every reconnect resume into
                    // a truncated answer. So the deadline still detects
                    // and logs, and only a non-resumable stream is
                    // cancelled by it. `POST /v1/cancel` is the stop
                    // path for the resumable ones.
                    if !emitter.is_resumable() {
                        cancel_token.cancel();
                    }
                }
            },
        );

        // Nothing may have been streamed from the emit closure (the
        // buffered tool-call/batching path, or an empty generation), so
        // the id may not have gone out yet. `take()` on the way into
        // each payload below guarantees it is announced exactly once,
        // on whichever chunk really is first.
        let mut pending_request_id =
            (!announced.load(Ordering::Relaxed)).then(|| request_id.clone());

        match result {
            Ok(generated) => {
                let usage = generated.usage;
                let produced: Vec<(generate::FinishReason, String)> = generated
                    .choices
                    .into_iter()
                    .map(|c| (c.finish, c.text))
                    .collect();
                assert!(
                    !produced.is_empty(),
                    "a generation produces at least one choice"
                );
                // The transcript keeps CHOICE 0. A server-side history
                // is one conversation, and appending four assistant
                // turns for one question would make the next request's
                // prompt a conversation that never happened.
                // Split the way the buffered response would have returned
                // it (`session_turn`); the finish reason is not stored.
                if let Some(id) = &session_id {
                    let (message, _) = build_response_message(
                        produced[0].1.clone(),
                        &offered_tools,
                        posture.clone(),
                        "stop",
                    );
                    sessions.store_reply(id, message.session_turn(), posture.continued().is_some());
                }
                for (index, (finish, _)) in produced.iter().enumerate() {
                    let finish = finish.clone();
                    // Both parsers may still be holding a run that could
                    // have become a marker and did not. It is ordinary
                    // output; dropping it would truncate every answer whose
                    // tail happens to look like the start of a `</think>`
                    // or a `<tool_call>`.
                    let mut streamed_finish: Option<&'static str> = None;
                    let (tail, first, opened) = {
                        let mut held = emitters.borrow_mut();
                        let state = &mut held[index];
                        let tail = state.flush();
                        (tail, state.start(), state.opened_calls())
                    };
                    if !tail.is_empty() {
                        let payload = ChatCompletionChunk {
                            id: request_id.clone(),
                            request_id: pending_request_id.take(),
                            object: "chat.completion.chunk",
                            model: model_name.clone(),
                            choices: vec![tail.into_choice(index, first)],
                            usage: None,
                            live: ChunkLive::default(),
                        };
                        let _ =
                            sse::send_or_orphan(&tx, Ok(emitter.event(&payload)), orphan_timeout);
                    }
                    if opened > 0 {
                        streamed_finish = Some("tool_calls");
                    }
                    // A truncated generation is `length` even if it managed
                    // to open a call: the client must not treat a
                    // half-written call as one it should execute.
                    let final_finish_reason = match streamed_finish {
                        Some(reason) if finish.as_str() != "length" => reason,
                        _ => finish.as_str(),
                    };
                    // The usage block rides the LAST choice's terminal
                    // chunk, because it is the request's total and there is
                    // exactly one of it.
                    let last = index + 1 == produced.len();
                    let final_payload = ChatCompletionChunk {
                        id: request_id.clone(),
                        request_id: pending_request_id.take(),
                        object: "chat.completion.chunk",
                        model: model_name.clone(),
                        choices: vec![ChatCompletionChunkChoice {
                            index,
                            delta: ChatCompletionChunkDelta {
                                role: None,
                                content: None,
                                reasoning_content: None,
                                tool_calls: None,
                            },
                            finish_reason: Some(final_finish_reason),
                        }],
                        usage: last.then(|| usage.clone()),
                        live: ChunkLive {
                            prompt_progress: None,
                            timings: (timed && last).then(|| completion::wire::timings(&usage)),
                        },
                    };
                    let _ =
                        sse::send_or_orphan(&tx, Ok(emitter.event(&final_payload)), orphan_timeout);
                }
                let _ = sse::send_or_orphan(&tx, Ok(emitter.done()), orphan_timeout);
                // Recorded here rather than where the handler returned:
                // the handler returns as soon as the SSE headers go out,
                // which is before a single token exists, so timing it
                // there would report every stream as instant.
                stats_state.record_request(stats::Record {
                    request_id: &request_id,
                    route: frink_api::routes::V1_CHAT_COMPLETIONS,
                    model: Some(served_model.clone()),
                    status: 200,
                    stream: true,
                    duration_ms: started.elapsed().as_millis() as u64,
                    usage: Some(&usage),
                    attribution: &attribution,
                });
            }
            Err(e) => {
                tracing::warn!("decode error on streamed request {request_id}: {e}");
                // The socket carried 200 -- SSE headers precede the
                // first token -- but the request produced no completion.
                // The monitor records outcomes, and a 200 row with zero
                // tokens would read as a successful empty answer, so the
                // failure is stated as 500 here and only here.
                stats_state.record_request(stats::Record {
                    request_id: &request_id,
                    route: frink_api::routes::V1_CHAT_COMPLETIONS,
                    model: Some(served_model.clone()),
                    status: 500,
                    stream: true,
                    duration_ms: started.elapsed().as_millis() as u64,
                    usage: None,
                    attribution: &attribution,
                });
                let payload = ChatCompletionChunk {
                    id: request_id.clone(),
                    request_id: pending_request_id.take(),
                    object: "chat.completion.chunk",
                    model: model_name,
                    choices: vec![ChatCompletionChunkChoice {
                        index: 0,
                        delta: ChatCompletionChunkDelta {
                            role: Some("assistant"),
                            content: Some(format!("[error: {e}]")),
                            reasoning_content: None,
                            tool_calls: None,
                        },
                        finish_reason: Some("stop"),
                    }],
                    usage: None,
                    live: ChunkLive::default(),
                };
                let _ = sse::send_or_orphan(&tx, Ok(emitter.event(&payload)), orphan_timeout);
                let _ = sse::send_or_orphan(&tx, Ok(emitter.done()), orphan_timeout);
            }
        }
        // The buffer is closed by dropping `emitter` here -- including
        // on a panic, which is the case an explicit call would miss.
        // See `resume::Emitter`'s `Drop`.
        drop(emitter);
    });

    let stream = sse::with_keepalive(rx, keepalive, sse::KEEPALIVE_INTERVAL);
    // `X-Accel-Buffering: no` is the one header that actually reaches
    // the problem the plan names: nginx (and the proxies that copied
    // its convention) buffer `text/event-stream` by default, which
    // turns a token-by-token stream into one silent wait followed by
    // the whole answer at once -- indistinguishable, from the browser,
    // from a hung backend. axum already sets `Cache-Control: no-cache`
    // on an `Sse` response, so that half is covered.
    //
    // The keepalive every 15s is the other half: it gives an
    // idle-but-healthy stream something to send, so a client's stall
    // timeout measures the *connection* rather than the model's
    // time-to-first-token on a long prompt.
    //
    // **Not `Sse::keep_alive`.** axum's keepalive is an SSE COMMENT,
    // and a comment does not reach a client's event handler -- codex's
    // 300s stream-idle timeout only resets on a data frame, so a
    // comment-kept stream is reconnected mid-answer on a long prefill.
    // `sse::with_keepalive` sends a real `chat.completion.chunk` with
    // an empty delta instead: a concatenating client adds nothing, and
    // the transport sees traffic. It also covers the silence BEFORE
    // the first token, which is exactly the queue-wait and long-prefill
    // window where this matters most.
    Ok((
        [(
            axum::http::HeaderName::from_static("x-accel-buffering"),
            axum::http::HeaderValue::from_static("no"),
        )],
        Sse::new(stream),
    )
        .into_response())
}
