//! The one seam every route's decode passes through.

use super::*;

/// Runs generation for `params` against `model`, calling `emit` for each
/// decoded text chunk. Returns finish reason, usage, and the concatenated
/// text (for sessions / tool-call detection). Pure CPU-bound work with
/// no I/O and no shared lock: safe to run on `spawn_blocking`.
#[allow(clippy::too_many_arguments)] // one clear parameter per concern:
                                     // model + prompt + params, then the three optional shared
                                     // facilities (KV pool, prefix cache, batcher), the context
                                     // ceiling, and the sink. Bundling them would only move the
                                     // same list behind a struct at two call sites.
pub(crate) fn run_generation_emit(
    model: &Model,
    prompt: prompt_input::Prompt<'_>,
    params: &GenerationParams,
    kv_pool: Option<&generate::KvPoolConfig>,
    paged_kv: Option<&generate::PagedKvConfig>,
    prefix_cache: Option<&Mutex<PrefixCache>>,
    continuous_batcher: Option<&serving::batch::ContinuousBatcher>,
    ceiling: Option<&budget::ContextCeiling>,
    metal_private_decode_gate: Option<&std::sync::Mutex<()>>,
    // Where `/v1/stats` counts this generation: its admission, its
    // abort and its reply here, its tokens on whichever decode path
    // serves it. `None` counts nothing (tests).
    serving: Option<&crate::stats::ServingFeed>,
    // Takes the CHOICE INDEX with the text. A streaming `n` interleaves
    // the choices a token at a time (`crate::round_robin`), so a piece
    // of text that did not say which completion it belongs to could not
    // be put on the wire at all.
    mut emit: impl FnMut(usize, &str),
) -> Result<generate::Generated, generate::DecodeError> {
    let synthetic = model.is_synthetic();
    // The two readers of the prompt's generation prompt are the
    // reasoning budget and the reasoning-token count, and an id prompt
    // has none to give them (`prompt_input::Prompt::generation_prompt`).
    // The one route that sends ids,
    // `/infill`, sets neither, so this is the guard that keeps it that
    // way rather than a refusal any caller meets.
    if prompt.is_ids()
        && (params.reasoning.is_some()
            || !matches!(
                params.reasoning_budget,
                reasoning_budget::ReasoningBudget::Unrestricted
            ))
    {
        return Err(generate::DecodeError::Unsupported(
            "a prompt of token ids carries no text to find a reasoning block in, so a \
             reasoning format or budget cannot apply to it"
                .to_string(),
        ));
    }
    field_support::refuse_unserved(model, continuous_batcher, params)?;
    if prompt.holds_images() && params.truncate_prompt_tokens.is_some() {
        return Err(generate::DecodeError::Unsupported(
            "truncate_prompt_tokens with an image in the prompt is not implemented \
             (docs/plans/multimodal.md)"
                .to_string(),
        ));
    }
    // The scales an image prompt looks its prefix up under are the ones
    // it runs under, though it takes the lease only once it is encoded.
    let image_lora = match (&params.lora, prefix_cache) {
        (None, Some(_)) if prompt.holds_images() => lora::applied(model),
        _ => params.lora.clone(),
    };
    // A chat prompt holding an image becomes its chunks here, the one
    // seam every route's decode passes through, so the projector and
    // the refusals around it are asked in one place (`crate::media`).
    let image_prompt = media::prompt_chunks(
        model,
        prompt,
        params.cancel.as_ref(),
        // Before its images are encoded: a place in the batch's queue, or
        // the private loop's one refusal by size. `generate::generate`
        // asks the ceiling again and clamps `max_tokens` by the answer.
        |key| {
            let rows = key.rows();
            let max = params.max_tokens;
            let seat = continuous_batcher
                .map(|batcher| batcher.reserve(rows, true, max, params.choices()))
                .transpose()?;
            // Qwen4's engine, the other one that takes images, answers one
            // request at a time, with nothing stored.
            let Some(decoder) = model.gguf_decoder() else {
                if let Some(ceiling) = ceiling {
                    ceiling.fit(rows.0, max)?;
                }
                return Ok((seat, media::Stored::default()));
            };
            if seat.is_none() {
                let stores = (kv_pool, paged_kv);
                generate::kv_pool::fitted_max_tokens(decoder, ceiling, stores, rows.0, max)?;
            }
            if let Some(paged) = paged_kv {
                let stored = paged.stored_rows(decoder, key, generate::PrefixIntent::of(params));
                return Ok((seat, stored.into()));
            }
            if seat.is_some() {
                return Ok((seat, media::Stored::default()));
            }
            // A restored prefix holds no blocks of the pool, so under one
            // it is not looked for (`generate::generate`). The lock is let
            // go here, before anything is encoded.
            let held = prefix_cache.filter(|_| kv_pool.is_none()).and_then(|pc| {
                let scope = Scope::of(decoder, image_lora.as_deref(), params.cache_salt);
                pc.lock()
                    .unwrap_or_else(|p| p.into_inner())
                    .hold_longest_prefix(key, &scope)
            });
            Ok((None, held.into()))
        },
    )?;
    let (image_prompt, mut seat) = match image_prompt {
        media::ImagePrompt::None => (None, None),
        media::ImagePrompt::Ready(prompt, seat) => (Some(prompt), seat),
        // Nothing was prefilled or generated for it, and its place in the
        // queue is free again.
        media::ImagePrompt::Cancelled { rows } => {
            return Ok(generate::Generated::cancelled(rows, params.n))
        }
    };
    let prompt = match (&image_prompt, prompt) {
        (Some(media), prompt_input::Prompt::Chat(rendered)) => {
            prompt_input::Prompt::Media { rendered, media }
        }
        _ => prompt,
    };
    let cut = params
        .truncate_prompt_tokens
        .and_then(|k| prompt.cut(model, model.bos_id(), k));
    let prompt = cut.as_ref().map_or(prompt, |cut| cut.of(prompt));
    // Held for the whole generation: a `POST /lora-adapters`, or a
    // request whose `lora` field overrides the scales, waits for this
    // one to finish rather than changing the weights under it. See
    // `crate::lora`.
    let _lora_lease = lora::lease(model, image_lora.as_deref());
    let mut chunks: Vec<Vec<String>> = vec![Vec::new(); params.n.max(1)];
    // Layer 1 of the stop machinery is resolved exactly here, because
    // this is the one place that has both the request's stop strings
    // and the model's tokenizer. Both the batched and the private
    // decode paths below read the result off the params, so there is
    // one answer rather than two that can drift.
    let params = &{
        let mut resolved = params.clone();
        resolved.stop_token_ids = crate::stop::resolve_stop_tokens(&resolved.stop, |text| {
            model.encode(text, SpecialTokens::Parse)
        });
        resolved.control_text = resolved.control_text.resolved(model);
        // A lazy grammar's trigger words, some of which are one token of
        // this vocabulary.
        if let Some(grammar) = resolved.grammar.as_mut().filter(|g| g.is_lazy()) {
            Arc::make_mut(grammar)
                .resolve_trigger_words(|text| model.encode(text, SpecialTokens::Parse));
        }
        // `bad_words` are STRINGS on the wire and TOKENS at the
        // sampler, and this is the one layer that has both the request
        // and the model's tokenizer. Same seam, same reason, as the
        // two lines above.
        resolved
            .token_mask
            .resolve(|text| model.encode(text, SpecialTokens::Parse));
        // `logit_bias`, at the same seam, into the parameters the
        // sampler reads. llama.cpp tokenizes a text key with `common_tokenize(vocab, text, false)`: no
        // BOS and special tokens read as text, which is `AsText`. The
        // end-of-generation tokens `ignore_eos` bans are the model's
        // too.
        resolved.sampling.logit_bias = std::mem::take(&mut resolved.logit_bias).resolve(
            |text| model.encode(text, SpecialTokens::AsText),
            &model.end_of_generation(),
        );
        // After the request's own, as upstream, and whatever it says.
        if let Some(suppressed) = model.suppressed_tokens() {
            let bias = &mut resolved.sampling.logit_bias;
            *bias = suppressed.after(std::mem::take(bias));
        }
        // The reasoning budget's markers, for the same reason and at
        // the same seam: `<think>` is a token id only to this model,
        // and whether the template opened the block is a fact about its
        // generation prompt, which this is the last place to hold beside
        // the tokenizer.
        // A constraint that waits for the block to close needs the
        // machine as a tracker even with no budget (#680).
        let gates_constraint = resolved.constraint_waits_for_reasoning();
        resolved.reasoning_budget = resolved
            .reasoning_budget
            .armed(
                resolved.reasoning,
                prompt.generation_prompt(),
                |text| model.encode(text, SpecialTokens::Parse),
                gates_constraint,
            )
            .map_err(|detail| generate::DecodeError::ReasoningBudget { detail })?;
        resolved.serving = serving.cloned();
        resolved.lora = image_lora;
        resolved
    };
    // Admitted here, the one seam every decode path passes through, so
    // a generation is counted once whichever path serves it. Answered
    // below on success; any `?` between here and there drops it as a
    // failure, which leaves the in-flight set without counting.
    let admission = serving.map(|feed| feed.admit(params.cancel.as_ref()));
    let used_batcher = matches!((model, continuous_batcher), (Model::Gguf(_), Some(_)));
    let _metal_private_guard =
        acquire_metal_private_decode_gate(metal_private_decode_gate, used_batcher);
    // Every engine that is not the generic decoder decodes through
    // `generate_engine`, one choice streamed as it comes; one body for
    // all of them, so an engine cannot be wired to stream differently.
    macro_rules! on_engine {
        ($m:expr, $bos:expr) => {
            on_engine!($m, $bos, generate::Stepper::new(&$m.engine))
        };
        ($m:expr, $bos:expr, $sequence:expr) => {
            generate::generate_engine(
                &mut $sequence,
                &$m.tokenizer,
                &$m.stop_tokens,
                $bos,
                prompt,
                params,
                ceiling,
                |chunk| {
                    chunks[0].push(chunk.to_string());
                    if !synthetic {
                        emit(0, chunk);
                    }
                },
            )?
        };
    }
    let (finishes, prompt_rows, prompt_ids, usage) = match model {
        Model::Gguf(m) => {
            // Set when the pages an image prompt was to start from were
            // evicted while it waited for the encoder: the same prompt,
            // encoded whole (`MediaPrompt::encoded_whole`).
            let mut whole: Option<media::MediaPrompt> = None;
            loop {
                let media = whole.as_ref().or(image_prompt.as_ref());
                let prompt = match (media, prompt) {
                    (Some(media), prompt_input::Prompt::Media { rendered, .. }) => {
                        prompt_input::Prompt::Media { rendered, media }
                    }
                    _ => prompt,
                };
                let answer = if let Some(batcher) = continuous_batcher {
                    let batched: serving::batch::BatchPrompt = match media {
                        Some(media) => media.into(),
                        None => prompt.tokens(m.tokenizer.as_ref(), m.bos_id).into(),
                    };
                    // An image prompt took its place before the encode.
                    let seat = match seat.take() {
                        Some(seat) => seat,
                        None => batcher.reserve(
                            batched.rows(),
                            false,
                            params.max_tokens,
                            params.choices(),
                        )?,
                    };
                    batcher
                        .generate_seated(
                            seat,
                            batched,
                            params.clone(),
                            m.stop_tokens.clone(),
                            (!synthetic).then_some(|choice: usize, chunk: &str| {
                                if !chunk.is_empty() {
                                    chunks[choice].push(chunk.to_string());
                                    emit(choice, chunk);
                                }
                            }),
                        )
                        .map(|batched| {
                            let serving::batch::Batched { choices, usage } = batched;
                            let ids: Vec<&[usize]> =
                                choices.iter().map(|c| c.ids.as_slice()).collect();
                            // Priced here, beside the tokenizer and the rendered
                            // prompt the worker thread never sees, by the same
                            // counter the private loop uses.
                            let usage = reasoning_tokens::priced(
                                usage,
                                params.reasoning,
                                prompt.generation_prompt(),
                                &ids,
                                |ids| m.tokenizer.decode(ids),
                            );
                            let mut answers = Vec::with_capacity(choices.len());
                            for (sent, choice) in chunks.iter_mut().zip(choices) {
                                if !choice.text.is_empty() && sent.is_empty() {
                                    sent.push(choice.text);
                                }
                                answers.push((choice.finish, choice.probs));
                            }
                            // No prompt rows: they are refused above
                            // (`field_support`).
                            (answers, Vec::new(), Vec::new(), usage)
                        })
                } else {
                    generate::generate(
                        &m.decoder,
                        m.tokenizer.as_ref(),
                        &m.stop_tokens,
                        m.bos_id,
                        prompt,
                        params,
                        kv_pool,
                        paged_kv,
                        prefix_cache,
                        ceiling,
                        m.draft.as_ref(),
                        |choice, chunk| {
                            chunks[choice].push(chunk.to_string());
                            // Every choice streams, each saying which it
                            // is: a streamed `n` interleaves them a token
                            // at a time (`crate::round_robin`).
                            if !synthetic {
                                emit(choice, chunk);
                            }
                        },
                    )
                };
                match (answer, media, m.mmproj.as_deref(), prompt) {
                    (
                        Err(generate::DecodeError::PrefixEvicted),
                        Some(stale),
                        Some(encoder),
                        prompt_input::Prompt::Media { rendered, .. },
                    ) if whole.is_none() => {
                        let rows = stale.key.rows();
                        let images = rendered.media().expect("an image prompt's images");
                        let place = continuous_batcher
                            .map(|batcher| {
                                batcher.reserve_again(rows, params.max_tokens, params.choices())
                            })
                            .transpose()?;
                        let cancel = params.cancel.as_ref();
                        match stale.encoded_whole(encoder, images, place, cancel)? {
                            Some((prompt, place)) => {
                                seat = place;
                                whole = Some(prompt);
                            }
                            None => {
                                if let Some(admission) = admission {
                                    admission.answered();
                                }
                                return Ok(generate::Generated::cancelled(rows.0, params.n));
                            }
                        }
                    }
                    (answer, ..) => break answer?,
                }
            }
        }
        Model::Kimi(m) => on_engine!(m, None),
        Model::Mla(m) => on_engine!(m, m.bos_id),
        Model::Gemma4(m) => on_engine!(m, m.bos_id),
        Model::MlaDsa(m) => on_engine!(m, m.bos_id),
        Model::Inkling2(m) => on_engine!(m, m.bos_id),
        Model::Deepseek4(m) => on_engine!(m, m.bos_id),
        Model::Nemochonk(m) => on_engine!(m, m.bos_id),
        Model::Zaya1(m) => on_engine!(m, m.bos_id),
        Model::Metis16(m) => on_engine!(m, m.bos_id),
        Model::Rwkv(m) => on_engine!(m, m.bos_id),
        Model::Qwen4exp(Qwen4expModel {
            loaded: m, draft, ..
        }) => {
            // N-grams would draft after an image too, but an engine's
            // sequence is taken back by rows and the drafts go by position.
            let drafts = |d: &&server_draft::ServerDraft| d.max() > 0 && image_prompt.is_none();
            match draft.as_ref().filter(drafts) {
                Some(draft) => {
                    on_engine!(m, m.bos_id, generate::Drafted::new(&m.engine, draft))
                }
                None => on_engine!(m, m.bos_id),
            }
        }
        Model::Glm5Next(m) => on_engine!(m, m.bos_id),
    };

    let mut full = chunks[0].concat();
    if synthetic {
        full = format!(
            "[frink synthetic-weight demo: no real checkpoint loaded -- set FRINK_MODEL_PATH \
             to serve a real model. Decoded ids -> {full:?}]"
        );
        emit(0, &full);
    } else if used_batcher && !full.is_empty() && chunks[0].is_empty() {
        emit(0, &full);
    }

    // One `(finish_reason, text)` per choice, choice 0 first. Zipped
    // rather than indexed so a mismatch between the two lists is a
    // short result rather than a panic -- and the assert says the two
    // must agree, because a choice with no finish reason is a bug and
    // not a shape.
    debug_assert_eq!(finishes.len(), chunks.len(), "one finish reason per choice");
    let mut out: Vec<generate::GeneratedChoice> = finishes
        .into_iter()
        .zip(chunks.into_iter().map(|c| c.concat()))
        .map(|((finish, logprobs), text)| generate::GeneratedChoice {
            finish,
            text,
            logprobs,
        })
        .collect();
    if let Some(admission) = admission {
        admission.answered();
    }
    if let Some(first) = out.first_mut() {
        // The synthetic demo REPLACES the text with a banner, so the
        // token pieces the distributions were collected for no longer
        // concatenate to what is returned, and `text_offset` would
        // index a string that does not contain them. Dropped together
        // with the substitution, at the one site that makes it: an
        // offset into text the caller did not get is worse than no
        // offset.
        if synthetic {
            first.logprobs.clear();
        }
        first.text = full;
    }
    Ok(generate::Generated {
        choices: out,
        prompt_rows,
        prompt_ids,
        truncated_prompt: cut.map(|cut| cut.text),
        usage,
    })
}

/// Collecting wrapper around [`run_generation_emit`] for non-streaming
/// paths and tests.
#[allow(clippy::too_many_arguments)] // mirrors `run_generation_emit`
                                     // exactly, minus the sink; see its note.
pub(crate) fn run_generation<'p>(
    model: &Model,
    prompt: impl Into<prompt_input::Prompt<'p>>,
    params: &GenerationParams,
    kv_pool: Option<&generate::KvPoolConfig>,
    paged_kv: Option<&generate::PagedKvConfig>,
    prefix_cache: Option<&Mutex<PrefixCache>>,
    continuous_batcher: Option<&serving::batch::ContinuousBatcher>,
    ceiling: Option<&budget::ContextCeiling>,
    metal_private_decode_gate: Option<&std::sync::Mutex<()>>,
    serving: Option<&crate::stats::ServingFeed>,
    // One `(finish_reason, text)` per choice, choice 0 first. See
    // `run_generation_emit`.
) -> Result<generate::Generated, generate::DecodeError> {
    run_generation_emit(
        model,
        prompt.into(),
        params,
        kv_pool,
        paged_kv,
        prefix_cache,
        continuous_batcher,
        ceiling,
        metal_private_decode_gate,
        serving,
        |_, _| {},
    )
}
