//! The private decode loop: one request, start to finish.

use super::*;

#[allow(clippy::too_many_arguments)]
// one clear parameter per concern; a
// bundling struct here would just be GenerationParams's fields plus
// decoder/tokenizer/stop_tokens/bos_id/prompt/kv_pool/prefix_cache/emit
// re-wrapped for no real benefit at this call depth (two call sites,
// both in this crate).
pub fn generate<'p>(
    decoder: &Decoder,
    tokenizer: &ServerTokenizer,
    stop_tokens: &StopTokens,
    bos_id: Option<usize>,
    prompt: impl Into<crate::prompt_input::Prompt<'p>>,
    params: &GenerationParams,
    kv_pool: Option<&KvPoolConfig>,
    paged_kv: Option<&PagedKvConfig>,
    prefix_cache: Option<&Mutex<PrefixCache>>,
    ceiling: Option<&ContextCeiling>,
    draft: Option<&crate::server_draft::ServerDraft>,
    mut emit: impl FnMut(usize, &str),
) -> Result<GenerationOutput, DecodeError> {
    let vocab_size = decoder.config.vocab_size;

    // Metal greedy GPU argmax: fold final_norm+lm_head+argmax into the
    // dense-stack CB and download one token id instead of hidden/vocab.
    // Thread-local so concurrent Arc<Decoder> requests do not race.
    //
    // `greedy_gpu_fold_allowed` and not `temperature <= 0.0`: the fold
    // returns a token id where a caller-supplied logit constraint
    // expects a vocabulary, and the constraint would then apply to
    // nothing at all. See `GenerationParams::needs_vocab_logits`.
    #[cfg(feature = "metal")]
    let _metal_greedy_guard = {
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                frink_models::set_metal_greedy_argmax(false);
            }
        }
        if greedy_gpu_fold_allowed(params) {
            frink_models::set_metal_greedy_argmax(true);
            Some(Guard)
        } else {
            None
        }
    };

    // `Parse`: the prompt is what a chat template rendered, or a raw
    // completion, and llama.cpp's server tokenizes both with
    // `parse_special = true`. See `Model::encode`. An id prompt
    // (`/infill`) is prefilled as its route assembled it.
    let prompt: crate::prompt_input::Prompt<'_> = prompt.into();
    let tokens = prompt.tokens(tokenizer, bos_id);
    let generation_prompt = prompt.generation_prompt();
    // A prompt holding an image (`crate::media`). `tokens` is its text;
    // its cache rows are that and the image's rows, and its positions
    // run behind its rows. What it starts from in the prefix cache or the
    // paged store was looked up before its images were encoded.
    let media = prompt.media();
    if media.is_some() && params.prompt_logprobs.is_some() {
        return Err(DecodeError::Unsupported(
            "prompt_logprobs with an image in the prompt is not implemented \
             (docs/plans/multimodal.md)"
                .to_string(),
        ));
    }
    let prompt_tokens = media.map_or(tokens.len(), |m| m.key.rows().0);
    if let Some(&bad) = tokens.iter().find(|&&t| t >= vocab_size) {
        return Err(DecodeError::TokenOutOfVocab {
            token: bad,
            vocab_size,
        });
    }

    // With a shared pool configured, admission control happens here:
    // each layer's cache reserves enough blocks up front for this
    // request's real worst case (prompt length + max_tokens), not just
    // one block -- see `acquire_pooled_caches`'s doc comment for why
    // under-reserving here would let a request panic mid-decode
    // instead of failing cleanly at admission time. If any layer can't
    // get that many blocks, `acquire_pooled_caches` retries (bounded by
    // `config.queue_wait`) before the request is rejected. Each failed
    // attempt's partial `Vec` is dropped immediately (via `collect`),
    // releasing any blocks it did acquire through `KvCache`'s `Drop`
    // impl before the next retry, so a request that ultimately gives up
    // leaves the pool exactly as it found it.
    //
    // Prefix-cache restoration only applies when there's no shared KV
    // block pool: a restored cache is a plain, unpooled clone (see
    // `KvCache`'s `Clone` doc comment), so combining it with pool-based
    // admission control would let a request's real memory usage
    // silently bypass the pool's bounded-memory guarantee. Not
    // supported together yet.
    // The per-request context ceiling, checked before any KV is
    // acquired and before a single forward pass runs. This path used to
    // have no context ceiling at all: an oversized request either ran
    // until something else killed it, or -- with a pool configured --
    // waited out `queue_wait` and left with a 503 "retry shortly" about
    // a request an idle server would refuse identically. The ceiling is
    // the same `ContextCeiling` the batch scheduler admits on (see
    // `crate::budget`), so the two paths cannot disagree.
    //
    // It has TWO outcomes, not one. A prompt at or past the ceiling has
    // no output budget left to give it and is refused. A prompt that
    // fits is SERVED, with `max_tokens` clamped down to what remains --
    // refusing that case instead turns a servable 100k-prompt request
    // into a 400 over a `max_tokens` the caller very likely never set.
    // The clamp is what makes a large default output budget safe.
    let fitted = kv_pool::fitted_max_tokens(
        decoder,
        ceiling,
        (kv_pool, paged_kv),
        prompt_tokens,
        params.max_tokens,
    )?;
    let clamped;
    let params = if fitted == params.max_tokens {
        params
    } else {
        tracing::debug!(
            "max_tokens clamped from {} to {fitted} by the context ceiling",
            params.max_tokens
        );
        clamped = GenerationParams {
            max_tokens: fitted,
            ..params.clone()
        };
        &clamped
    };
    let max_seq_len = prompt_tokens + params.max_tokens;
    // Contiguous caches for the whole request, an image prompt's too:
    // blocks of the pool where there is one.
    let contiguous = || match kv_pool {
        Some(config) => acquire_pooled_caches(decoder, config, prompt_tokens, max_seq_len)
            .map_err(|_| DecodeError::KvPoolExhausted),
        None => Ok(decoder.config.new_kv_caches()),
    };

    let restored = if kv_pool.is_none() && media.is_none() {
        prefix_cache.and_then(|pc| {
            let scope = Scope::of(decoder, params.lora.as_deref(), params.cache_salt);
            let m = pc
                .lock()
                .unwrap_or_else(|p| p.into_inner())
                .find_longest_prefix_scoped(&tokens.as_slice().into(), &scope);
            (m.matched_len > 0).then_some(m)
        })
    } else {
        None
    };

    // Prompt tokens this request will *not* have to recompute. Reported
    // as `usage.cached_tokens` -- `Some(0)` when a prefix cache exists
    // and missed, `None` when there is no prefix cache to consult, so a
    // client can tell "no hit" from "no cache".
    let cached_tokens = restored
        .as_ref()
        .map(|m| m.matched_len)
        .or_else(|| media.map(|m| m.start.rows.0).filter(|rows| *rows > 0))
        .or_else(|| (prefix_cache.is_some() && kv_pool.is_none()).then_some(0));

    // A tapped drafter reads the target's stream at every prompt
    // position, which only a fresh prefill computes: a restored prefix
    // brings K/V without them (the prefix cache is refused beside a
    // one at startup, so that is a drift). `None` otherwise,
    // and for every other drafter.
    let mut tapped_base = (restored.is_none() && media.is_none())
        .then(|| draft?.model.as_ref()?.tapped(decoder))
        .flatten();

    // One logit row per prompt position, only when the request asked
    // to score the prompt.
    let mut prompt_rows: Vec<Vec<f32>> = Vec::new();
    // Kept because the tail consumes `tokens`.
    let mut tokens_for_scoring: Vec<usize> = Vec::new();
    let prefill_start = std::time::Instant::now();
    // Told to a stream that asked (`crate::live`): `from` rows were there
    // already, `done` are now.
    let progress = |from: usize, done: usize| {
        if let Some(live) = &params.live {
            let cached = cached_tokens.or((from > 0).then_some(from));
            live.prompt(prompt_tokens, cached, done);
        }
    };
    let mut pos;
    let mut logits: Vec<f32>;
    let mut kv: Kv;
    // Prompt positions this request actually runs through the model,
    // for `/v1/stats`' prefill rate: a restored or adopted prefix was
    // computed by an earlier request and is not this one's work.
    let prefilled: usize;
    if let Some(m) = restored {
        // Only the contiguous path reaches here: a prefix cache and a
        // paged store are refused together at startup, because
        // `PrefixCache` stores `Vec<KvCache>` snapshots a paged request
        // cannot produce.
        kv = Kv::Contiguous(
            m.kv_caches
                .expect("matched_len > 0 always carries kv_caches"),
        );
        let caches = &mut *kv
            .contiguous_mut()
            .expect("a restored prefix is contiguous by construction");
        // The device arena may still hold the previous request at this
        // very length. A restored prefix is a clone, a sequence of its
        // own (`KvCache::identity`), so the next forward re-uploads it
        // rather than trusting that arena.
        let suffix = &tokens[m.matched_len..];
        if suffix.is_empty() {
            if let Some(pl) = m.pending_logits {
                // The whole query was already processed and stored
                // verbatim before (e.g. an exact-repeat prompt with
                // unseeded sampling, so the whole-response cache
                // couldn't serve it) -- zero forward passes needed.
                pos = m.matched_len;
                logits = pl;
                prefilled = 0;
            } else {
                // Our query exactly matches a strict PREFIX of a longer
                // stored entry (someone else's conversation continued
                // past this point), or an entry stored without logits
                // (a greedy Metal decode keeps only the argmax), so
                // there's no stored "what comes next". Back the
                // restored cache off by one position and reprocess
                // just that last matched token to get real logits,
                // rather than guessing.
                let back_to = m.matched_len - 1;
                for c in caches.iter_mut() {
                    c.truncate(back_to);
                }
                pos = back_to;
                logits = decoder.forward_token(tokens[back_to], pos, caches);
                pos += 1;
                prefilled = 1;
            }
        } else {
            // One batch, as a prefill would: a chat turn's suffix is the
            // last reply's closing and the new message, often hundreds
            // of tokens. Host rows kept, since this request stores its
            // KV again when it finishes.
            let from = m.matched_len;
            progress(from, from);
            let done = |pos| progress(from, pos);
            logits = forward_prompt_batch(decoder, suffix, from, caches, true, &done);
            pos = m.matched_len + suffix.len();
            prefilled = suffix.len();
        }
    } else if let Some(media) = media {
        let held;
        (kv, held, logits, pos) = match paged_kv {
            Some(config) => {
                let key = media.key.clone();
                let intent = PrefixIntent::of(params);
                let mut lease = acquire_paged_caches(decoder, config, key, max_seq_len, intent)?;
                let held = lease.at().rows.0;
                let (last, n_past) = crate::media::prefill_paged(decoder, media, &mut lease)?;
                (Kv::Paged(lease), held, last, n_past)
            }
            None => {
                let (caches, last, n_past) = crate::media::prefill(decoder, media, contiguous)?;
                (Kv::Contiguous(caches), media.start.rows.0, last, n_past)
            }
        };
        prefilled = prompt_tokens - held;
    } else {
        kv = match paged_kv {
            Some(config) => Kv::Paged(
                acquire_paged_caches(
                    decoder,
                    config,
                    &tokens,
                    max_seq_len,
                    PrefixIntent::of(params),
                )
                .map_err(|_| DecodeError::KvPoolExhausted)?,
            ),
            None => Kv::Contiguous(contiguous()?),
        };
        // Process the prompt once, capturing the *last* call's logits
        // (which already predict the first generated token) instead of
        // discarding them. A prompt of zero tokens (bos_id unset and an
        // empty-string prompt encoding to nothing) has no real token to
        // seed from, so a synthetic id 0 bootstraps decoding.
        pos = 0;
        // What the radix tree already holds is skipped by every prefill
        // below that can adopt it (`Kv::prefill`; a scored prompt
        // declines the adoption, so it reads zero here).
        prefilled = match &kv {
            _ if tokens.is_empty() => 1,
            Kv::Paged(lease) => tokens
                .len()
                .saturating_sub(lease.adopted_positions(lease.block_size())),
            Kv::Contiguous(_) => tokens.len(),
        };
        let from = tokens.len().saturating_sub(prefilled);
        progress(from, from);
        logits = if tokens.is_empty() {
            let l = kv.step(decoder, 0, pos);
            pos += 1;
            l
        } else {
            // Batched prefill: one pass over the prompt (shared weight
            // traffic on CPU; fewer per-token bookkeeping costs). Last
            // row's logits predict the first generated token — same as
            // the sequential loop this replaces (see unit test below).
            // When `FRINK_CHUNKED_PREFILL` is set, split long prompts
            // into chunks that reuse the same KV caches.
            pos = tokens.len();
            let tapped = tapped_base.as_mut().and_then(|d| {
                use frink_models::speculative::Drafter as _;
                let layers = d.target_layers().to_vec();
                let scored = params.prompt_logprobs.is_some();
                let (rows, features) = kv.prefill_tapped(decoder, &tokens, &layers, scored)?;
                d.observe_target(0, &tokens, &features);
                Some((rows, scored))
            });
            // Scoring the prompt needs a logit row per POSITION, which
            // is a separate entry point because it projects the
            // lm_head at every one instead of once
            // (`Kv::prefill_scored`). A request that did not ask keeps
            // the cheap path exactly as it was.
            if let Some((rows, scored)) = tapped {
                let last = rows.last().cloned().unwrap_or_default();
                if scored {
                    tokens_for_scoring = tokens.clone();
                    prompt_rows = rows;
                }
                last
            } else if params.prompt_logprobs.is_some() {
                let Some(rows) = kv.prefill_scored(decoder, &tokens) else {
                    // The paged store ran out of pages between
                    // admission and here. Typed rather than a panic:
                    // the store is shared, and another request taking
                    // the last page is a retry, not a defect.
                    return Err(DecodeError::KvPoolExhausted);
                };
                let last = rows.last().cloned().unwrap_or_default();
                tokens_for_scoring = tokens.clone();
                prompt_rows = rows;
                last
            } else {
                // The prefix cache is the only thing here that reads
                // these caches back; without one, the download is pure
                // cost.
                let done = |pos| progress(from, pos);
                kv.prefill(decoder, &tokens, prefix_cache.is_some(), &done)
            }
        };
    }

    let prefill_secs = prefill_start.elapsed().as_secs_f64();
    if let Some(feed) = &params.serving {
        feed.prefilled(prefill_start, prefilled);
    }
    progress(prompt_tokens.saturating_sub(prefilled), prompt_tokens);
    let decode_start = std::time::Instant::now();
    #[cfg(feature = "metal")]
    let kv_offload = cpu_kv_offload_enabled();
    let decode_token = |id: usize| tokenizer.decode(&[id]);

    // `logits` becomes the prediction for the position after each
    // generated token; every generated token gets exactly one
    // corresponding cache entry via the `step` closure below, matching
    // `prefix_cache`'s `pending_logits` expectations regardless of
    // whether the loop goes on to hit a stop sequence or max_tokens.
    // Time-to-first-token is stamped inside the `step` closure rather
    // than approximated as "prefill time": `step` is called immediately
    // after the first token is sampled, so this is the real moment the
    // user could have seen something. Threading it through the closure
    // instead of `sample_until_stop`'s signature keeps that function's
    // (already long) argument list unchanged, and the closure's mutable
    // borrow ends when it is dropped at the call's return.
    let first_token_at: std::cell::Cell<Option<std::time::Instant>> = std::cell::Cell::new(None);
    // Prompt-lookup drafting, when the request and the store allow it.
    //
    // No second checkpoint, so it costs no memory and no load time;
    // `Kv::step_batch` refuses the stores that cannot roll a rejected
    // draft back, which leaves this decision about the REQUEST alone.
    //
    // A grammar drafts like any other request, as in llama.cpp: a round
    // commits one draw at a time, so the grammar only sees tokens of
    // the answer (`sampling_loop::speculate`).
    //
    // An image prompt drafts nothing: a rejected draft is rolled
    // back by truncating the cache to a POSITION, and after an image the
    // positions run behind the rows.
    let draft_max = if media.is_some() {
        0
    } else {
        draft.map_or(crate::sampling_loop::DEFAULT_DRAFT_MAX, |d| d.max())
    };
    // `n` completions of ONE prompt, which is the whole reason the
    // field exists: the prefill above ran once and the forks below
    // start from it (`bc5074aa:docs/plans/done/several-completions-per-request.md`).
    let n = params.choices();
    // The forks are taken from the POST-PREFILL state, before choice 0
    // decodes into `kv` and mutates it. Cloning after would give
    // choices 1.. a cache that already holds choice 0's tokens, which
    // is a different prompt.
    let mut forks: Vec<Kv> = Vec::new();
    if n > 1 {
        // Forked rather than re-prefilled per choice. A caller who
        // asked for four and silently got four prefills paid four
        // times for the thing the field exists to avoid, with nothing
        // in the response saying so.
        match &mut kv {
            Kv::Contiguous(caches) => {
                forks = decoder
                    .fork_kv(caches, n - 1)
                    .into_iter()
                    .map(Kv::Contiguous)
                    .collect();
            }
            Kv::Paged(lease) => {
                // Copy-on-write: the full pages are shared and only the
                // part-written tail is copied, so the prompt is held
                // ONCE however many choices were asked for.
                for _ in 1..n {
                    // The forks taken so far drop on a refusal, returning
                    // their groups, so it costs nothing.
                    forks.push(Kv::Paged(lease.fork()?));
                }
            }
        }
    }

    let mut finishes: Vec<FinishReason> = Vec::with_capacity(n);
    // One entry per choice, each the per-token distributions that
    // choice was drawn from. EMPTY vectors when the request did not
    // ask for logprobs, which is every request until a route wires
    // `reports`.
    let mut choice_logprobs: Vec<crate::token_probs::PerTokenProbs> = Vec::with_capacity(n);
    let mut speculation = crate::draft_tally::Rounds::default();
    // Choice 0's ids and final logits are what the request tail
    // publishes: the prefix cache stores ONE continuation, and choice 0
    // is the one a later `n = 1` with the same seed reproduces.
    let mut answers: Vec<Vec<usize>> = Vec::with_capacity(n);
    let mut first_logits: Vec<f32> = Vec::new();

    // Built once here because both schedules below read the same list.
    let per_choice_params: Vec<GenerationParams> =
        (0..n).map(|choice| params.for_choice(choice)).collect();

    if n > 1 && params.interleave_choices {
        // A client reading `choices[].index` asked for the choices
        // together, so they are stepped a token at a time rather than
        // one completion after another (`crate::round_robin`). No
        // drafting: a speculative round commits a BLOCK, and bursts of
        // five tokens per choice are what this schedule exists to
        // avoid.
        let mut kvs: Vec<&mut Kv> = std::iter::once(&mut kv).chain(forks.iter_mut()).collect();
        let mut engines: Vec<ServerEngine> = kvs
            .drain(..)
            .map(|choice_kv| ServerEngine {
                decoder,
                kv: choice_kv,
                first_token_at: &first_token_at,
                #[cfg(feature = "metal")]
                kv_offload,
                ngram: None,
                drafter: None,
                checkpoint: None,
                rounds: Default::default(),
            })
            .collect();
        let contexts: Vec<crate::choice_stream::StepContext<'_>> = per_choice_params
            .iter()
            .map(|p| crate::choice_stream::StepContext {
                params: p,
                prompt_ids: &tokens,
                stop_tokens,
                decode_token: &decode_token,
            })
            .collect();
        let streams: Vec<crate::choice_stream::ChoiceStream> = per_choice_params
            .iter()
            .map(|p| crate::choice_stream::ChoiceStream::new(logits.clone(), pos, p))
            .collect();
        let outcomes = {
            let mut dyns: Vec<&mut dyn crate::sampling_loop::DecodeEngine> = engines
                .iter_mut()
                .map(|e| e as &mut dyn crate::sampling_loop::DecodeEngine)
                .collect();
            crate::round_robin::sample_round_robin(
                streams,
                &mut dyns,
                &contexts,
                &mut |ids| tokenizer.decode_bytes(ids),
                &mut emit,
            )?
        };
        for engine in &engines {
            speculation.merge(&engine.rounds);
        }
        drop(engines);
        for (choice, (finish, generated_ids, final_logits, choice_probs)) in
            outcomes.into_iter().enumerate()
        {
            finishes.push(finish);
            choice_logprobs.push(choice_probs);
            answers.push(generated_ids);
            if choice == 0 {
                first_logits = final_logits;
            }
        }
    } else {
        for choice in 0..n {
            let choice_params = &per_choice_params[choice];

            let choice_kv: &mut Kv = if choice == 0 {
                &mut kv
            } else {
                &mut forks[choice - 1]
            };
            let mut engine = ServerEngine {
                decoder,
                kv: choice_kv,
                first_token_at: &first_token_at,
                #[cfg(feature = "metal")]
                kv_offload,
                ngram: draft.filter(|_| draft_max > 0).and_then(|d| d.ngram()),
                drafter: (draft_max > 0)
                    .then(|| match draft {
                        Some(_) if tapped_base.is_some() => tapped_base
                            .as_ref()
                            .map(|base| ServerDrafter::Tapped(Box::new(base.clone()))),
                        Some(d) => d
                            .model
                            .as_ref()
                            .and_then(|m| m.speculator(&decoder.config))
                            .map(|s| ServerDrafter::Model(Box::new(s))),
                        None => Some(ServerDrafter::Lookup(
                            frink_models::speculative::PromptLookupSpeculator::new(
                                crate::sampling_loop::DRAFT_NGRAM,
                                draft_max,
                            ),
                        )),
                    })
                    .flatten(),
                checkpoint: None,
                rounds: Default::default(),
            };
            let (finish, generated_ids, final_logits, choice_probs) =
                crate::sampling_loop::sample_until_stop(
                    logits.clone(),
                    pos,
                    &tokens,
                    stop_tokens,
                    choice_params,
                    |ids| tokenizer.decode_bytes(ids),
                    &mut engine,
                    &mut |text: &str| emit(choice, text),
                    &decode_token,
                    draft_max,
                )?;
            // Read the counters out BEFORE the borrow ends, because this is
            // the engine's last use and it borrows `kv` and
            // `first_token_at` mutably.
            speculation.merge(&engine.rounds);
            finishes.push(finish);
            choice_logprobs.push(choice_probs);
            answers.push(generated_ids);
            if choice == 0 {
                first_logits = final_logits;
            }
        }
    }
    let decode_secs = decode_start.elapsed().as_secs_f64();
    logits = first_logits;
    // Everything after the last token -- the usage block and the three
    // places this request's KV may be published -- is
    // `crate::request_tail`. It is lifted out unchanged, and the seam
    // is not arbitrary: it is exactly the part that runs ONCE per
    // request rather than once per completion, which is what
    // `bc5074aa:docs/plans/done/several-completions-per-request.md` needs next.
    let usage = crate::request_tail::RequestTail {
        decoder,
        tokenizer,
        params,
        generation_prompt,
        tokens,
        answers,
        logits,
        kv,
        prompt_tokens,
        vocab_size,
        prefill_secs,
        decode_secs,
        prefill_start,
        first_token_at: first_token_at.get(),
        cached_tokens,
        speculation,
        kv_pool_configured: kv_pool.is_some(),
        radix_enabled: paged_kv.is_some_and(|c| c.radix.is_some()),
        prefix_cache,
        media,
    }
    .finish();

    let scored_ids = if prompt_rows.is_empty() {
        Vec::new()
    } else {
        tokens_for_scoring
    };
    Ok((
        finishes.into_iter().zip(choice_logprobs).collect(),
        prompt_rows,
        scored_ids,
        usage,
    ))
}

/// Shared sampling + stop-sequence-aware emission loop, given already-
/// primed `logits`/`pos` (the prompt has already been processed by the
/// caller) and a `step` closure that advances one position and returns
/// the new logits. Used by both `generate` (the GGUF path, whose own
/// KV-pool/prefix-cache-aware prompt priming stays separate above) and
/// `generate_engine` (any other `Engine`, with simpler priming and no
/// pooling/restoration) so the actual sampling/stop-sequence
/// correctness -- the part most worth not duplicating -- lives in
/// exactly one place. Returns the finish reason, the generated token
/// ids, and the final logits (the prediction for whatever would come
/// next), since `generate`'s prefix-cache storage needs both.
///
/// The generic counterpart to `generate`, for any `Engine` other than
/// `Decoder` (in practice, Kimi K3's `KimiEngine`). Deliberately
/// simpler: no KV block pool, no `PrefixCache` restoration -- Kimi's
/// KDA state is a fixed-size recurrent matrix that collapses history
/// irreversibly, so it can't support the truncate/restore operations
/// those features need (see `frink_models::engine`'s module docs). Every
/// request processes its full prompt from scratch against fresh
/// engine state.
pub fn generate_engine<E: Engine, T: TextTokenizer>(
    engine: &E,
    tokenizer: &T,
    stop_tokens: &StopTokens,
    bos_id: Option<usize>,
    prompt: crate::prompt_input::Prompt<'_>,
    params: &GenerationParams,
    mut emit: impl FnMut(&str),
    // A `Vec` for the same reason `generate` returns one: two shapes
    // for "what this request produced" is one more chance for a caller
    // to handle the simple case and forget the other. These engines
    // cannot fork a prefix and always answer with exactly one
    // (`crate::field_support` refuses more).
) -> Result<GenerationOutput, DecodeError> {
    let vocab_size = engine.vocab_size();
    // `Parse`, as the GGUF path above. See `Model::encode`.
    let tokens = prompt.tokens(tokenizer, bos_id);
    let prompt_tokens = tokens.len();
    if let Some(&bad) = tokens.iter().find(|&&t| t >= vocab_size) {
        return Err(DecodeError::TokenOutOfVocab {
            token: bad,
            vocab_size,
        });
    }

    let mut state = engine.new_state();
    let mut pos = 0;
    let prefill_start = std::time::Instant::now();
    let progress = |done| {
        if let Some(live) = &params.live {
            live.prompt(prompt_tokens, None, done);
        }
    };
    progress(0);
    let logits = if tokens.is_empty() {
        let l = engine.try_forward_token(0, pos, &mut state)?;
        pos += 1;
        l
    } else {
        // Batched where the engine has a batched prompt path (Gemma-4 on
        // Metal), one token at a time otherwise; see `Engine::prefill`.
        let l = engine.try_prefill(&tokens, pos, &mut state)?;
        pos += tokens.len();
        l
    };
    let prefill_secs = prefill_start.elapsed().as_secs_f64();
    if let Some(feed) = &params.serving {
        // `pos` is every position just run: the whole prompt, or the
        // one bootstrap token an empty prompt needs.
        feed.prefilled(prefill_start, pos);
    }
    progress(prompt_tokens);
    let decode_start = std::time::Instant::now();

    // Timed for the same reason the `Decoder` path is: a UI that has to
    // wall-clock these engines instead cannot separate prefill from
    // decode, and Kimi/MLA prefill is sequential (one forward per prompt
    // token), so the two phases differ by more here, not less.
    let mut first_token_at: Option<std::time::Instant> = None;
    let (finish, generated_ids, _final_logits, probs) = crate::sampling_loop::sample_until_stop(
        logits,
        pos,
        &tokens,
        stop_tokens,
        params,
        |ids| tokenizer.decode_bytes(ids),
        &mut Stepper {
            engine,
            state: &mut state,
            first_token_at: &mut first_token_at,
        },
        &mut emit,
        &|id: usize| tokenizer.decode(&[id]),
        0,
    )?;
    let decode_secs = decode_start.elapsed().as_secs_f64();

    let mut usage =
        Usage::new(prompt_tokens, generated_ids.len()).with_timings(prefill_secs, decode_secs);
    if let Some(at) = first_token_at {
        usage = usage.with_ttft(at.duration_since(prefill_start).as_secs_f64());
    }
    // These engines serve thinking checkpoints (Kimi, GLM-5.2), so they
    // price the thinking the same way the `Decoder` path does.
    let usage = crate::reasoning_tokens::priced(
        usage,
        params.reasoning,
        prompt.generation_prompt(),
        &[&generated_ids],
        |ids| tokenizer.decode(ids),
    );
    Ok((vec![(finish, probs)], Vec::new(), Vec::new(), usage))
}

/// A dedicated engine and its sequence, fed by the sampling loop.
struct Stepper<'a, E: Engine> {
    engine: &'a E,
    state: &'a mut E::State,
    first_token_at: &'a mut Option<std::time::Instant>,
}

impl<E: Engine> crate::sampling_loop::DecodeEngine for Stepper<'_, E> {
    fn step(&mut self, token: usize, pos: usize) -> Result<Vec<f32>, DecodeError> {
        self.first_token_at
            .get_or_insert_with(std::time::Instant::now);
        Ok(self.engine.try_forward_token(token, pos, self.state)?)
    }
}
