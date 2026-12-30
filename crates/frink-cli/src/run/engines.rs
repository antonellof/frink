//! `frink run` for the dedicated engines (MLA, Gemma-4, GLM-5.2, Inkling 2), which
//! do not go through `Decoder`. Moved out of `run.rs` verbatim.

use super::*;

/// Dense-lead DeepSeek-2 / Mistral-4 path via [`MlaEngine`].
pub(super) fn run_mla_infer(
    args: InferArgs,
    path: &Path,
    file: &ShardedGguf,
) -> anyhow::Result<()> {
    run_token_engine(args, path, file, "MLA", |path, _args| {
        let served = load_mla_engine_from_path(path).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Mla(engine) = served else {
            anyhow::bail!("expected ServedEngine::Mla");
        };
        Ok(engine)
    })
}

/// Inkling 2 (`inkling2`, `inkling2_loop`) via
/// [`frink_models::Inkling2Engine`], on the host store the banner
/// announced.
pub(super) fn run_inkling2_infer(
    args: InferArgs,
    path: &Path,
    file: &ShardedGguf,
) -> anyhow::Result<()> {
    run_token_engine(args, path, file, "Inkling2", |path, args| {
        let served = frink_models::load_inkling2_engine_from_path(path)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Inkling2(engine) = served else {
            anyhow::bail!("expected ServedEngine::Inkling2");
        };
        let mut engine = *engine;
        engine.kv_dtype =
            frink_models::engine_kv_dtype("Inkling 2", super::host_kv_types_for(args)?)
                .map_err(anyhow::Error::msg)?;
        engine.flash_attn = super::flash_attn_for(args)?;
        Ok(engine)
    })
}

/// DeepSeek-V4 and V4.1 (`deepseek4`, `deepseek41`) via [`frink_models::Deepseek4Engine`], on
/// the host or, V4 alone, whole on Metal, its experts streamed when the
/// budget says so, which the host alone does.
pub(super) fn run_deepseek4_infer(
    args: InferArgs,
    path: &Path,
    file: &ShardedGguf,
) -> anyhow::Result<()> {
    let positions = match args.ctx_size {
        ContextSize::Tokens(n) => Some(n),
        ContextSize::Auto | ContextSize::FromModel => file
            .metadata_u64("deepseek4.context_length")
            .map(|n| n as usize),
    };
    let budget = super::expert_cache_budget(file, positions)?;
    run_token_engine(args, path, file, "DeepSeek-V4", |path, args| {
        let served = frink_models::load_deepseek4_engine_from_path(path, budget)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Deepseek4(engine) = served else {
            anyhow::bail!("expected ServedEngine::Deepseek4");
        };
        let mut engine = *engine;
        engine.kv_dtype =
            frink_models::engine_kv_dtype("DeepSeek-V4", super::host_kv_types_for(args)?)
                .map_err(anyhow::Error::msg)?;
        engine.flash_attn = super::flash_attn_for(args)?;
        if frink_models::offload::asks_for_a_device(Some(args.n_gpu_layers), args.device) {
            engine.require_device().map_err(anyhow::Error::msg)?;
        }
        eprintln!("frink: DeepSeek-V4 runs on {}", engine.placement());
        Ok(engine)
    })
}

/// Mistral 5 (`nemochonk`) via [`frink_models::NemochonkEngine`], on the
/// host, its experts streamed when the budget says so.
pub(super) fn run_nemochonk_infer(
    args: InferArgs,
    path: &Path,
    file: &ShardedGguf,
) -> anyhow::Result<()> {
    let budget = super::expert_cache_budget(file, None)?;
    run_token_engine(args, path, file, "NemoChonk", |path, args| {
        let served = frink_models::load_nemochonk_engine_from_path(path, budget)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Nemochonk(engine) = served else {
            anyhow::bail!("expected ServedEngine::Nemochonk");
        };
        let mut engine = *engine;
        engine.kv_dtype =
            frink_models::engine_kv_dtype("NemoChonk", super::host_kv_types_for(args)?)
                .map_err(anyhow::Error::msg)?;
        engine.flash_attn = super::flash_attn_for(args)?;
        Ok(engine)
    })
}

/// Qwen4 (`qwen4exp`) via [`frink_models::Qwen4expEngine`], on the host
/// or whole on Metal, its experts streamed when the budget says so, which
/// the host alone does.
pub(super) fn run_qwen4exp_infer(
    args: InferArgs,
    path: &Path,
    file: &ShardedGguf,
) -> anyhow::Result<()> {
    let budget = super::expert_cache_budget(file, None)?;
    let choice = speculation::drafters(&args)?;
    let speculate = choice.as_ref().map(|choice| {
        let model = path.to_string_lossy();
        move |engine: &frink_models::Qwen4expEngine, answer: speculation::Answer| {
            speculation::run_qwen4exp_speculative(&model, engine, choice, answer)
        }
    });
    let load = |path: &Path, args: &InferArgs| {
        let served = frink_models::load_qwen4exp_engine_from_path(path, budget)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Qwen4exp(engine) = served else {
            anyhow::bail!("expected ServedEngine::Qwen4exp");
        };
        let mut engine = *engine;
        engine.kv_dtype = frink_models::engine_kv_dtype("Qwen4", super::host_kv_types_for(args)?)
            .map_err(anyhow::Error::msg)?;
        engine.flash_attn = super::flash_attn_for(args)?;
        if frink_models::offload::asks_for_a_device(Some(args.n_gpu_layers), args.device) {
            engine.require_device().map_err(anyhow::Error::msg)?;
        }
        Ok(engine)
    };
    run_engine(args, path, file, "Qwen4", load, speculate)
}

/// GLM-5.3-Flash (`glm5-next`) via [`frink_models::Glm5NextEngine`], on the
/// host or whole on Metal, its experts streamed when the budget says so,
/// which the host alone does.
pub(super) fn run_glm5_next_infer(
    args: InferArgs,
    path: &Path,
    file: &ShardedGguf,
) -> anyhow::Result<()> {
    let budget = super::expert_cache_budget(file, None)?;
    run_token_engine(args, path, file, "GLM-5.3-Flash", |path, args| {
        let served = frink_models::load_glm5_next_engine_from_path(path, budget)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Glm5Next(engine) = served else {
            anyhow::bail!("expected ServedEngine::Glm5Next");
        };
        let mut engine = *engine;
        engine.kv_dtype =
            frink_models::engine_kv_dtype("GLM-5.3-Flash", super::host_kv_types_for(args)?)
                .map_err(anyhow::Error::msg)?;
        engine.flash_attn = super::flash_attn_for(args)?;
        if frink_models::offload::asks_for_a_device(Some(args.n_gpu_layers), args.device) {
            engine.require_device().map_err(anyhow::Error::msg)?;
        }
        Ok(engine)
    })
}

/// The run loop of an engine that takes its prompt through
/// [`Engine::prefill`] and decodes token by token: one body for every
/// such engine, `load` being the only part that differs.
fn run_token_engine<E: Engine>(
    args: InferArgs,
    path: &Path,
    file: &ShardedGguf,
    label: &str,
    load: impl FnOnce(&Path, &InferArgs) -> anyhow::Result<E>,
) -> anyhow::Result<()> {
    let undrafted = None::<fn(&E, speculation::Answer) -> anyhow::Result<()>>;
    run_engine(args, path, file, label, load, undrafted)
}

/// [`run_token_engine`], and `speculate` for the answer of an engine that
/// drafts.
fn run_engine<E: Engine>(
    args: InferArgs,
    path: &Path,
    file: &ShardedGguf,
    label: &str,
    load: impl FnOnce(&Path, &InferArgs) -> anyhow::Result<E>,
    speculate: Option<impl FnOnce(&E, speculation::Answer) -> anyhow::Result<()>>,
) -> anyhow::Result<()> {
    let tokenizer = GgufTokenizer::from_gguf(file)?;
    // Not just `eos_token_id`: Llama-3 ends a turn with `<|eot_id|>` and
    // gemma-4 with `<turn|>`, neither of which is the metadata EOS.
    let stop_tokens = frink_models::tokenizer::StopTokens::from_gguf(file);
    let suppressed = frink_models::tokenizer::SuppressedTokens::from_gguf(file)?;
    let bos_id = file
        .metadata_u64("tokenizer.ggml.bos_token_id")
        .map(|v| v as usize);
    let arch = file
        .metadata_str("general.architecture")
        .unwrap_or("unknown");
    let gguf_ctx = file
        .metadata_u64(&format!("{arch}.context_length"))
        .map(|v| v as usize)
        .unwrap_or(4096);
    let ctx_size = resolve_ctx_size(&args, path, gguf_ctx)?;

    let media = media::load(&args)?;
    let prompt = final_prompt(&args, file)?;

    eprintln!(
        "frink: loading {} as {label} engine (tokenizer={}, ctx={ctx_size})",
        args.model.as_deref().unwrap_or("?"),
        tokenizer.kind()
    );
    let load_t = Instant::now();
    let mut engine = load(path, &args)?;
    engine.apply_runtime_context(ctx_size);
    eprintln!("frink: loaded in {:.2}s", load_t.elapsed().as_secs_f64());

    let (tokens, with_images) =
        prompt_tokens(media.as_ref(), &prompt, &tokenizer, file, bos_id, ctx_size)?;
    // An image's rows count, though they advance the position by less.
    let prompt_rows = with_images.as_ref().map_or(tokens.len(), |t| t.rows);
    let vocab_size = Engine::vocab_size(&engine);
    if let Some(&bad) = tokens.iter().find(|&&t| t >= vocab_size) {
        anyhow::bail!("prompt token {bad} outside vocab_size {vocab_size}");
    }
    super::prompt::check_fits(prompt_rows, ctx_size)?;

    let room = ctx_size - prompt_rows;
    let max_new = if args.n_predict < 0 {
        room
    } else {
        (args.n_predict as usize).min(room)
    };

    let sampling = args.sampling(Some(&tokenizer), ctx_size, &suppressed)?;
    let sampler = Sampler::new(seed_from_args(args.seed));
    let mut step = token_step(
        &args,
        sampler,
        &tokenizer,
        &stop_tokens,
        engine.vocab_size(),
    )?;

    // Before the timer, never inside it: the first forward pass
    // builds every pipeline and allocates every buffer, and that
    // cost divided by a short prompt is what made this line read
    // 12.64 t/s where llama.cpp reads 197.7 for the same file.
    crate::cli_output::warm_up_engine(&engine, args.warmup_enabled())?;
    if let Some(speculate) = speculate {
        let answer = speculation::Answer {
            args: &args,
            tokenizer: &tokenizer,
            tokens: &tokens,
            max_new,
            sampling: &sampling,
            step,
            stop_tokens: &stop_tokens,
        };
        return speculate(&engine, answer);
    }
    let mut state = Engine::new_state(&engine);
    let prefill_t = Instant::now();
    let (logits, pos) = if let Some(prompt) = with_images {
        let mut target = engine
            .image_target(&mut state)
            .ok_or_else(|| anyhow::anyhow!("--image: the {label} engine takes no images"))?;
        let done = media::prefill(&mut *target, prompt)?;
        (done.logits, done.n_past)
    } else if tokens.is_empty() {
        (engine.try_forward_token(0, 0, &mut state)?, 1)
    } else {
        // `Engine::prefill`: batched where the engine has a batched
        // prompt path (Gemma-4 on Metal), one token at a time otherwise.
        (engine.try_prefill(&tokens, 0, &mut state)?, tokens.len())
    };
    let prefill_secs = prefill_t.elapsed().as_secs_f64();

    let mut stdout = io::stdout().lock();
    let decode_t = Instant::now();
    let looped = TextLoop {
        prompt: &tokens,
        max_new,
        tokenizer: &tokenizer,
        stop_tokens: &run_stops(&args, &stop_tokens),
        stop_strings: &[],
        special: args.special_text(),
    };
    let generated = looped
        .run(
            logits,
            |row, window| step.next(row, &sampling, window),
            |token, n| Ok(engine.try_forward_token(token, pos + n, &mut state)?),
            |piece| print_piece(&mut stdout, piece),
        )?
        .ids;
    let decode_secs = decode_t.elapsed().as_secs_f64();
    writeln!(stdout)?;

    crate::cli_output::Timings {
        prompt_tokens: prompt_rows,
        prompt_secs: prefill_secs,
        predicted_tokens: generated.len(),
        predicted_secs: decode_secs,
    }
    .print(&mut io::stderr())?;
    Ok(())
}

/// GLM-5.2 / GLM4-family path via [`Glm52Engine`].
///
/// Gemma-4 dedicated path via [`frink_models::Gemma4Engine`].
pub(super) fn run_gemma4_infer(
    args: InferArgs,
    path: &Path,
    file: &ShardedGguf,
) -> anyhow::Result<()> {
    let tokenizer = GgufTokenizer::from_gguf(file)?;
    // Not just `eos_token_id`: Llama-3 ends a turn with `<|eot_id|>` and
    // gemma-4 with `<turn|>`, neither of which is the metadata EOS.
    let stop_tokens = frink_models::tokenizer::StopTokens::from_gguf(file);
    let suppressed = frink_models::tokenizer::SuppressedTokens::from_gguf(file)?;
    let bos_id = file
        .metadata_u64("tokenizer.ggml.bos_token_id")
        .map(|v| v as usize);
    let arch = file
        .metadata_str("general.architecture")
        .unwrap_or("unknown");
    let gguf_ctx = file
        .metadata_u64(&format!("{arch}.context_length"))
        .map(|v| v as usize)
        .unwrap_or(4096);
    let ctx_size = resolve_ctx_size(&args, path, gguf_ctx)?;

    let prompt = final_prompt(&args, file)?;

    eprintln!(
        "frink: loading {} as Gemma4 engine (tokenizer={}, ctx={ctx_size})",
        args.model.as_deref().unwrap_or("?"),
        tokenizer.kind()
    );
    let load_t = Instant::now();
    let served = load_gemma4_engine_from_path(path).map_err(|e| anyhow::anyhow!("{e}"))?;
    let ServedEngine::Gemma4(engine) = served else {
        anyhow::bail!("expected ServedEngine::Gemma4");
    };
    let mut engine = *engine;
    // The host store the banner announced (`run::host_kv_types_for`).
    engine.kv_dtype = frink_models::engine_kv_dtype("Gemma-4", super::host_kv_types_for(&args)?)
        .map_err(anyhow::Error::msg)?;
    engine.flash_attn = super::flash_attn_for(&args)?;
    eprintln!("frink: loaded in {:.2}s", load_t.elapsed().as_secs_f64());

    let mut tokens = tokenizer.encode(&prompt, SpecialTokens::Parse);
    frink_models::tokenizer::prepend_bos(
        &mut tokens,
        bos_id.filter(|_| frink_models::tokenizer::should_add_bos_token(file)),
    );
    let vocab_size = Engine::vocab_size(&engine);
    if let Some(&bad) = tokens.iter().find(|&&t| t >= vocab_size) {
        anyhow::bail!("prompt token {bad} outside vocab_size {vocab_size}");
    }
    if tokens.len() >= ctx_size {
        anyhow::bail!(
            "prompt length {} >= context size {ctx_size}; raise -c or shorten prompt",
            tokens.len()
        );
    }

    let room = ctx_size - tokens.len();
    let max_new = if args.n_predict < 0 {
        room
    } else {
        (args.n_predict as usize).min(room)
    };

    let sampling = args.sampling(Some(&tokenizer), ctx_size, &suppressed)?;
    let sampler = Sampler::new(seed_from_args(args.seed));
    let mut step = token_step(
        &args,
        sampler,
        &tokenizer,
        &stop_tokens,
        engine.vocab_size(),
    )?;
    let mut state = Engine::new_state(&engine);

    // Before the timer, never inside it: the first forward pass
    // builds every pipeline and allocates every buffer, and that
    // cost divided by a short prompt is what made this line read
    // 12.64 t/s where llama.cpp reads 197.7 for the same file.
    crate::cli_output::warm_up_engine(&engine, args.warmup_enabled())?;
    let prefill_t = Instant::now();
    let mut pos = 0usize;
    let logits = if tokens.is_empty() {
        let l = engine.try_forward_token(0, 0, &mut state)?;
        pos = 1;
        l
    } else {
        // `Engine::prefill`: batched where the engine has a batched
        // prompt path (Gemma-4 on Metal), one token at a time otherwise.
        let last = engine.try_prefill(&tokens, pos, &mut state)?;
        pos += tokens.len();
        last
    };
    let prefill_secs = prefill_t.elapsed().as_secs_f64();

    let mut stdout = io::stdout().lock();
    let decode_t = Instant::now();
    let looped = TextLoop {
        prompt: &tokens,
        max_new,
        tokenizer: &tokenizer,
        stop_tokens: &run_stops(&args, &stop_tokens),
        stop_strings: &[],
        special: args.special_text(),
    };
    let generated = looped
        .run(
            logits,
            |row, window| step.next(row, &sampling, window),
            |token, n| Ok(engine.try_forward_token(token, pos + n, &mut state)?),
            |piece| print_piece(&mut stdout, piece),
        )?
        .ids;
    let decode_secs = decode_t.elapsed().as_secs_f64();
    writeln!(stdout)?;

    let prompt_n = tokens.len();
    let gen_n = generated.len();
    crate::cli_output::Timings {
        prompt_tokens: prompt_n,
        prompt_secs: prefill_secs,
        predicted_tokens: gen_n,
        predicted_secs: decode_secs,
    }
    .print(&mut io::stderr())?;
    Ok(())
}

/// GLM-5.2 / GLM4-family path via [`Glm52Engine`].
pub(super) fn run_glm52_infer(
    args: InferArgs,
    path: &Path,
    file: &ShardedGguf,
) -> anyhow::Result<()> {
    let tokenizer = GgufTokenizer::from_gguf(file)?;
    // Not just `eos_token_id`: Llama-3 ends a turn with `<|eot_id|>` and
    // gemma-4 with `<turn|>`, neither of which is the metadata EOS.
    let stop_tokens = frink_models::tokenizer::StopTokens::from_gguf(file);
    let suppressed = frink_models::tokenizer::SuppressedTokens::from_gguf(file)?;
    let bos_id = file
        .metadata_u64("tokenizer.ggml.bos_token_id")
        .map(|v| v as usize);
    let arch = file
        .metadata_str("general.architecture")
        .unwrap_or("unknown");
    let gguf_ctx = file
        .metadata_u64(&format!("{arch}.context_length"))
        .map(|v| v as usize)
        .unwrap_or(4096);
    let ctx_size = resolve_ctx_size(&args, path, gguf_ctx)?;

    let prompt = final_prompt(&args, file)?;

    eprintln!(
        "frink: loading {} as GLM-5.2 engine (tokenizer={}, ctx={ctx_size})",
        args.model.as_deref().unwrap_or("?"),
        tokenizer.kind()
    );
    let load_t = Instant::now();
    let served = load_glm52_engine_from_path(path).map_err(|e| anyhow::anyhow!("{e}"))?;
    let ServedEngine::Glm52(engine) = served else {
        anyhow::bail!("expected ServedEngine::Glm52");
    };
    eprintln!("frink: loaded in {:.2}s", load_t.elapsed().as_secs_f64());

    let mut tokens = tokenizer.encode(&prompt, SpecialTokens::Parse);
    frink_models::tokenizer::prepend_bos(
        &mut tokens,
        bos_id.filter(|_| frink_models::tokenizer::should_add_bos_token(file)),
    );
    let vocab_size = Engine::vocab_size(&engine);
    if let Some(&bad) = tokens.iter().find(|&&t| t >= vocab_size) {
        anyhow::bail!("prompt token {bad} outside vocab_size {vocab_size}");
    }
    if tokens.len() >= ctx_size {
        anyhow::bail!(
            "prompt length {} >= context size {ctx_size}; raise -c or shorten prompt",
            tokens.len()
        );
    }

    let room = ctx_size - tokens.len();
    let max_new = if args.n_predict < 0 {
        room
    } else {
        (args.n_predict as usize).min(room)
    };

    let sampling = args.sampling(Some(&tokenizer), ctx_size, &suppressed)?;
    let sampler = Sampler::new(seed_from_args(args.seed));
    let mut step = token_step(
        &args,
        sampler,
        &tokenizer,
        &stop_tokens,
        engine.vocab_size(),
    )?;
    let mut state = Engine::new_state(&engine);

    // Before the timer, never inside it: the first forward pass
    // builds every pipeline and allocates every buffer, and that
    // cost divided by a short prompt is what made this line read
    // 12.64 t/s where llama.cpp reads 197.7 for the same file.
    crate::cli_output::warm_up_engine(&engine, args.warmup_enabled())?;
    let prefill_t = Instant::now();
    let mut pos = 0usize;
    let logits = if tokens.is_empty() {
        let l = engine.try_forward_token(0, 0, &mut state)?;
        pos = 1;
        l
    } else {
        // `Engine::prefill`: batched where the engine has a batched
        // prompt path (Gemma-4 on Metal), one token at a time otherwise.
        let last = engine.try_prefill(&tokens, pos, &mut state)?;
        pos += tokens.len();
        last
    };
    let prefill_secs = prefill_t.elapsed().as_secs_f64();

    let mut stdout = io::stdout().lock();
    let decode_t = Instant::now();
    let looped = TextLoop {
        prompt: &tokens,
        max_new,
        tokenizer: &tokenizer,
        stop_tokens: &run_stops(&args, &stop_tokens),
        stop_strings: &[],
        special: args.special_text(),
    };
    let generated = looped
        .run(
            logits,
            |row, window| step.next(row, &sampling, window),
            |token, n| Ok(engine.try_forward_token(token, pos + n, &mut state)?),
            |piece| print_piece(&mut stdout, piece),
        )?
        .ids;
    let decode_secs = decode_t.elapsed().as_secs_f64();
    writeln!(stdout)?;

    let prompt_n = tokens.len();
    let gen_n = generated.len();
    crate::cli_output::Timings {
        prompt_tokens: prompt_n,
        prompt_secs: prefill_secs,
        predicted_tokens: gen_n,
        predicted_secs: decode_secs,
    }
    .print(&mut io::stderr())?;
    crate::cli_output::print_exiting(&mut io::stderr())?;

    Ok(())
}

/// Refuses every flag the dedicated engines (MLA, Gemma-4, GLM-5.2, Inkling 2)
/// would accept and not honour. They do not go through `Decoder`, so
/// adapters, a draft model and a partial offload never reach them.
///
/// The destructure has no `..`: a field added to [`InferArgs`] does not
/// compile until somebody decides here whether these engines honour it.
pub(super) fn refuse_what_dedicated_engines_ignore(
    args: &InferArgs,
    arch: &str,
    file: &ShardedGguf,
) -> anyhow::Result<()> {
    let InferArgs {
        model: _,
        hf_repo: _,
        hf_file: _,
        offline: _,
        presence_penalty: _,
        frequency_penalty: _,
        prompt: _,
        file: _,
        mmproj,
        image,
        // Where a projector's encoder runs: read only with `--mmproj`,
        // which is refused below but for Qwen4 (`media::load`).
        mmproj_offload: _,
        no_mmproj_offload: _,
        n_predict: _,
        ctx_size: _,
        strict_budget: _,
        threads: _,
        temperature: _,
        // Through `sampling()` (dynatemp), `check_sampler_flags`
        // (mirostat) and the shared `TokenStep` (logit bias), which
        // every engine loop samples with.
        dynatemp_range: _,
        dynatemp_exp: _,
        mirostat: _,
        mirostat_lr: _,
        mirostat_ent: _,
        logit_bias: _,
        top_k: _,
        top_p: _,
        grammar: _,
        grammar_file: _,
        json_schema: _,
        // Through `grammar_source`, like the three above.
        json_schema_file: _,
        min_p: _,
        repeat_last_n: _,
        repeat_penalty: _,
        typical_p: _,
        top_n_sigma: _,
        xtc_probability: _,
        xtc_threshold: _,
        dry_multiplier: _,
        dry_base: _,
        dry_allowed_length: _,
        dry_penalty_last_n: _,
        dry_sequence_breaker: _,
        samplers: _,
        sampler_seq: _,
        seed: _,
        device: _,
        list_devices: _,
        n_gpu_layers,
        model_draft,
        lora,
        lora_scaled,
        draft_max: _,
        draft_min: _,
        spec,
        draft_p_min: _,
        system: _,
        // Settled for every path by `InferArgs::apply_llama_flags`
        // before this runs: read into `system`, refused, an env var, or
        // a stderr setting the shared `cli_output` printers obey.
        system_prompt_file: _,
        jinja: _,
        no_jinja: _,
        chat_template: _,
        chat_template_file: _,
        chat_template_kwargs: _,
        reasoning: _,
        reasoning_effort: _,
        reasoning_preserve: _,
        no_reasoning_preserve: _,
        template_flags: _,
        flash_attn: _,
        load_mode: _, // checked as it is parsed
        hf_token: _,
        show_timings: _,
        no_show_timings: _,
        color: _,
        // Each engine passes `warmup_enabled()` to `warm_up_engine`.
        warmup: _,
        no_warmup: _,
        no_cnv: _,
        single_turn: _,
        escape: _,
        no_escape: _,
        ignore_eos: _,
        // Read by the text loop.
        special: _,
        verbose_prompt: _,
        ctk: _,
        ctv: _,
        rope,
    } = args;
    let qwen4 = arch == frink_models::QWEN4EXP_ARCH;
    if (mmproj.is_some() || !image.is_empty()) && !qwen4 {
        anyhow::bail!(
            "--mmproj / --image: the {arch} engine has no multimodal projector (image input is \
             served on the generic decoder and for Qwen4, docs/plans/multimodal.md); \
             refusing rather than dropping the image"
        );
    }
    let rope = rope.overrides()?;
    if !rope.is_empty() {
        anyhow::bail!(
            "{} is not implemented for the {arch} engine (only the generic decoder applies \
             llama.cpp's RoPE overrides); refusing rather than rotating at the model's values",
            rope.flags()
        );
    }
    if !lora.is_empty() || !lora_scaled.is_empty() {
        anyhow::bail!(
            "--lora is not implemented for the {arch} engine (only the generic decoder \
             attaches adapters); refusing rather than running the base weights"
        );
    }
    // Qwen4 drafts, and refuses by name what does not draft for it
    // (`Qwen4expHead::chosen`).
    let asked = model_draft.is_some()
        || spec.types().is_some_and(|t| t != "none")
        || spec.sizes().is_some();
    if asked && !qwen4 {
        anyhow::bail!(
            "--model-draft and --spec-type are not implemented for the {arch} engine (only the \
             generic decoder and Qwen4 speculate); refusing rather than decoding without the draft"
        );
    }
    // Some engines' device path is Metal's. A build without it has none,
    // so an explicit offload there is refused rather than run on the
    // host; with Metal, all layers or none, as for every dedicated engine.
    let explicit_offload = matches!(n_gpu_layers, GpuLayers::All)
        || matches!(n_gpu_layers, GpuLayers::Count(n) if *n > 0);
    if let Some(issue) = frink_models::metal_only_engine_issue(arch) {
        if explicit_offload && !cfg!(feature = "metal") {
            anyhow::bail!(
                "--n-gpu-layers: the {arch} engine's device path is Metal only (no CUDA or \
                 Vulkan path yet, {issue}); refusing rather than running every layer on the \
                 host. Pass -ngl 0, or build with --features metal"
            );
        }
    }
    if frink_models::is_host_only_arch(arch) && explicit_offload {
        anyhow::bail!(
            "--n-gpu-layers: the {arch} engine runs on the host CPU only (no Metal, CUDA or \
             Vulkan path yet, #538); refusing rather than running every layer on the host. Pass \
             -ngl 0"
        );
    }
    if let GpuLayers::Count(n) = n_gpu_layers {
        if *n > 0 {
            let n_layers = file
                .metadata_u64(&format!("{arch}.block_count"))
                .ok_or_else(|| anyhow::anyhow!("--n-gpu-layers {n}: {arch}.block_count missing"))?;
            n_gpu_layers.check_supported(n_layers as usize)?;
        }
    }
    Ok(())
}
