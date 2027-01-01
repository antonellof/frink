//! Minimal greedy decode used by [`crate::verify`].
//!
//! Deliberately independent of `run.rs`: this is a reference harness, and
//! it should not drift when the CLI's prompt handling, chat templating or
//! sampling changes. Raw prompt, no chat template, greedy argmax.

use anyhow::Context;
use frink_core::attention::FlashAttn;
use frink_core::cache::KvCache;
use frink_core::kernel_registry::Backend;
use frink_gguf::ShardedGguf;
use frink_models::config::ModelConfig;
use frink_models::decoder::Decoder;
use frink_models::engine::Engine;
use frink_models::engine_factory::{
    load_gemma4_engine_from_path, load_mla_dsa_engine_from_path, load_mla_engine_from_path,
    select_engine_kind, SelectedEngineKind, ServedEngine,
};
use frink_models::tokenizer::{
    GgufBpeTokenizer, GgufPlamo2Tokenizer, GgufRwkvTokenizer, GgufSpmTokenizer,
    GgufUnigramTokenizer, SpecialTokens,
};
use frink_models::{StepFailed, GEMMA4_ARCHES};
use std::path::Path;

enum Tok {
    Bpe(Box<GgufBpeTokenizer>),
    Spm(GgufSpmTokenizer),
    Unigram(Box<GgufUnigramTokenizer>),
    Plamo2(Box<GgufPlamo2Tokenizer>),
    Rwkv(Box<GgufRwkvTokenizer>),
}

impl Tok {
    fn encode(&self, text: &str, specials: SpecialTokens) -> Vec<usize> {
        match self {
            Tok::Bpe(t) => t
                .encode(text, specials)
                .into_iter()
                .map(|i| i as usize)
                .collect(),
            Tok::Spm(t) => t
                .encode(text, specials)
                .into_iter()
                .map(|i| i as usize)
                .collect(),
            Tok::Unigram(t) => t
                .encode(text, specials)
                .into_iter()
                .map(|i| i as usize)
                .collect(),
            Tok::Rwkv(t) => t
                .encode(text, specials)
                .into_iter()
                .map(|i| i as usize)
                .collect(),
            Tok::Plamo2(t) => t
                .encode(text, specials)
                .into_iter()
                .map(|i| i as usize)
                .collect(),
        }
    }
}

/// One greedy step: the two highest logits, best first. `first.0` is
/// the token taken; `second` is there so a divergence between two
/// backends can be read as a near tie or as a wrong kernel.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Top2 {
    pub first: (u32, f32),
    pub second: (u32, f32),
}

/// Greedy-decodes `n` tokens from `prompt` and returns each step's top
/// two logits plus the prompt's tokenized length.
///
/// Stops early at EOS — a shorter sequence still compares correctly,
/// because the caller checks length as well as contents.
///
/// `prompt_tokens`, when set, stretches the prompt to exactly that many
/// tokens by repeating it (BOS kept once, at the front). This exists
/// because the prefill attention kernels — the ones this tool is meant
/// to catch — are gated on batch size (`n_q >= 8` for `fa_ext`), so a
/// short prompt verifies the decode path twice and the prefill path
/// never. Repeated text is fine: the check is kernel agreement, not
/// output quality.
pub fn greedy_token_ids(
    path: &Path,
    prompt: &str,
    specials: SpecialTokens,
    n: usize,
    prompt_tokens: Option<usize>,
) -> anyhow::Result<(Vec<Top2>, usize)> {
    // Inkling 2 runs on its own engine: the prompt through its prefill,
    // then greedy steps, on whichever backend this child selected.
    {
        let (file, tokens, eos, _) = tokenize_checkpoint(path, prompt, specials, prompt_tokens)?;
        let arch = file
            .metadata_str("general.architecture")
            .unwrap_or_default();
        if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Inkling2)) {
            let served = frink_models::load_inkling2_engine_from_path(path)
                .map_err(|e| anyhow::anyhow!("{e}"))?;
            let ServedEngine::Inkling2(engine) = served else {
                anyhow::bail!("expected Inkling2Engine for an inkling2 checkpoint");
            };
            return Ok((
                greedy_engine(engine.as_ref(), &tokens, eos, n)?,
                tokens.len(),
            ));
        }
    }
    let (decoder, tokens, eos) = load_and_tokenize(path, prompt, specials, prompt_tokens)?;

    let mut caches: Vec<KvCache> = decoder.config.new_kv_caches();

    let prompt_len = tokens.len();
    let mut logits = decoder.forward_batch_last(&tokens, 0, &mut caches);
    let mut out = Vec::with_capacity(n);
    for pos in (prompt_len..).take(n) {
        let step = top2(&logits);
        let next = step.first.0 as usize;
        out.push(step);
        if Some(next) == eos {
            break;
        }
        logits = decoder.forward_token(next, pos, &mut caches);
    }
    Ok((out, prompt_len))
}

/// [`greedy_token_ids`]'s loop over an [`Engine`]: the prompt through
/// `prefill`, then up to `n` greedy steps, stopping at `eos`.
fn greedy_engine<E: Engine + ?Sized>(
    engine: &E,
    tokens: &[usize],
    eos: Option<usize>,
    n: usize,
) -> Result<Vec<Top2>, StepFailed> {
    let mut state = engine.new_state();
    let mut logits = engine.try_prefill(tokens, 0, &mut state)?;
    let mut out = Vec::with_capacity(n);
    for pos in (tokens.len()..).take(n) {
        let step = top2(&logits);
        let next = step.first.0 as usize;
        out.push(step);
        if Some(next) == eos {
            break;
        }
        logits = engine.try_forward_token(next, pos, &mut state)?;
    }
    Ok(out)
}

/// The two highest logits. The first index wins a tie, as a greedy
/// argmax's does.
fn top2(logits: &[f32]) -> Top2 {
    let mut first = (0u32, f32::NEG_INFINITY);
    let mut second = (0u32, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        if v > first.1 {
            second = first;
            first = (i as u32, v);
        } else if v > second.1 {
            second = (i as u32, v);
        }
    }
    Top2 { first, second }
}

/// The prompt token ids and the logit vector at the LAST prompt position
/// — i.e. the distribution the model would sample the first generated
/// token from, before anything is sampled.
///
/// Separate from [`greedy_token_ids`] because the question is different:
/// that one asks "do two backends produce the same text", this one hands
/// out the distribution itself so it can be compared against another
/// engine's. The token ids come back too, because any cross-engine
/// comparison must feed the *same* ids to both sides — otherwise it is
/// measuring the two tokenizers.
pub fn prefill_logits(
    path: &Path,
    prompt: &str,
    specials: SpecialTokens,
    prompt_tokens: Option<usize>,
) -> anyhow::Result<(Vec<u32>, Vec<f32>)> {
    let (file, tokens, _eos, runtime_ctx) =
        tokenize_checkpoint(path, prompt, specials, prompt_tokens)?;
    let mut rows = forced_logits(path, &file, &tokens, &[], runtime_ctx)?;
    Ok((
        tokens.into_iter().map(|t| t as u32).collect(),
        rows.swap_remove(0),
    ))
}

/// The distribution at the last position of `prompt`, then the one
/// after each of `forced`, fed one token at a time: a greedy decode
/// whose tokens are chosen by somebody else.
///
/// Teacher-forced on purpose. `frink parity --decode-steps` feeds the
/// REFERENCE's greedy tokens, so a near tie that flips at one step is
/// reported at that step and does not change the context of every step
/// after it. The token ids are given, not tokenized, because libllama
/// cannot tokenize the synthetic fixtures' vocabularies at all.
pub fn teacher_forced_logits(
    path: &Path,
    prompt: &[usize],
    forced: &[usize],
) -> anyhow::Result<Vec<Vec<f32>>> {
    let file = ShardedGguf::open(path)?;
    forced_logits(
        path,
        &file,
        prompt,
        forced,
        llama_n_ctx(prompt.len() + forced.len()),
    )
}

/// What frink's host attention does beside the reference's, whose flash
/// attention `LLAMA_LOGITS_FLASH_ATTN=0` turns off
/// (`tools/llama_logits.c`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Attention {
    /// Both sides run flash attention.
    Flash,
    /// Both sides run the graph without it.
    MulMat,
    /// The reference runs without it and frink with it: frink has that
    /// graph over an f32 cache only.
    FlashAgainstMulMat,
    /// The engine's own softmax, neither of llama.cpp's graphs.
    Own,
}

impl Attention {
    fn of(arch: &str, types: frink_core::kv_store::KvTypes, reference_off: bool) -> Self {
        let own = matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Mla));
        // llama.cpp turns it off for Grok by itself.
        let off = reference_off || arch == "grok";
        match (own, off) {
            (true, _) => Self::Own,
            (false, false) => Self::Flash,
            (false, true) if FlashAttn::Off.refusal(types).is_none() => Self::MulMat,
            (false, true) => Self::FlashAgainstMulMat,
        }
    }

    /// For this process's `LLAMA_LOGITS_FLASH_ATTN`.
    pub fn of_run(arch: &str, types: frink_core::kv_store::KvTypes) -> Self {
        let off = std::env::var("LLAMA_LOGITS_FLASH_ATTN").is_ok_and(|v| v == "0");
        Self::of(arch, types, off)
    }

    fn flash_attn(self) -> FlashAttn {
        match self {
            Self::MulMat => FlashAttn::Off,
            Self::Flash | Self::FlashAgainstMulMat | Self::Own => FlashAttn::Auto,
        }
    }

    /// The report's line, which says when the two sides differ.
    pub fn line(self) -> &'static str {
        match self {
            Self::Flash => "attention: flash attention on both sides",
            Self::MulMat => "attention: without flash attention on both sides (mul_mat graph)",
            Self::FlashAgainstMulMat => {
                "attention: NOT the same graph. llama.cpp runs without flash attention, frink \
                 with it: frink has the other graph for an f32 cache only (FRINK_CTK=f32 \
                 FRINK_CTV=f32)"
            }
            Self::Own => {
                "attention: NOT the same graph. This engine has a softmax of its own, which \
                 follows neither the cache type nor flash attention"
            }
        }
    }
}

/// [`Attention::line`] for the model at `path`.
pub fn attention_line(path: &Path) -> anyhow::Result<&'static str> {
    let file = ShardedGguf::open(path)?;
    let arch = file
        .metadata_str("general.architecture")
        .unwrap_or_default();
    let types = frink_models::host_kv_types_from_env(frink_models::BudgetBackend::Cpu)
        .map_err(anyhow::Error::msg)?;
    Ok(Attention::of_run(arch, types).line())
}

/// Where this file's engine multiplies.
pub fn backend_of(path: &Path) -> anyhow::Result<Backend> {
    let file = ShardedGguf::open(path)?;
    let arch = file
        .metadata_str("general.architecture")
        .unwrap_or_default();
    Ok(backend_for(
        arch,
        frink_core::weight_matrix::active_backend(),
    ))
}

/// The host for an engine that has no device path, whatever is `active`.
fn backend_for(arch: &str, active: Backend) -> Backend {
    if frink_models::is_host_only_arch(arch) {
        Backend::Cpu
    } else {
        active
    }
}

/// ONE engine dispatch for prefill and decode. Row 0 is the last
/// prompt position, row `i` the position after `forced[i - 1]`.
fn forced_logits(
    path: &Path,
    file: &ShardedGguf,
    prompt: &[usize],
    forced: &[usize],
    runtime_ctx: usize,
) -> anyhow::Result<Vec<Vec<f32>>> {
    let arch = file
        .metadata_str("general.architecture")
        .unwrap_or_default();
    // llama.cpp's RoPE overrides, read from the variables the dumper
    // reads too (`tools/llama_logits.c`), so both sides of the
    // comparison run the same context. The generic decoder applies
    // them; the dedicated engines dispatched to below take none.
    let rope =
        frink_models::rope_overrides::RopeOverrides::from_env().map_err(anyhow::Error::msg)?;
    let dedicated = GEMMA4_ARCHES.contains(&arch)
        || matches!(
            select_engine_kind(arch),
            Ok(SelectedEngineKind::Inkling2
                | SelectedEngineKind::Deepseek4
                | SelectedEngineKind::Nemochonk
                | SelectedEngineKind::Zaya1
                | SelectedEngineKind::Metis16
                | SelectedEngineKind::Rwkv
                | SelectedEngineKind::Qwen4exp
                | SelectedEngineKind::Glm5Next
                | SelectedEngineKind::EncoderDecoder
                | SelectedEngineKind::MlaDsa
                | SelectedEngineKind::Mla)
        );
    if !rope.is_empty() && dedicated {
        anyhow::bail!(
            "{}: the {arch} engine takes no RoPE override; unset the FRINK_ROPE_* and \
             FRINK_YARN_* variables",
            rope.flags()
        );
    }
    let types = frink_models::host_kv_types_from_env(frink_models::BudgetBackend::Cpu)
        .map_err(anyhow::Error::msg)?;
    let flash_attn = Attention::of_run(arch, types).flash_attn();
    if GEMMA4_ARCHES.contains(&arch) {
        let served = load_gemma4_engine_from_path(path).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Gemma4(engine) = served else {
            anyhow::bail!("expected Gemma4Engine for gemma4 checkpoint");
        };
        let mut engine = *engine;
        // Like for like with the dumper, as for the generic decoder below.
        engine.kv_dtype = frink_models::host_kv_types_from_env(frink_models::BudgetBackend::Cpu)
            .and_then(|types| frink_models::engine_kv_dtype(engine.hp.family(), types))
            .map_err(anyhow::Error::msg)?;
        engine.flash_attn = flash_attn;
        return engine_rows(&engine, prompt, forced);
    }
    // Inkling 2 on its own engine, token by token, on the host store the
    // dumper keeps (like for like, as for Gemma-4 above).
    if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Inkling2)) {
        let served = frink_models::load_inkling2_engine_from_path(path)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Inkling2(engine) = served else {
            anyhow::bail!("expected Inkling2Engine for an inkling2 checkpoint");
        };
        let mut engine = *engine;
        engine.flash_attn = flash_attn;
        return engine_rows(&engine, prompt, forced);
    }
    // DeepSeek-V4 and V4.1 likewise, their experts streamed when the variable the
    // run command reads says so.
    if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Deepseek4)) {
        let budget = crate::run::expert_cache_budget(file, None)?;
        let served = frink_models::load_deepseek4_engine_from_path(path, budget)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Deepseek4(engine) = served else {
            anyhow::bail!("expected Deepseek4Engine for a deepseek4 checkpoint");
        };
        let mut engine = *engine;
        engine.kv_dtype = frink_models::host_kv_types_from_env(frink_models::BudgetBackend::Cpu)
            .and_then(|types| frink_models::engine_kv_dtype("DeepSeek-V4", types))
            .map_err(anyhow::Error::msg)?;
        engine.flash_attn = flash_attn;
        return engine_rows(&engine, prompt, forced);
    }
    // And Mistral 5.
    if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Nemochonk)) {
        let budget = crate::run::expert_cache_budget(file, None)?;
        let served = frink_models::load_nemochonk_engine_from_path(path, budget)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Nemochonk(engine) = served else {
            anyhow::bail!("expected NemochonkEngine for a nemochonk checkpoint");
        };
        let mut engine = *engine;
        engine.flash_attn = flash_attn;
        return engine_rows(&engine, prompt, forced);
    }
    // And ZAYA1.
    if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Zaya1)) {
        let budget = crate::run::expert_cache_budget(file, None)?;
        let served = frink_models::load_zaya1_engine_from_path(path, budget)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Zaya1(engine) = served else {
            anyhow::bail!("expected Zaya1Engine for a zaya1 checkpoint");
        };
        let mut engine = *engine;
        engine.flash_attn = flash_attn;
        return engine_rows(&engine, prompt, forced);
    }
    // And Metis 1.6.
    if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Metis16)) {
        let budget = crate::run::expert_cache_budget(file, None)?;
        let served = frink_models::load_metis16_engine_from_path(path, budget)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Metis16(engine) = served else {
            anyhow::bail!("expected Metis16Engine for a metis16 checkpoint");
        };
        let mut engine = *engine;
        engine.flash_attn = flash_attn;
        return engine_rows(&engine, prompt, forced);
    }
    // And RWKV.
    if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Rwkv)) {
        let served =
            frink_models::load_rwkv_engine_from_path(path).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Rwkv(engine) = served else {
            anyhow::bail!("expected RwkvEngine for an RWKV checkpoint");
        };
        return engine_rows(engine.as_ref(), prompt, forced);
    }
    // And Qwen4.
    if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Qwen4exp)) {
        let budget = crate::run::expert_cache_budget(file, None)?;
        let served = frink_models::load_qwen4exp_engine_from_path(path, budget)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Qwen4exp(engine) = served else {
            anyhow::bail!("expected Qwen4expEngine for a qwen4exp checkpoint");
        };
        let mut engine = *engine;
        engine.flash_attn = flash_attn;
        return engine_rows(&engine, prompt, forced);
    }
    // And T5, whose encoder takes the prompt.
    if matches!(
        select_engine_kind(arch),
        Ok(SelectedEngineKind::EncoderDecoder)
    ) {
        let served =
            frink_models::load_t5_engine_from_path(path).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::T5(engine) = served else {
            anyhow::bail!("expected T5Engine for a t5 checkpoint");
        };
        let mut engine = *engine;
        engine.flash_attn = flash_attn;
        return engine_rows(&engine, prompt, forced);
    }
    // And GLM-5.3-Flash.
    if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Glm5Next)) {
        let budget = crate::run::expert_cache_budget(file, None)?;
        let served = frink_models::load_glm5_next_engine_from_path(path, budget)
            .map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Glm5Next(engine) = served else {
            anyhow::bail!("expected Glm5NextEngine for a glm5-next checkpoint");
        };
        let mut engine = *engine;
        engine.flash_attn = flash_attn;
        return engine_rows(&engine, prompt, forced);
    }
    // The MLA engine (`frink_models::mla_arch`) has one body,
    // token by token, so its prefill is a decode loop; the distribution
    // at the last prompt position is the same question. This is what
    // puts a real DeepSeek or PLM file in front of `frink parity`, where
    // the generic-only dispatch used to refuse it as `DedicatedOnly`.
    if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Mla)) {
        let served = load_mla_engine_from_path(path).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::Mla(mut engine) = served else {
            anyhow::bail!("expected MlaEngine for an MLA checkpoint");
        };
        engine.apply_runtime_context(runtime_ctx);
        return engine_rows(&engine, prompt, forced);
    }
    // The architectures of `frink_models::mla_dsa::SERVED`.
    if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::MlaDsa)) {
        let served = load_mla_dsa_engine_from_path(path).map_err(|e| anyhow::anyhow!("{e}"))?;
        let ServedEngine::MlaDsa(engine) = served else {
            anyhow::bail!("expected MlaDsaEngine for a {arch} checkpoint");
        };
        let mut engine = *engine;
        engine.flash_attn = flash_attn;
        return engine_rows(&engine, prompt, forced);
    }
    let mut config =
        ModelConfig::from_gguf_with_rope(file, &rope).context("reading model config")?;
    config.apply_runtime_context(runtime_ctx);
    // The reference dumper runs llama.cpp's default context, f16 K/V
    // (`tools/llama_logits.c` takes `llama_context_default_params`), or
    // the K and V types `FRINK_CTK` and `FRINK_CTV` name, which it reads
    // too, so this side keeps the host store llama.cpp would: like for
    // like.
    config.kv_types = types;
    config.flash_attn = flash_attn;
    let decoder = Decoder::from_gguf(path, config)?;
    crate::run::check_vocab(prompt, decoder.config.vocab_size)?;
    let mut caches: Vec<KvCache> = decoder.config.new_kv_caches();
    let mut rows = vec![decoder.forward_batch_last(prompt, 0, &mut caches)];
    for (pos, &tok) in (prompt.len()..).zip(forced) {
        rows.push(decoder.forward_token(tok, pos, &mut caches));
    }
    Ok(rows)
}

/// The prompt through [`Engine::prefill`], then the forced tokens one
/// at a time, keeping the rows from the last prompt position on.
///
/// `prefill`, not a token loop: it is what `frink run` sends a prompt
/// through, so an engine with a batched prefill (Gemma-4 on Metal) is
/// checked on that path and not only on its decode body.
fn engine_rows<E: Engine + ?Sized>(
    engine: &E,
    prompt: &[usize],
    forced: &[usize],
) -> anyhow::Result<Vec<Vec<f32>>> {
    crate::run::check_vocab(prompt, engine.vocab_size())?;
    let mut state = engine.new_state();
    let mut rows = Vec::with_capacity(forced.len() + 1);
    let decoder_start = engine.encode_prompt(prompt, &mut state)?;
    let prompt = decoder_start.as_ref().map_or(prompt, std::slice::from_ref);
    rows.push(engine.try_prefill(prompt, 0, &mut state)?);
    for (pos, &tok) in (prompt.len()..).zip(forced) {
        rows.push(engine.try_forward_token(tok, pos, &mut state)?);
    }
    Ok(rows)
}

/// Tokenize a prompt the same way verify/parity do, without loading weights.
///
/// `specials` is llama.cpp's `parse_special`, and the caller says which
/// because the tools above this differ: a prompt handed to `verify`,
/// `parity`, `layer-divergence` or `quant-sensitivity` is parsed like
/// `llama-completion`'s (`Parse`); the corpus `perplexity` and `imatrix`
/// read is text, and `llama-perplexity` (`common_tokenize(ctx,
/// params.prompt, true)`, default `false`) and `llama-imatrix`
/// (`common.h`: `parse_special = false`) both keep it that way.
fn tokenize_checkpoint(
    path: &Path,
    prompt: &str,
    specials: SpecialTokens,
    prompt_tokens: Option<usize>,
) -> anyhow::Result<(ShardedGguf, Vec<usize>, Option<usize>, usize)> {
    let file = ShardedGguf::open(path)?;
    let tokenizer = match file.metadata_str("tokenizer.ggml.model") {
        Some("gpt2" | "gemma4") => Tok::Bpe(Box::new(GgufBpeTokenizer::from_gguf(&file)?)),
        Some("llama") => Tok::Spm(GgufSpmTokenizer::from_gguf(&file)?),
        Some("t5") => Tok::Unigram(Box::new(GgufUnigramTokenizer::from_gguf(&file)?)),
        Some("plamo2") => Tok::Plamo2(Box::new(GgufPlamo2Tokenizer::from_gguf(&file)?)),
        Some("rwkv") => Tok::Rwkv(Box::new(GgufRwkvTokenizer::from_gguf(&file)?)),
        other => anyhow::bail!("verify does not cover tokenizer {other:?}"),
    };
    let eos = file
        .metadata_u64("tokenizer.ggml.eos_token_id")
        .map(|v| v as usize);
    let bos = file
        .metadata_u64("tokenizer.ggml.bos_token_id")
        .map(|v| v as usize);

    let mut tokens = tokenizer.encode(prompt, specials);
    if frink_models::tokenizer::should_add_bos_token(&file) {
        if let Some(b) = bos {
            if tokens.first() != Some(&b) {
                tokens.insert(0, b);
            }
        }
    }
    if tokens.is_empty() {
        anyhow::bail!("prompt tokenized to nothing");
    }
    if let Some(want) = prompt_tokens {
        tokens = stretch_prompt(tokens, want, bos)?;
    }
    let runtime_ctx = llama_n_ctx(tokens.len());
    Ok((file, tokens, eos, runtime_ctx))
}

/// The context llama.cpp actually runs `tools/llama_logits.c` at for
/// `n_positions`: the dumper asks for `n_positions + 8`, and libllama
/// rounds every context up to a multiple of 256
/// (`llama-context.cpp:387`, `GGML_PAD(cparams.n_ctx, 256)`) before
/// LongRoPE compares it against the trained length. Asking frink for
/// the unpadded number picked the SHORT factor pair on a file whose
/// `original` length is under 256 while llama.cpp used the long one.
fn llama_n_ctx(n_positions: usize) -> usize {
    (n_positions + 8).next_multiple_of(256)
}

/// Shared setup: open the GGUF, build the tokenizer the header names,
/// encode the prompt (adding BOS only when the checkpoint says to),
/// stretch it if asked, and build the decoder.
pub(crate) fn load_and_tokenize(
    path: &Path,
    prompt: &str,
    specials: SpecialTokens,
    prompt_tokens: Option<usize>,
) -> anyhow::Result<(Decoder, Vec<usize>, Option<usize>)> {
    let (file, tokens, eos, runtime_ctx) =
        tokenize_checkpoint(path, prompt, specials, prompt_tokens)?;
    let arch = file
        .metadata_str("general.architecture")
        .unwrap_or_default();
    if GEMMA4_ARCHES.contains(&arch) {
        anyhow::bail!(
            "architecture '{arch}' uses Gemma4Engine; use prefill_logits or frink run, not generic Decoder"
        );
    }
    // The RoPE override variables are `frink parity`'s logits
    // comparison's (`forced_logits`); a command loading through here
    // would run without them, so it refuses rather than ignore them.
    let rope =
        frink_models::rope_overrides::RopeOverrides::from_env().map_err(anyhow::Error::msg)?;
    if !rope.is_empty() {
        anyhow::bail!(
            "{}: the FRINK_ROPE_* and FRINK_YARN_* variables are read by frink parity's logits \
             comparison only; unset them",
            rope.flags()
        );
    }
    let mut config = ModelConfig::from_gguf(&file).context("reading model config")?;
    config.apply_runtime_context(runtime_ctx);
    let decoder = Decoder::from_gguf(path, config)?;
    Ok((decoder, tokens, eos))
}

/// Repeat `tokens` until it is exactly `want` long, keeping at most one
/// leading BOS. Errors rather than silently shortening when `want` is
/// smaller than the tokenized prompt, so `--prompt-tokens` never reports
/// a length the run did not use.
fn stretch_prompt(
    tokens: Vec<usize>,
    want: usize,
    bos: Option<usize>,
) -> anyhow::Result<Vec<usize>> {
    if want == 0 {
        anyhow::bail!("--prompt-tokens must be at least 1");
    }
    if want < tokens.len() {
        anyhow::bail!(
            "--prompt-tokens {want} is shorter than the tokenized prompt ({}); \
             pass a shorter --prompt instead",
            tokens.len()
        );
    }
    let leading_bos = (bos.is_some() && tokens.first().copied() == bos).then(|| tokens[0]);
    let body = &tokens[leading_bos.iter().count()..];
    if body.is_empty() {
        anyhow::bail!("prompt is BOS only; nothing to repeat");
    }
    let mut out = Vec::with_capacity(want);
    out.extend(leading_bos);
    while out.len() < want {
        let take = (want - out.len()).min(body.len());
        out.extend_from_slice(&body[..take]);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{backend_for, llama_n_ctx, stretch_prompt, top2, Attention, Backend};
    use frink_core::attention::FlashAttn;
    use frink_core::kv_store::{KvDtype, KvTypes};

    #[test]
    fn an_engine_without_a_device_path_ran_on_the_cpu() {
        for arch in ["nemochonk", "deepseek41"] {
            assert_eq!(backend_for(arch, Backend::Metal), Backend::Cpu, "{arch}");
        }
        for arch in [
            "deepseek4",
            "zaya1",
            "metis16",
            "rwkv6",
            "rwkv6qwen2",
            "rwkv7",
            "arwkv7",
        ] {
            assert_eq!(backend_for(arch, Backend::Metal), Backend::Metal, "{arch}");
        }
    }

    /// Which graph each side runs, and that the line says so whenever
    /// the two differ.
    #[test]
    fn the_attention_line_names_every_run_whose_graphs_differ() {
        let f32s = KvTypes::same(KvDtype::F32);
        let f16s = KvTypes::same(KvDtype::F16);
        for (arch, types, off, want, setting) in [
            ("llama", f16s, false, Attention::Flash, FlashAttn::Auto),
            ("llama", f32s, false, Attention::Flash, FlashAttn::Auto),
            ("llama", f32s, true, Attention::MulMat, FlashAttn::Off),
            (
                "llama",
                f16s,
                true,
                Attention::FlashAgainstMulMat,
                FlashAttn::Auto,
            ),
            ("grok", f32s, false, Attention::MulMat, FlashAttn::Off),
            (
                "grok",
                f16s,
                false,
                Attention::FlashAgainstMulMat,
                FlashAttn::Auto,
            ),
            ("deepseek2", f32s, true, Attention::Own, FlashAttn::Auto),
            ("glm-dsa", f32s, true, Attention::MulMat, FlashAttn::Off),
            ("glm-loop", f32s, true, Attention::MulMat, FlashAttn::Off),
            ("kimi-linear", f32s, true, Attention::MulMat, FlashAttn::Off),
            ("kimi-k3", f32s, true, Attention::MulMat, FlashAttn::Off),
            ("kimi-k31", f32s, true, Attention::MulMat, FlashAttn::Off),
            ("bailingmoe3", f32s, true, Attention::MulMat, FlashAttn::Off),
            ("raon1", f32s, true, Attention::MulMat, FlashAttn::Off),
            ("xing4_0", f32s, true, Attention::MulMat, FlashAttn::Off),
            ("hy_v4", f32s, true, Attention::MulMat, FlashAttn::Off),
            ("hy_v4_flash", f32s, true, Attention::MulMat, FlashAttn::Off),
            ("minimax-m3", f32s, true, Attention::MulMat, FlashAttn::Off),
            ("deepseek32", f32s, true, Attention::MulMat, FlashAttn::Off),
            ("dots3note", f32s, true, Attention::MulMat, FlashAttn::Off),
            (
                "mistral-large4",
                f32s,
                true,
                Attention::MulMat,
                FlashAttn::Off,
            ),
            ("deepseek4", f32s, true, Attention::MulMat, FlashAttn::Off),
        ] {
            let got = Attention::of(arch, types, off);
            assert_eq!(got, want, "{arch}");
            assert_eq!(got.flash_attn(), setting, "{arch}");
            let differs = matches!(got, Attention::Own | Attention::FlashAgainstMulMat);
            assert_eq!(got.line().contains("NOT the same graph"), differs, "{arch}");
        }
    }

    #[test]
    fn top2_takes_the_argmax_first_and_the_runner_up_second() {
        let l = [0.5, 3.0, -1.0, 2.5, 3.0];
        let t = top2(&l);
        // The first 3.0 wins, as a greedy argmax's; the tie is the
        // runner-up.
        assert_eq!(t.first, (1, 3.0));
        assert_eq!(t.second, (4, 3.0));
        let t = top2(&[1.0, 4.0, 2.0]);
        assert_eq!((t.first, t.second), ((1, 4.0), (2, 2.0)));
    }

    #[test]
    fn stretch_repeats_the_body_and_keeps_one_bos() {
        // [BOS, a, b, c] stretched to 8 -> BOS once, body cycled.
        let got = stretch_prompt(vec![1, 10, 11, 12], 8, Some(1)).unwrap();
        assert_eq!(got, vec![1, 10, 11, 12, 10, 11, 12, 10]);
        assert_eq!(got.len(), 8);
        assert_eq!(got.iter().filter(|&&t| t == 1).count(), 1);
    }

    #[test]
    fn stretch_without_bos_cycles_the_whole_prompt() {
        assert_eq!(
            stretch_prompt(vec![7, 8], 5, None).unwrap(),
            vec![7, 8, 7, 8, 7]
        );
    }

    #[test]
    fn stretch_is_a_no_op_at_the_current_length() {
        assert_eq!(
            stretch_prompt(vec![1, 4, 5], 3, Some(1)).unwrap(),
            vec![1, 4, 5]
        );
    }

    /// Parity and verify share `load_and_tokenize`; LongRoPE must pick
    /// short factors at small `n_ctx`, not the file's trained length.
    #[test]
    fn a_short_prompt_on_a_long_trained_file_picks_short_factors() {
        let mut c = frink_models::config::test_dense_fixture();
        c.rope_orig_ctx = Some(4096);
        c.rope_freqs_short = Some(vec![1.0; 48]);
        c.rope_freqs_long = Some((0..48).map(|i| 1.0 + i as f32).collect());
        c.rope_freqs = None;
        // Five prompt tokens, as llama_logits.c runs a 5-token prompt.
        c.apply_runtime_context(llama_n_ctx(5));
        assert_eq!(c.rope_freqs.as_ref().unwrap().full[1], 1.0);
    }

    /// The other side of the same rule: under libllama's 256 padding a
    /// file trained at 32 positions is past its trained length even for
    /// a six-token prompt, so the LONG pair is the reference's.
    #[test]
    fn parity_context_is_padded_like_libllama() {
        assert_eq!(llama_n_ctx(6), 256);
        assert_eq!(llama_n_ctx(249), 512);
        let mut c = frink_models::config::test_dense_fixture();
        c.rope_orig_ctx = Some(32);
        c.rope_freqs_short = Some(vec![1.0; 48]);
        c.rope_freqs_long = Some((0..48).map(|i| 1.0 + i as f32).collect());
        c.rope_freqs = None;
        c.apply_runtime_context(llama_n_ctx(6));
        assert_eq!(c.rope_freqs.as_ref().unwrap().full[1], 2.0);
    }

    #[test]
    fn stretch_refuses_to_shorten_or_empty_a_prompt() {
        // Silently truncating would report a prompt length the run did
        // not use, which is exactly the vacuous-pass bug this flag fixes.
        assert!(stretch_prompt(vec![1, 4, 5, 6], 2, Some(1)).is_err());
        assert!(stretch_prompt(vec![1, 4], 0, Some(1)).is_err());
        assert!(stretch_prompt(vec![1], 8, Some(1)).is_err());
    }

    #[test]
    fn a_repeated_token_that_equals_bos_is_only_stripped_at_the_front() {
        // Body containing the BOS id mid-prompt must survive: only a
        // leading BOS is special.
        let got = stretch_prompt(vec![1, 9, 1, 9], 6, Some(1)).unwrap();
        assert_eq!(got, vec![1, 9, 1, 9, 9, 1]);
    }
}
