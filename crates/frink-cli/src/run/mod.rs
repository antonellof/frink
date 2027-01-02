//! llama.cpp-style GGUF completion (`-m` / `-p` / `-n` / …).

use frink_models::sampling::constrained::DrawError;
use std::io::{self, Read, Write};
use std::path::Path;

use std::time::{Instant, SystemTime, UNIX_EPOCH};

use frink_core::cache::KvCache;
use frink_gguf::ShardedGguf;
use frink_models::mmproj::target::CachedDecoder;
use frink_models::tokenizer::SpecialTokens;
use frink_models::{
    ensure_generic_decoder, load_gemma4_engine_from_path, load_mla_dsa_engine_from_path,
    load_mla_engine_from_path, select_engine_kind, Decoder, Engine, GgufTokenizer, ModelConfig,
    PenaltyWindow, Sampler, SelectedEngineKind, ServedEngine,
};

mod args;
mod engines;
mod media;
use frink_models::sampling::logit_bias_arg as logit_bias;
mod prompt;
mod rope_args;
mod speculation;
pub use args::*;
use engines::{
    refuse_what_dedicated_engines_ignore, run_deepseek4_infer, run_gemma4_infer,
    run_glm5_next_infer, run_inkling2_infer, run_metis16_infer, run_mla_dsa_infer, run_mla_infer,
    run_nemochonk_infer, run_qwen4exp_infer, run_rwkv_infer, run_t5_infer, run_zaya1_infer,
};
use frink_models::text_loop::{TextLoop, TextOut};
use frink_models::tokenizer::StopTokens;
use prompt::*;
pub(crate) use prompt::{apply_escapes, check_vocab};

/// The tokens that end this run: none under `--ignore-eos`.
fn run_stops(args: &InferArgs, model: &StopTokens) -> StopTokens {
    if args.ignore_eos {
        StopTokens::from_eos(None)
    } else {
        model.clone()
    }
}

/// Text to the terminal as it comes.
fn print_piece(out: &mut impl Write, piece: &str) -> anyhow::Result<std::ops::ControlFlow<()>> {
    out.write_all(piece.as_bytes())?;
    out.flush()?;
    Ok(std::ops::ControlFlow::Continue(()))
}

/// Build the shared decode step, compiling the grammar against this
/// model's vocabulary if one was asked for.
///
/// Takes the tokenizer rather than a closure so the vocabulary view is
/// built once per run, not once per token.
fn token_step(
    args: &InferArgs,
    sampler: Sampler,
    tokenizer: &GgufTokenizer,
    stop_tokens: &frink_models::tokenizer::StopTokens,
    vocab_size: usize,
) -> anyhow::Result<TokenStep> {
    let Some(src) = args.grammar_source()? else {
        return Ok(TokenStep::new(sampler, None));
    };
    // Compiled here, before the decode loop, so a grammar that does not
    // parse fails the command rather than the first token.
    let grammar = frink_models::grammar::Grammar::from_str_with_root(&src, "root")
        .map_err(|e| anyhow::anyhow!("grammar does not parse: {e}"))?;
    let grammar = frink_models::grammar_sampler::GrammarSampler::new(
        grammar,
        vocab_size,
        |id| tokenizer.decode_bytes(&[id]),
        |id| stop_tokens.contains(id),
    );
    Ok(TokenStep::new(sampler, Some(grammar)))
}

/// One decode step, shared by every generation loop in this file.
///
/// There were FOUR byte-identical `sampler.sample(&logits, &sampling,
/// &generated)` call sites here -- the dense path, the engine path and
/// two chat paths. Adding a grammar to three of them and missing the
/// fourth would have produced unconstrained output on one code path with
/// every test still green, which is this repo's most-repeated bug and
/// was the same shape `InferArgs::sampling()` was introduced to kill.
///
/// Holds the grammar because the mask and the accept are two halves of
/// one hook: a caller that could take the mask without the accept would
/// keep asking "what may the FIRST token be" forever.
pub struct TokenStep {
    sampler: frink_models::sampling::Sampler,
    grammar: Option<frink_models::grammar_sampler::GrammarSampler>,
}

impl TokenStep {
    pub fn new(
        sampler: frink_models::sampling::Sampler,
        grammar: Option<frink_models::grammar_sampler::GrammarSampler>,
    ) -> Self {
        Self { sampler, grammar }
    }

    /// Whether this step must see one logit per vocabulary entry.
    ///
    /// A backend may fold `lm_head + argmax` into its decode stack and
    /// return a single token id instead of logits. That is sound only
    /// when nothing needs to look at the vocabulary first, and a grammar
    /// does. Read by the Metal greedy guard, which used to test the
    /// temperature alone.
    ///
    /// `sampling` is taken because the CHAIN can need the vocabulary
    /// too: `xtc` and `typ_p` remove candidates the argmax may be one
    /// of, and `dry` and the repetition / presence / frequency
    /// penalties move logits, so at `temperature <= 0` the answer is not
    /// the argmax of what the device would fold.
    /// `SamplingParams::greedy_equals_raw_argmax` is the one predicate
    /// that decides it, shared with `frink_server::generate`'s copy of
    /// this gate.
    ///
    /// RAW argmax, not `chain_keeps_the_argmax`: the fold argmaxes the
    /// logits before anything on the host touches them, so the
    /// penalties are skipped too. Reading the sampler's own
    /// already-penalised predicate here was GitHub issue #170: a run with
    /// a penalty got a token that no penalty had touched.
    // Read only by the Metal greedy guard, so a CPU-only build has no
    // fold to refuse and this is genuinely dead there. Same shape and
    // same reason as `frink-models`'s `FoldedLmHead`.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub fn needs_vocab_logits(&self, sampling: &frink_models::sampling::SamplingParams) -> bool {
        self.grammar.is_some() || !sampling.greedy_equals_raw_argmax()
    }

    /// `Ok(None)` means the grammar is SATISFIED and has no legal
    /// continuation -- a finished answer, not a failure. An unsatisfied
    /// dead end is the `Err`.
    ///
    /// `history` is a [`PenaltyWindow`], not the generated tokens: the
    /// penalties look back over the PROMPT as well, which is what
    /// llama.cpp does (see `frink_models::penalty_window`). Passing a
    /// slice here is what let these four loops disagree with
    /// `speculative` about the same flags.
    pub fn next(
        &mut self,
        logits: &[f32],
        sampling: &frink_models::sampling::SamplingParams,
        history: PenaltyWindow<'_>,
    ) -> anyhow::Result<Option<usize>> {
        let Some(grammar) = self.grammar.as_mut() else {
            return Ok(Some(self.sampler.sample(logits, sampling, history)?));
        };
        let draw = self
            .sampler
            .sample_constrained(logits, sampling, history, &mut |_| {}, grammar, false)
            .map_err(|e| match e {
                DrawError::Row(why) => anyhow::Error::from(why),
                DrawError::Constraint(why) => {
                    anyhow::anyhow!("grammar refused every continuation: {why}")
                }
            })?;
        let frink_models::sampling::constrained::Draw::Token { id: next, .. } = draw else {
            return Ok(None);
        };
        grammar.accept(next)?;
        Ok(Some(next))
    }
}

/// Which memory pool the resolved backend draws from, so the budget is
/// probed against the device that will actually hold the KV cache.
/// `Auto` is reported as CPU: without a `--device`/`--ngl` choice the
/// generic decoder keeps its host `KvCache`, and claiming a GPU budget
/// we may never use would be the wrong kind of optimism.
fn budget_backend_for(args: &InferArgs) -> frink_models::BudgetBackend {
    use frink_models::BudgetBackend;
    let offload = args.n_gpu_layers.offload_enabled();
    match args.device {
        Some(OffloadDevice::Metal) => BudgetBackend::Metal,
        Some(OffloadDevice::Cuda | OffloadDevice::Rocm) => BudgetBackend::Cuda,
        None | Some(OffloadDevice::Auto) if offload && cfg!(feature = "metal") => {
            BudgetBackend::Metal
        }
        None | Some(OffloadDevice::Auto)
            if offload && cfg!(any(feature = "cuda", feature = "rocm")) =>
        {
            BudgetBackend::Cuda
        }
        _ => BudgetBackend::Cpu,
    }
}

/// The startup banner, as a value so a test can hold it to the
/// same `kv_elems_for` the budget prices with.
fn banner_line(args: &InferArgs, device: OffloadDevice) -> String {
    // The banner reports what this run WILL DO, not what was typed.
    // It used to echo `--ctk` verbatim, so a CPU run printed `ctk=f16`
    // while the host `KvCache` is `Vec<f32>` and the budget priced it
    // at f32 -- the same two-structures-must-agree shape as everywhere
    // else in this repo, and it made the memory warning look wrong
    // (double the KV bytes the banner implied) when the warning was
    // the only honest line of the two. `kv_elems_for` is now the single
    // source, so the number in the banner is the number in the budget.
    //
    // The note says "ignored" only when the request really was not
    // honoured. Comparing the resolved name to the typed STRING said
    // otherwise for every alias: `--ctk fp8` resolves to the Q8_0 wire
    // by design and `--ctk q4_0` to the 4-bit one, and both printed
    // "ignored" while doing exactly what was asked. What is genuinely
    // ignored is a selectable dtype on a backend that has no device KV
    // store at all, which is what `KvElem::F32` means here.
    let (effective_ctk, effective_ctv) = kv_elems_for(args);
    let ctk_note = kv_half_note(args, "--ctk", &args.ctk, effective_ctk);
    let ctv_note = kv_half_note(args, "--ctv", &args.ctv, effective_ctv);

    format!(
        "frink: device={} gpu-layers={} ctk={}{} ctv={}{}",
        match device {
            OffloadDevice::Auto => "auto",
            OffloadDevice::None => "none",
            OffloadDevice::Cpu => "cpu",
            OffloadDevice::Metal => "Metal",
            OffloadDevice::Cuda => "CUDA",
            OffloadDevice::Rocm => "ROCm",
            OffloadDevice::Vulkan => "Vulkan",
        },
        gpu_layers_note(args, device),
        effective_ctk.as_str(),
        ctk_note,
        effective_ctv.as_str(),
        ctv_note
    )
}

/// What the banner adds after one half's type: nothing when the run
/// keeps what `flag` asked for, else why it does not.
fn kv_half_note(
    args: &InferArgs,
    flag: &str,
    requested: &str,
    effective: frink_models::KvElem,
) -> String {
    let requested = requested.trim();
    if !frink_models::ctk::is_served(requested) {
        // Accepted because llama.cpp accepts it, and there is no store
        // behind it here.
        format!(
            " ({flag} {requested} has no frink store; using {})",
            effective.as_str()
        )
    } else if effective == frink_models::kv_budget::KvElem::from_ctk(requested) {
        String::new()
    } else {
        // A block-quantized wire on the host store (it keeps f16), or any
        // type on CUDA (it keeps f32): `host_kv_dtype` says why.
        format!(
            " ({flag} {requested} has no {} host store; using {})",
            budget_backend_for(args).as_str(),
            effective.as_str()
        )
    }
}

/// `-ngl` as the run will honour it. `-dev cpu -ngl all` offloads
/// nothing, and printing a bare `gpu-layers=all` there reads as a
/// promise the run does not keep.
fn gpu_layers_note(args: &InferArgs, device: OffloadDevice) -> String {
    let requested = args.n_gpu_layers.to_string();
    match device {
        OffloadDevice::None | OffloadDevice::Cpu if args.n_gpu_layers.offload_enabled() => {
            format!("{requested} (ignored, no GPU offload on this device)")
        }
        _ => requested,
    }
}

/// Widths of the K and the V store the selected backend will really
/// keep: the Metal device wire `--ctk` and `--ctv` select, or the host
/// store [`host_kv_types_for`] builds, half by half through the same
/// `frink_models::host_kv_dtype`, so the banner, the budget and the
/// caches cannot disagree.
fn kv_elems_for(args: &InferArgs) -> (frink_models::KvElem, frink_models::KvElem) {
    use frink_models::{BudgetBackend, KvElem};
    let backend = budget_backend_for(args);
    let half = |ty: &str| match backend {
        BudgetBackend::Metal => KvElem::from_ctk(ty),
        BudgetBackend::Cuda | BudgetBackend::Cpu => {
            KvElem::from(frink_models::host_kv_dtype(backend, ty))
        }
    };
    (half(&args.ctk), half(&args.ctv))
}

/// The one width the budget prices both halves at: the wider of
/// [`kv_elems_for`]'s two, an over-charge for a mixed pair
/// (`KvTypes::wider`).
fn kv_elem_for(args: &InferArgs) -> frink_models::KvElem {
    let (k, v) = kv_elems_for(args);
    if k.bytes_for(32) >= v.bytes_for(32) {
        k
    } else {
        v
    }
}

/// What this run's host K/V caches store (`frink_models::host_kv_types`),
/// or why this backend's store cannot hold the `--ctk` / `--ctv` pair.
fn host_kv_types_for(args: &InferArgs) -> anyhow::Result<frink_core::kv_store::KvTypes> {
    frink_models::host_kv_types(budget_backend_for(args), &args.ctk, &args.ctv)
        .map_err(|e| anyhow::anyhow!(e))
}

/// This run's `-fa` (`frink_models::host_flash_attn`), or why its backend
/// and store cannot honour it.
fn flash_attn_for(args: &InferArgs) -> anyhow::Result<frink_core::attention::FlashAttn> {
    frink_models::host_flash_attn_from_env(budget_backend_for(args)).map_err(|e| anyhow::anyhow!(e))
}

/// Resolves `-c/--ctx-size` against the pre-load budget, printing the
/// arithmetic behind the answer.
///
/// This is the whole point of Phase 2: the terms are exact in the GGUF
/// header, so the check happens *before* the weights load rather than
/// being discovered as an allocation failure later. `auto` picks the
/// largest fitting context; an explicit context that does not fit is
/// reported as a typed rejection naming the estimate, the limit and
/// which ceiling binds -- fatal under `--strict-budget`, a warning
/// otherwise (see that flag's doc comment for why the default is
/// advisory).
fn resolve_ctx_size(args: &InferArgs, path: &Path, gguf_ctx: usize) -> anyhow::Result<usize> {
    use frink_models::residency_report::{ResidencyAssumptions, ResidencyReport};
    use frink_models::DeviceBudget;

    let backend = budget_backend_for(args);
    let budget = DeviceBudget::detect(backend);
    let assumptions = ResidencyAssumptions {
        context_tokens: gguf_ctx,
        concurrent_requests: 1,
        expert_cache_bytes: expert_cache_bytes_from_env(),
        kv_elem: kv_elem_for(args),
        ..ResidencyAssumptions::default()
    };

    // No probe, no ceiling: fall back to the requested context rather
    // than refusing on the strength of a number we do not have.
    if budget.is_unknown() {
        let requested = match args.ctx_size {
            ContextSize::Tokens(n) => n,
            ContextSize::Auto | ContextSize::FromModel => gguf_ctx,
        };
        eprintln!("frink: {budget}; using ctx={requested} unchecked");
        return Ok(requested);
    }

    let report = match ResidencyReport::from_gguf(path, assumptions, budget.usable_bytes) {
        Ok(r) => r,
        // A header this planner cannot read is not a reason to refuse
        // a run the loader may well handle (MLA/Gemma4/GLM stacks have
        // their own hparams and do not go through `ModelConfig`).
        Err(e) => {
            let requested = match args.ctx_size {
                ContextSize::Tokens(n) => n,
                ContextSize::Auto | ContextSize::FromModel => gguf_ctx,
            };
            let file = ShardedGguf::open(path)?;
            if let Some(bytes) = frink_models::expert_fit::history_bytes(&file, requested) {
                let bytes = frink_models::device_budget::human(bytes);
                eprintln!("frink: ctx={requested}, whose history takes up to {bytes}");
                return Ok(requested);
            }
            let why = frink_models::residency_report::unpriced_reason(&e);
            eprintln!("frink: context not checked against memory: {why}; ctx={requested}");
            return Ok(requested);
        }
    };
    let priced = report.kv_budget();

    let tokens = match args.ctx_size {
        ContextSize::Auto => {
            let fit = report.auto_context(gguf_ctx);
            eprintln!("frink: {budget}");
            eprintln!("frink: {fit}");
            eprintln!("frink: {}", budget.caveat());
            if fit.tokens == 0 {
                anyhow::bail!(
                    "{}: no context fits -- {} of weights leave nothing for KV inside the \
                     {} budget. Quantize further, stream experts \
                     (FRINK_EXPERT_CACHE_BYTES), or raise FRINK_DEVICE_BUDGET_BYTES.",
                    frink_models::Ceiling::DeviceMemory.code(),
                    report.weights_bytes,
                    budget.usable_bytes,
                );
            }
            fit.tokens
        }
        ContextSize::FromModel => gguf_ctx,
        ContextSize::Tokens(n) => n,
    };

    if let Err(e) = priced.check(tokens) {
        let fit = report.auto_context(gguf_ctx);
        let message = format!(
            "{}: {} bytes estimated at ctx={tokens} against a {} byte {} budget ({}); \
             {} bytes over. That estimate is {}. `--ctx-size auto` would pick {}. {}",
            e.code(),
            e.estimated_bytes,
            e.limit_bytes,
            backend,
            budget.usable_provenance(),
            e.overage_bytes(),
            e.detail,
            fit.tokens,
            budget.caveat(),
        );
        if args.strict_budget {
            anyhow::bail!("{message}");
        }
        eprintln!("frink: WARNING {message}");
        eprintln!("frink: continuing anyway (pass --strict-budget to refuse instead)");
    }
    Ok(tokens)
}

/// `FRINK_EXPERT_CACHE_BYTES`, so the plan charges streamed routed
/// experts at their cache budget rather than fully resident.
fn expert_cache_bytes_from_env() -> Option<u64> {
    std::env::var("FRINK_EXPERT_CACHE_BYTES")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .filter(|v| *v > 0)
}

fn apply_backend_env(args: &InferArgs) -> anyhow::Result<()> {
    if args.threads > 0 {
        // SAFETY: single-threaded init before rayon workers spawn.
        unsafe {
            std::env::set_var("RAYON_NUM_THREADS", args.threads.to_string());
            std::env::set_var("FRINK_CPU_THREADS", args.threads.to_string());
        }
    }
    frink_core::weight_matrix::default_cpu_int_dot_on();
    // Same pool policy as `frink-server`: explicit width (performance
    // cores by default, as llama.cpp does) and explicit QoS.
    frink_core::threads::init_cpu_pool();

    let device = OffloadDevice::with_offload(args.device, args.n_gpu_layers.offload_enabled());
    // SAFETY: single-threaded here; the rayon pool reads none of these.
    unsafe { frink_models::offload::select(device)? };

    // A pair this backend's store cannot hold is refused here, before
    // the banner claims it.
    host_kv_types_for(args)?;
    // SAFETY: single-threaded init before Metal/CUDA workers spawn.
    unsafe {
        std::env::set_var("FRINK_CTK", args.ctk.trim());
        std::env::set_var("FRINK_CTV", args.ctv.trim());
    }
    flash_attn_for(args)?;

    // Held for the banner rather than printed here: this runs before
    // the model is open, and printing it now puts it above the
    // wordmark, where llama.cpp has nothing.
    crate::cli_output::set_device_line(banner_line(args, device));
    Ok(())
}

pub(crate) fn seed_from_args(seed: i64) -> u64 {
    if seed < 0 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1)
    } else {
        seed as u64
    }
}

/// Run llama.cpp-style GGUF completion.
/// Loads a GGUF decoder, its experts streamed when
/// [`expert_cache_budget`] says so.
pub(crate) fn load_decoder_streaming_if_needed(
    path: &std::path::Path,
    file: &ShardedGguf,
    config: frink_models::config::ModelConfig,
) -> anyhow::Result<Decoder> {
    let budget = expert_cache_budget(file, None)?;
    Ok(Decoder::from_gguf_with_expert_cache(path, config, budget)?)
}

/// The expert store's budget for `file`, `None` to load it resident: the
/// server's decision too ([`frink_models::expert_fit`]).
///
/// `positions` is the context of a run of an engine of its own.
pub(crate) fn expert_cache_budget(
    file: &ShardedGguf,
    positions: Option<usize>,
) -> anyhow::Result<Option<u64>> {
    use frink_models::expert_fit::{expert_budget, Beside, Weights};
    let beside = positions.map_or_else(Beside::default, |n| Beside::of(file, n));
    let budget = expert_budget(Weights::of(file), beside).map_err(anyhow::Error::msg)?;
    if let Some(notice) = budget.notice {
        eprintln!("frink: {notice}");
    }
    Ok(budget.cache_bytes)
}

/// Checks the flags and applies the ones the process is started with: the
/// device, the thread pools, the cache types. `main` calls it before the
/// process registers itself, because registering asks for the backend and
/// the answer is cached (#872).
pub fn apply_flags(args: &mut InferArgs) -> anyhow::Result<()> {
    if args.list_devices {
        return Ok(());
    }
    args.apply_llama_flags()?;
    frink_models::expert_profile::keep_from_env().map_err(anyhow::Error::msg)?;
    apply_backend_env(args)
}

/// Runs a completion. [`apply_flags`] has been called on `args`.
pub fn run_infer(args: InferArgs) -> anyhow::Result<()> {
    if args.list_devices {
        frink_models::devices::print_available_devices();
        return Ok(());
    }
    let mut args = args;
    // `-hf` resolves to a local path before anything else looks at
    // `--model`, so the rest of this function sees one kind of input.
    if let Some(spec) = args.hf_repo.clone() {
        args.model = Some(crate::hf::resolve(
            &spec,
            args.hf_file.as_deref(),
            args.offline,
        )?);
    }

    let model = args
        .model
        .clone()
        .ok_or_else(|| anyhow::anyhow!("--model is required"))?;
    let model = crate::pull::resolve_model_path(&model)?;
    let path = Path::new(&model);
    if !path.exists() {
        anyhow::bail!("model not found: {model}");
    }

    let file = ShardedGguf::open(path)?;
    let arch_early = file
        .metadata_str("general.architecture")
        .unwrap_or("unknown")
        .to_string();
    if args.mmproj.is_none() {
        frink_models::mmproj::note_mmproj_beside(path);
    }
    // Parsed for every path, so a malformed spec is refused by name
    // whichever engine the checkpoint selects.
    let lora_specs = frink_models::lora_attach::LoraSpec::from_flags(&args.lora, &args.lora_scaled)
        .map_err(|e| anyhow::anyhow!("{e}"))?;
    if matches!(
        select_engine_kind(&arch_early),
        Ok(SelectedEngineKind::Mla
            | SelectedEngineKind::Gemma4
            | SelectedEngineKind::Inkling2
            | SelectedEngineKind::Deepseek4
            | SelectedEngineKind::Nemochonk
            | SelectedEngineKind::Zaya1
            | SelectedEngineKind::Metis16
            | SelectedEngineKind::Rwkv
            | SelectedEngineKind::Qwen4exp
            | SelectedEngineKind::Glm5Next
            | SelectedEngineKind::EncoderDecoder
            | SelectedEngineKind::MlaDsa)
    ) {
        refuse_what_dedicated_engines_ignore(&args, &arch_early, &file)?;
    }
    if matches!(
        select_engine_kind(&arch_early),
        Ok(SelectedEngineKind::Inkling2)
    ) {
        return run_inkling2_infer(args, path, &file);
    }
    if matches!(
        select_engine_kind(&arch_early),
        Ok(SelectedEngineKind::Deepseek4)
    ) {
        return run_deepseek4_infer(args, path, &file);
    }
    if matches!(
        select_engine_kind(&arch_early),
        Ok(SelectedEngineKind::Nemochonk)
    ) {
        return run_nemochonk_infer(args, path, &file);
    }
    if matches!(
        select_engine_kind(&arch_early),
        Ok(SelectedEngineKind::Zaya1)
    ) {
        return run_zaya1_infer(args, path, &file);
    }
    if matches!(
        select_engine_kind(&arch_early),
        Ok(SelectedEngineKind::Metis16)
    ) {
        return run_metis16_infer(args, path, &file);
    }
    if matches!(
        select_engine_kind(&arch_early),
        Ok(SelectedEngineKind::Rwkv)
    ) {
        return run_rwkv_infer(args, path, &file);
    }
    if matches!(
        select_engine_kind(&arch_early),
        Ok(SelectedEngineKind::EncoderDecoder)
    ) {
        return run_t5_infer(args, path, &file);
    }
    if matches!(
        select_engine_kind(&arch_early),
        Ok(SelectedEngineKind::Qwen4exp)
    ) {
        return run_qwen4exp_infer(args, path, &file);
    }
    if matches!(
        select_engine_kind(&arch_early),
        Ok(SelectedEngineKind::Glm5Next)
    ) {
        return run_glm5_next_infer(args, path, &file);
    }
    if matches!(
        select_engine_kind(&arch_early),
        Ok(SelectedEngineKind::MlaDsa)
    ) {
        return run_mla_dsa_infer(args, path, &file);
    }
    if matches!(select_engine_kind(&arch_early), Ok(SelectedEngineKind::Mla)) {
        return run_mla_infer(args, path, &file);
    }
    if matches!(
        select_engine_kind(&arch_early),
        Ok(SelectedEngineKind::Gemma4)
    ) {
        return run_gemma4_infer(args, path, &file);
    }
    let rope = args.rope.overrides()?;
    if !rope.is_empty() && args.model_draft.is_some() {
        // llama.cpp builds the draft's context from the same parameters
        // (`common/speculative.cpp`), and frink loads the draft's config
        // from its own file.
        anyhow::bail!(
            "{} with a draft model: llama.cpp applies the RoPE overrides to the draft's \
             context too, and frink's draft loader does not; drop one of the two",
            rope.flags()
        );
    }
    let config = ModelConfig::from_gguf_with_rope(&file, &rope)?;
    // Checked here rather than at parse time: the layer count is what
    // makes a given `--ngl N` exact or partial, and it is in the file.
    args.n_gpu_layers.check_supported(config.n_layers)?;
    if let Some(arch) = file.metadata_str("general.architecture") {
        ensure_generic_decoder(arch).map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    if !(config.best_effort_fields.is_empty()
        || (config.best_effort_fields.len() == 1
            && config.best_effort_fields[0].starts_with("none --")))
    {
        eprintln!(
            "frink: inferred config fields: {:?}",
            config.best_effort_fields
        );
    }

    // `--mmproj` and `--image`, read and checked before the model loads.
    let media = media::load(&args)?;

    let tokenizer = GgufTokenizer::from_gguf(&file)?;
    // Not just `eos_token_id`: Llama-3 ends a turn with `<|eot_id|>` and
    // gemma-4 with `<turn|>`, neither of which is the metadata EOS.
    let stop_tokens = frink_models::tokenizer::StopTokens::from_gguf(&file);
    let suppressed = frink_models::tokenizer::SuppressedTokens::from_gguf(&file)?;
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

    let prompt = final_prompt(&args, &file)?;

    let load_t = Instant::now();
    // LongRoPE picks its factor set from the run's context size, not the
    // checkpoint's advertised maximum (llama.cpp does the same, per
    // request, from `cparams.n_ctx_seq`).
    let mut config = config;
    config.apply_runtime_context(ctx_size);
    config.set_run_attention(host_kv_types_for(&args)?, flash_attn_for(&args)?);
    let mut decoder = load_decoder_streaming_if_needed(path, &file, config)?;
    decoder
        .attach_lora_specs(&file, &lora_specs)
        .map_err(|e| anyhow::anyhow!("lora: {e}"))?;
    let decoder = decoder;
    // llama.cpp's banner, printed where its own is: once the model is
    // open and before anything is generated. The load duration moved
    // into it rather than onto a line of its own, because llama.cpp
    // has no such line and the point of this block is to look like
    // theirs.
    crate::cli_output::print_logo(&mut io::stderr())?;
    crate::cli_output::Banner {
        model_path: &model,
        ftype: &crate::cli_output::ftype_name(file.metadata_u64("general.file_type")),
        modalities: if media.is_some() {
            "text, vision"
        } else {
            "text"
        },
    }
    .print(&mut io::stderr())?;
    if std::env::var_os("FRINK_QUIET").is_none() {
        eprintln!(
            "loaded in {:.2}s (tokenizer={}, ctx={ctx_size})",
            load_t.elapsed().as_secs_f64(),
            tokenizer.kind()
        );
        if let Some(notice) = decoder.placement_notice() {
            eprintln!("frink: {notice}");
        }
    }
    crate::cli_output::print_prompt_echo(&mut io::stderr(), &args.prompt)?;

    let (tokens, with_images) =
        prompt_tokens(media.as_ref(), &prompt, &tokenizer, &file, bos_id, ctx_size)?;
    // Cache rows the prompt writes: an image's rows count, though they
    // advance the position by less.
    let prompt_rows = with_images.as_ref().map_or(tokens.len(), |t| t.rows);
    let vocab_size = decoder.config.vocab_size;
    check_vocab(&tokens, vocab_size)?;
    prompt::check_fits(prompt_rows, ctx_size)?;

    let room = ctx_size - prompt_rows;
    let max_new = if args.n_predict < 0 {
        room
    } else {
        (args.n_predict as usize).min(room)
    };

    let sampling = args.sampling(Some(&tokenizer), ctx_size, &suppressed, &stop_tokens)?;
    let seed = seed_from_args(args.seed);
    let sampler = Sampler::new(seed);
    let mut step = token_step(
        &args,
        sampler,
        &tokenizer,
        &stop_tokens,
        decoder.config.vocab_size,
    )?;

    #[cfg(feature = "metal")]
    let _metal_greedy_guard = {
        struct Guard;
        impl Drop for Guard {
            fn drop(&mut self) {
                frink_models::set_metal_greedy_argmax(false);
            }
        }
        // NOT `temperature <= 0.0` alone. The fold makes the stack
        // return ONE element holding the chosen id, and a grammar needs
        // one logit per vocabulary entry to mask. Gating on temperature
        // only produced exactly that: `--json-schema` at `--temp 0`
        // failed with "was handed 1 for a vocabulary of 128256".
        //
        // Same defect `frink-server`'s `greedy_gpu_fold_allowed` fixed
        // for `json_object`, and the third instance of it. The rule is
        // the server's: the fold is sound only when NOTHING needs to
        // inspect the vocabulary before a token is chosen.
        if sampling.temperature <= 0.0 && !step.needs_vocab_logits(&sampling) {
            frink_models::set_metal_greedy_argmax(true);
            Some(Guard)
        } else {
            None
        }
    };

    let mut caches: Vec<KvCache> = decoder.config.new_kv_caches();

    // Before the timer, never inside it: the first forward pass
    // builds every pipeline and allocates every buffer, and that
    // cost divided by a short prompt is what made this line read
    // 12.64 t/s where llama.cpp reads 197.7 for the same file. Above
    // the speculative branch, so `--warmup` means the same on it.
    crate::cli_output::warm_up(&decoder, args.warmup_enabled());

    // Speculative decoding, when `-md`, `--mtp` or `--spec-type` names a
    // drafter. The loop is `frink_models::speculative`'s and every token is a
    // draw of `step`, as below; this is only the wiring.
    if let Some(choice) = &speculation::drafters(&args)? {
        let answer = speculation::Answer {
            args: &args,
            tokenizer: &tokenizer,
            tokens: &tokens,
            max_new,
            sampling: &sampling,
            step,
            stop_tokens: &stop_tokens,
        };
        return speculation::run_infer_speculative(&model, &decoder, choice, &mut caches, answer);
    }

    let prefill_t = Instant::now();
    let pos;
    let logits = if let Some(prompt) = with_images {
        let mut target = CachedDecoder {
            decoder: &decoder,
            caches: &mut caches,
            host_kv: false,
        };
        let done = media::prefill(&mut target, prompt)?;
        debug_assert_eq!(done.rows, prompt_rows);
        debug_assert_eq!(done.text_tokens, tokens);
        pos = done.n_past;
        done.logits
    } else if tokens.is_empty() {
        let l = decoder.forward_token(0, 0, &mut caches);
        pos = 1;
        l
    } else {
        let l = decoder.forward_batch_last(&tokens, 0, &mut caches);
        pos = tokens.len();
        l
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
            |token, n| Ok(decoder.forward_token(token, pos + n, &mut caches)),
            |piece| print_piece(&mut stdout, piece),
        )?
        .ids;
    let decode_secs = decode_t.elapsed().as_secs_f64();
    writeln!(stdout)?;

    let prompt_n = prompt_rows;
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

#[cfg(test)]
mod tests;
