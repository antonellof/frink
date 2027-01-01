//! Loads the model `frink-server` actually serves.
//!
//! If `FRINK_MODEL_PATH` is set, this loads a real checkpoint: a
//! `.gguf` **file** through either the generic `Decoder` path or
//! [`frink_models::load_mla_engine_from_path`] for MLA architectures
//! (deepseek2 / mistral4 dense-lead), [`frink_models::load_gemma4_engine_from_path`]
//! for Gemma-4, [`frink_models::load_inkling2_engine_from_path`] for Inkling 2
//! (`inkling2`, `inkling2_loop`, on the CPU or Metal),
//! [`frink_models::load_deepseek4_engine_from_path`] for DeepSeek-V4
//! (`deepseek4`, on the CPU or Metal),
//! [`frink_models::load_nemochonk_engine_from_path`] for Mistral 5
//! (`nemochonk`, on the CPU),
//! [`frink_models::load_zaya1_engine_from_path`] for ZAYA1
//! (`zaya1`, on the CPU or whole on Metal),
//! [`frink_models::load_metis16_engine_from_path`] for Metis 1.6
//! (`metis16`, on the CPU or whole on Metal),
//! [`frink_models::load_qwen4exp_engine_from_path`] for Qwen4
//! (`qwen4exp`, on the CPU or Metal),
//! [`frink_models::load_glm5_next_engine_from_path`] for GLM-5.3-Flash
//! (`glm5-next`, on the CPU or Metal), or
//! [`frink_models::load_mla_dsa_engine_from_path`]
//! for GLM-5.2 GGUFs (`glm-dsa`) when
//! the file itself names via `tokenizer.ggml.model`
//! (`gpt2` -> `GgufBpeTokenizer`, `llama` -> `GgufSpmTokenizer`, `t5` ->
//! `GgufUnigramTokenizer`); or a Kimi K3 checkpoint **directory** (real
//! `model.safetensors.index.json` + shards, `tiktoken.model`, optional
//! `config.json` and `tokenizer_config.json`) through `kimi_loader::load_kimi_checkpoint`
//! and `KimiTokenizer`, wrapped in the generic `frink_models::Engine`/
//! `TextTokenizer` traits (see `engine` module) so `frink-server` can
//! serve either through the same `/v1/chat/completions` endpoint (see
//! `LoadedModel`/`crate::Model` in `main.rs`). A GGUF checkpoint is a
//! single file; a Kimi K3 checkpoint is always a directory (its shards,
//! index, and tokenizer files can't be one file), whose `config.json`
//! names `KimiK3ForConditionalGeneration`. Any other Hugging Face
//! directory is read as the GGUF the pinned converter would write
//! (`frink_gguf::hf`) and served like one, or refused by the name of
//! its architecture.
//!
//! If `FRINK_MODEL_PATH` is unset, falls back to the previous
//! synthetic-weight demo behavior (small random weights for one of the
//! three built-in presets, byte tokenizer, always the GGUF-shaped path)
//! so the server still starts and demonstrates the request/response
//! pipeline without requiring a checkpoint on disk -- but logs a loud
//! warning that this is not real model output.

use std::path::Path;
use std::sync::Arc;

use frink_gguf::ShardedGguf;
use frink_models::expert_fit::{expert_budget, Beside, Weights};
use frink_models::tokenizer::{StopTokens, SuppressedTokens};
use frink_models::{
    deepseek_v4_pro, glm_5_2, kimi_k3, load_deepseek4_engine_from_path,
    load_gemma4_engine_from_path, load_glm5_next_engine_from_path, load_inkling2_engine_from_path,
    load_metis16_engine_from_path, load_mla_dsa_engine_from_path, load_mla_engine_from_path,
    load_nemochonk_engine_from_path, load_qwen4exp_engine_from_path, load_zaya1_engine_from_path,
    select_engine_kind, Decoder, Deepseek4Engine, Gemma4Engine, Glm5NextEngine, Inkling2Engine,
    KimiEngine, Metis16Engine, MlaDsaEngine, MlaEngine, ModelConfig, NemochonkEngine,
    Qwen4expEngine, SelectedEngineKind, ServedEngine, Zaya1Engine,
};

/// The expert store's budget for a checkpoint of `weights`, `None` to
/// load it resident: the CLI's decision too
/// ([`frink_models::expert_fit`]).
fn expert_cache_bytes_for(weights: Weights, beside: Beside) -> anyhow::Result<Option<u64>> {
    let budget = expert_budget(weights, beside).map_err(anyhow::Error::msg)?;
    match (budget.notice, budget.cache_bytes) {
        (Some(notice), _) => tracing::warn!("{notice}"),
        (None, Some(b)) => tracing::info!("expert streaming enabled: bounded cache of {b} bytes"),
        (None, None) => {}
    }
    Ok(budget.cache_bytes)
}

pub use frink_models::GgufTokenizer as ServerTokenizer;

/// What a GGUF's header says that the decoder never reads, kept from the
/// load so the routes that report or need it do not reopen the file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct GgufFacts {
    /// The vocabulary's fill-in-the-middle tokens, for `/infill`.
    pub fim: frink_models::tokenizer::FimTokens,
    /// `general.file_type`, for `/props`' `model_ftype`.
    pub file_type: Option<u64>,
    /// The tokens it is never to sample.
    pub suppressed: SuppressedTokens,
}

impl GgufFacts {
    pub fn from_gguf(file: &impl frink_gguf::TensorSource) -> anyhow::Result<Self> {
        Ok(GgufFacts {
            fim: frink_models::tokenizer::FimTokens::from_gguf(file),
            file_type: file.metadata_u64("general.file_type"),
            suppressed: SuppressedTokens::from_gguf(file)?,
        })
    }
}

pub struct GgufLoaded {
    pub decoder: Decoder,
    pub tokenizer: ServerTokenizer,
    pub stop_tokens: StopTokens,
    pub bos_id: Option<usize>,
    /// See [`GgufFacts`]. Default for the synthetic fallback, which has
    /// no file.
    pub facts: GgufFacts,
    /// True when this is the synthetic-random-weights fallback rather
    /// than a real checkpoint -- surfaced in `/v1/models` and logged so
    /// nobody mistakes demo output for a real completion.
    pub is_synthetic: bool,
    /// Compiled from the GGUF's own `tokenizer.chat_template` metadata
    /// (see `crate::chat_template`); the role-labeled builtin for the
    /// synthetic fallback, since there's no real checkpoint to carry one.
    pub chat_template: crate::chat_template::PromptTemplate,
}

pub struct KimiLoaded {
    pub engine: KimiEngine,
    pub tokenizer: frink_models::kimi_tokenizer::KimiTokenizer,
    pub stop_tokens: StopTokens,
    pub chat_template: crate::chat_template::PromptTemplate,
}

/// A GGUF served by one of the dedicated engines (MLA, Gemma-4,
/// GLM-5.2, Inkling 2): the engine plus what every one of them needs
/// from the file around it. One struct for all of them, so the fields a
/// route reads cannot come to differ between engines (ADR 0004).
pub struct EngineLoaded<E> {
    pub engine: E,
    pub tokenizer: ServerTokenizer,
    pub stop_tokens: StopTokens,
    /// The tokens the checkpoint is never to sample.
    pub suppressed: SuppressedTokens,
    pub bos_id: Option<usize>,
    pub name: String,
    pub chat_template: crate::chat_template::PromptTemplate,
}

/// Either real checkpoint shape this server can serve. See this
/// module's doc comment for how `load()` picks between them.
#[allow(clippy::large_enum_variant)]
pub enum LoadedModel {
    Gguf(GgufLoaded),
    Kimi(KimiLoaded),
    Mla(EngineLoaded<MlaEngine>),
    Gemma4(EngineLoaded<Gemma4Engine>),
    MlaDsa(EngineLoaded<MlaDsaEngine>),
    /// Inkling 2 (`inkling2`, `inkling2_loop`), on the host or Metal.
    Inkling2(EngineLoaded<Inkling2Engine>),
    /// DeepSeek-V4 (`deepseek4`), on the host or on Metal.
    Deepseek4(EngineLoaded<Deepseek4Engine>),
    /// Mistral 5 (`nemochonk`), on the host.
    Nemochonk(EngineLoaded<NemochonkEngine>),
    /// ZAYA1 (`zaya1`), on the host or whole on Metal.
    Zaya1(EngineLoaded<Zaya1Engine>),
    /// Metis 1.6 (`metis16`), on the host or whole on Metal.
    Metis16(EngineLoaded<Metis16Engine>),
    /// Qwen4 (`qwen4exp`), on the host or on Metal.
    Qwen4exp(EngineLoaded<Qwen4expEngine>),
    /// GLM-5.3-Flash (`glm5-next`), on the host or on Metal.
    Glm5Next(EngineLoaded<Glm5NextEngine>),
    /// An encoder-only embedding checkpoint (`bert`/BGE). It has no
    /// output head, so it never reaches any of the decoder loaders --
    /// see `crate::loaded::Loaded` for why it is not a `Model`.
    Encoder(Arc<frink_models::EmbeddingModel>),
}

impl LoadedModel {
    /// Re-picks what llama.cpp decides from the run's `n_ctx`, LongRoPE's
    /// factor set. The loaders picked for the file's `context_length`.
    pub(crate) fn apply_runtime_context(&mut self, ctx: usize) {
        use frink_models::Engine;
        match self {
            Self::Gguf(m) => m.decoder.config.apply_runtime_context(ctx),
            Self::Kimi(m) => m.engine.apply_runtime_context(ctx),
            Self::Mla(m) => m.engine.apply_runtime_context(ctx),
            Self::Gemma4(m) => m.engine.apply_runtime_context(ctx),
            Self::MlaDsa(m) => m.engine.apply_runtime_context(ctx),
            Self::Inkling2(m) => m.engine.apply_runtime_context(ctx),
            Self::Deepseek4(m) => m.engine.apply_runtime_context(ctx),
            Self::Nemochonk(m) => m.engine.apply_runtime_context(ctx),
            Self::Zaya1(m) => m.engine.apply_runtime_context(ctx),
            Self::Metis16(m) => m.engine.apply_runtime_context(ctx),
            Self::Qwen4exp(m) => m.engine.apply_runtime_context(ctx),
            Self::Glm5Next(m) => m.engine.apply_runtime_context(ctx),
            Self::Encoder(_) => {}
        }
    }
}

/// Opens an encoder-only checkpoint, or refuses naming what it needs.
///
/// Reached from [`load_gguf_file`] when the file's own
/// `general.architecture` is one the capability registry scopes as
/// encoder/embedding. That test happens BEFORE any decoder dispatch on
/// purpose: sending a `bert` GGUF down the generic path answered a real
/// download with "tokenizer `bert` ... frink cannot read yet", which is
/// true of the decoder path and beside the point -- the file is an
/// embedding model, and saying so is the difference between a user
/// loading it correctly and a user going looking for a tokenizer bug.
fn load_encoder_checkpoint(path: &str) -> anyhow::Result<Arc<frink_models::EmbeddingModel>> {
    let model = frink_models::EmbeddingModel::from_gguf_path(path)
        .map_err(|e| anyhow::anyhow!("{path}: {e}"))?;
    tracing::info!(
        "loaded embedding model '{}' ({}, {} dims, pooling {}, max {} tokens). This is an \
         ENCODER: /v1/embeddings serves it and /v1/chat/completions refuses it.",
        model.name(),
        model.architecture(),
        model.n_embd(),
        model.pooling_type().name(),
        model.n_ctx_train(),
    );
    Ok(Arc::new(model))
}

/// A checkpoint as loaded, and the sampler defaults its requests fill
/// their gaps from: the sampling flags over the GGUF's own
/// `general.sampling.*` (`crate::sampling_defaults::for_file`), or the
/// flags alone where there is no GGUF.
pub(crate) struct Checkpoint {
    pub(crate) model: LoadedModel,
    pub(crate) sampling: crate::sampling_defaults::ServedDefaults,
}

impl Checkpoint {
    /// A checkpoint with no GGUF sampling keys behind it.
    fn flags_only(model: LoadedModel) -> Self {
        Checkpoint {
            model,
            sampling: crate::sampling_defaults::flags_only(),
        }
    }
}

pub(crate) fn load() -> anyhow::Result<Checkpoint> {
    match std::env::var("FRINK_MODEL_PATH") {
        Ok(path) => load_from_path(&path),
        Err(_) => {
            let preset = std::env::var("FRINK_PRESET").unwrap_or_else(|_| "glm-5.2".to_string());
            tracing::warn!(
                "FRINK_MODEL_PATH not set -- serving synthetic random weights for preset \
                 '{preset}' with a byte tokenizer, not a real checkpoint. Set \
                 FRINK_MODEL_PATH=/path/to/model.gguf (or a Kimi K3 checkpoint directory) to \
                 serve a real model."
            );
            Ok(Checkpoint::flags_only(LoadedModel::Gguf(GgufLoaded {
                decoder: build_synthetic_decoder(&preset)?,
                tokenizer: ServerTokenizer::Byte,
                stop_tokens: StopTokens::default(),
                bos_id: None,
                facts: GgufFacts::default(),
                is_synthetic: true,
                chat_template: crate::chat_template::PromptTemplate::for_synthetic_weights()?,
            })))
        }
    }
}

pub(crate) fn load_gguf_file(path: &str) -> anyhow::Result<Checkpoint> {
    let file = ShardedGguf::open(path)?;
    if file.shard_count() > 1 {
        tracing::info!(
            "split GGUF checkpoint: {} shards, {} tensors total",
            file.shard_count(),
            file.tensor_count()
        );
    }
    let arch = file.metadata_str("general.architecture");
    frink_models::mmproj::note_mmproj_beside(Path::new(path));
    // Before every decoder dispatch: an encoder has no output head,
    // so none of them could ever serve it, and it samples nothing.
    if arch.is_some_and(frink_models::is_embedding_arch) {
        return load_encoder_checkpoint(path)
            .map(|e| Checkpoint::flags_only(LoadedModel::Encoder(e)));
    }
    if let Some(refusal) = arch.and_then(refuse_encoder_decoder) {
        anyhow::bail!("{path}: {refusal}");
    }
    // Read before the weights, so a default this server cannot serve
    // refuses the checkpoint before the expensive part of the load.
    let sampling =
        crate::sampling_defaults::for_file(&file).map_err(|e| anyhow::anyhow!("{path}: {e}"))?;
    let with = |model| Checkpoint { model, sampling };
    if let Some(arch) = arch {
        if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::MlaDsa)) {
            crate::lora::refuse_env_for_engine(frink_models::mla_dsa::family_name(arch))?;
            return load_mla_dsa_checkpoint(path, &file).map(|m| with(LoadedModel::MlaDsa(m)));
        }
        if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Mla)) {
            crate::lora::refuse_env_for_engine("MLA")?;
            return load_mla_checkpoint(path, &file).map(|m| with(LoadedModel::Mla(m)));
        }
        if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Gemma4)) {
            crate::lora::refuse_env_for_engine("Gemma-4")?;
            return load_gemma4_checkpoint(path, &file).map(|m| with(LoadedModel::Gemma4(m)));
        }
        if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Inkling2)) {
            crate::lora::refuse_env_for_engine("Inkling 2")?;
            crate::cli::refuse_offload_the_engine_cannot_do(
                arch,
                crate::cli::offload_ask(),
                cfg!(feature = "metal"),
            )?;
            return load_inkling2_checkpoint(path, &file).map(|m| with(LoadedModel::Inkling2(m)));
        }
        if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Deepseek4)) {
            crate::lora::refuse_env_for_engine("DeepSeek-V4")?;
            crate::cli::refuse_offload_the_engine_cannot_do(
                arch,
                crate::cli::offload_ask(),
                cfg!(feature = "metal"),
            )?;
            let positions = crate::budget::context_of(&file, arch);
            let beside = Beside::of(&file, positions);
            let budget = expert_cache_bytes_for(Weights::of(&file), beside)?;
            let n_batch = crate::prefill_batch::logical_batch();
            return load_deepseek4_checkpoint(path, &file, budget, n_batch)
                .map(|m| with(LoadedModel::Deepseek4(m)));
        }
        if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Nemochonk)) {
            crate::lora::refuse_env_for_engine("NemoChonk")?;
            crate::cli::refuse_offload_the_engine_cannot_do(
                arch,
                crate::cli::offload_ask(),
                cfg!(feature = "metal"),
            )?;
            let budget = expert_cache_bytes_for(Weights::of(&file), Beside::default())?;
            return load_nemochonk_checkpoint(path, &file, budget)
                .map(|m| with(LoadedModel::Nemochonk(m)));
        }
        if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Zaya1)) {
            crate::lora::refuse_env_for_engine("ZAYA1")?;
            crate::cli::refuse_offload_the_engine_cannot_do(
                arch,
                crate::cli::offload_ask(),
                cfg!(feature = "metal"),
            )?;
            let budget = expert_cache_bytes_for(Weights::of(&file), Beside::default())?;
            return load_zaya1_checkpoint(path, &file, budget).map(|m| with(LoadedModel::Zaya1(m)));
        }
        if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Metis16)) {
            crate::lora::refuse_env_for_engine("Metis 1.6")?;
            crate::cli::refuse_offload_the_engine_cannot_do(
                arch,
                crate::cli::offload_ask(),
                cfg!(feature = "metal"),
            )?;
            let budget = expert_cache_bytes_for(Weights::of(&file), Beside::default())?;
            return load_metis16_checkpoint(path, &file, budget)
                .map(|m| with(LoadedModel::Metis16(m)));
        }
        if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Qwen4exp)) {
            crate::lora::refuse_env_for_engine("Qwen4")?;
            crate::cli::refuse_offload_the_engine_cannot_do(
                arch,
                crate::cli::offload_ask(),
                cfg!(feature = "metal"),
            )?;
            let budget = expert_cache_bytes_for(Weights::of(&file), Beside::default())?;
            return load_qwen4exp_checkpoint(path, &file, budget)
                .map(|m| with(LoadedModel::Qwen4exp(m)));
        }
        if matches!(select_engine_kind(arch), Ok(SelectedEngineKind::Glm5Next)) {
            crate::lora::refuse_env_for_engine("GLM-5.3-Flash")?;
            crate::cli::refuse_offload_the_engine_cannot_do(
                arch,
                crate::cli::offload_ask(),
                cfg!(feature = "metal"),
            )?;
            let budget = expert_cache_bytes_for(Weights::of(&file), Beside::default())?;
            return load_glm5_next_checkpoint(path, &file, budget)
                .map(|m| with(LoadedModel::Glm5Next(m)));
        }
    }
    load_real_gguf_checkpoint(path, &file).map(|m| with(LoadedModel::Gguf(m)))
}

/// Why this server does not serve an encoder-decoder. llama-server loads
/// one, forced to one slot (`server-context.cpp:1461-1465`), but every text
/// batch of its goes to `llama_decode` (`:5148`): it runs the encoder for the audio
/// of a speech model alone (`mtmd-helper.cpp:178-180`). T5's answer would then
/// have been written without its prompt.
pub(crate) fn refuse_encoder_decoder(arch: &str) -> Option<String> {
    let kind = select_engine_kind(arch);
    matches!(kind, Ok(SelectedEngineKind::EncoderDecoder)).then(|| {
        format!(
            "architecture {arch:?} is an encoder-decoder, which this server does not serve: \
             llama-server never runs the encoder over a text prompt. `frink -m` runs it, as \
             llama-completion does"
        )
    })
}

/// Opens a GGUF on one of the dedicated engines. `load` builds the
/// engine and `unwrap` takes it out of [`ServedEngine`]; everything
/// around it (tokenizer, stop set, BOS, name, chat template) is read
/// here, once for every engine.
fn load_engine_checkpoint<E>(
    path: &str,
    file: &ShardedGguf,
    label: &str,
    load: impl FnOnce(&Path) -> Result<ServedEngine, frink_models::LoadError>,
    unwrap: impl FnOnce(ServedEngine) -> Option<E>,
) -> anyhow::Result<EngineLoaded<E>> {
    let arch = file
        .metadata_str("general.architecture")
        .unwrap_or("unknown")
        .to_string();
    let name = file
        .metadata_str("general.name")
        .unwrap_or(arch.as_str())
        .to_string();
    tracing::info!("loading GGUF as {label} engine (arch={arch}, name={name})");
    let served = load(Path::new(path)).map_err(|e| anyhow::anyhow!("{e}"))?;
    let engine = unwrap(served)
        .ok_or_else(|| anyhow::anyhow!("expected the {label} engine for architecture {arch}"))?;

    let tokenizer = ServerTokenizer::from_gguf(file)?;
    // The whole EOG set, not `eos_token_id` alone: see
    // `frink_models::tokenizer::StopTokens`.
    let stop_tokens = StopTokens::from_gguf(file);
    // Only surface BOS when llama.cpp would add it (see
    // `frink_models::tokenizer::should_add_bos_token`). Qwen2/BPE leave
    // add_bos=false; prepending `<|endoftext|>` poisons decode.
    let bos_id = if frink_models::tokenizer::should_add_bos_token(file) {
        file.metadata_u64("tokenizer.ggml.bos_token_id")
            .map(|v| v as usize)
    } else {
        None
    };
    let byte_tokenizer = matches!(tokenizer, ServerTokenizer::Byte);
    let chat_template =
        crate::chat_template::PromptTemplate::for_gguf(file, Some(arch.as_str()), byte_tokenizer)?;
    tracing::info!("chat template: {}", chat_template.describe());

    Ok(EngineLoaded {
        engine,
        tokenizer,
        stop_tokens,
        suppressed: SuppressedTokens::from_gguf(file)?,
        bos_id,
        name,
        chat_template,
    })
}

/// An architecture of `frink_models::mla_dsa::SERVED`: on the host, whole on
/// Metal, or on the host with its matrix products on a device.
pub(crate) fn load_mla_dsa_checkpoint(
    path: &str,
    file: &ShardedGguf,
) -> anyhow::Result<EngineLoaded<MlaDsaEngine>> {
    let arch = file
        .metadata_str("general.architecture")
        .unwrap_or_default();
    let mut loaded = load_engine_checkpoint(
        path,
        file,
        frink_models::mla_dsa::family_name(arch),
        load_mla_dsa_engine_from_path,
        |s| match s {
            ServedEngine::MlaDsa(e) => Some(*e),
            _ => None,
        },
    )?;
    let engine = &mut loaded.engine;
    engine.kv_dtype =
        frink_models::engine_kv_dtype(engine.hp.name, crate::budget::server_host_kv_types()?)
            .map_err(anyhow::Error::msg)?;
    engine.flash_attn = crate::budget::server_flash_attn()?;
    for note in engine.notes() {
        tracing::warn!("{note}");
    }
    Ok(loaded)
}

fn load_mla_checkpoint(path: &str, file: &ShardedGguf) -> anyhow::Result<EngineLoaded<MlaEngine>> {
    load_engine_checkpoint(path, file, "MLA", load_mla_engine_from_path, |s| match s {
        ServedEngine::Mla(e) => Some(e),
        _ => None,
    })
}

pub(crate) fn load_gemma4_checkpoint(
    path: &str,
    file: &ShardedGguf,
) -> anyhow::Result<EngineLoaded<Gemma4Engine>> {
    let mut loaded = load_engine_checkpoint(
        path,
        file,
        "Gemma4",
        load_gemma4_engine_from_path,
        |s| match s {
            ServedEngine::Gemma4(e) => Some(*e),
            _ => None,
        },
    )?;
    loaded.engine.kv_dtype = frink_models::engine_kv_dtype(
        loaded.engine.hp.family(),
        crate::budget::server_host_kv_types()?,
    )
    .map_err(anyhow::Error::msg)?;
    loaded.engine.flash_attn = crate::budget::server_flash_attn()?;
    Ok(loaded)
}

/// Inkling 2, on the host or, on a Metal build with offload on, whole on
/// Metal, its K/V store included, where the device run takes the file
/// (as under `frink run`). The store's width is `--ctk` on this build's
/// backend, as for Gemma-4 and as `frink run` sets it.
fn load_inkling2_checkpoint(
    path: &str,
    file: &ShardedGguf,
) -> anyhow::Result<EngineLoaded<Inkling2Engine>> {
    let mut loaded = load_engine_checkpoint(
        path,
        file,
        "Inkling2",
        load_inkling2_engine_from_path,
        |s| match s {
            ServedEngine::Inkling2(e) => Some(*e),
            _ => None,
        },
    )?;
    loaded.engine.kv_dtype =
        frink_models::engine_kv_dtype("Inkling 2", crate::budget::server_host_kv_types()?)
            .map_err(anyhow::Error::msg)?;
    loaded.engine.flash_attn = crate::budget::server_flash_attn()?;
    Ok(loaded)
}

/// DeepSeek-V4 or V4.1, on the host or, V4 alone, on Metal, its experts
/// streamed through a store of `budget` bytes when given.
pub(crate) fn load_deepseek4_checkpoint(
    path: &str,
    file: &ShardedGguf,
    budget: Option<u64>,
    n_batch: usize,
) -> anyhow::Result<EngineLoaded<Deepseek4Engine>> {
    let mut loaded = load_engine_checkpoint(
        path,
        file,
        "DeepSeek-V4",
        |p| load_deepseek4_engine_from_path(p, budget),
        |s| match s {
            ServedEngine::Deepseek4(e) => Some(*e),
            _ => None,
        },
    )?;
    loaded.engine.kv_dtype =
        frink_models::engine_kv_dtype("DeepSeek-V4", crate::budget::server_host_kv_types()?)
            .map_err(anyhow::Error::msg)?;
    loaded.engine.flash_attn = crate::budget::server_flash_attn()?;
    if crate::cli::offload_ask().is_explicit() {
        loaded.engine.require_device().map_err(anyhow::Error::msg)?;
    }
    tracing::info!("DeepSeek-V4 runs on {}", loaded.engine.placement());
    // V4.1's last layers run only the end of a batch, so `-b` is part of
    // the answer.
    loaded.engine.n_batch = n_batch;
    Ok(loaded)
}

/// Mistral 5, on the host, its experts streamed through a store of
/// `budget` bytes when given.
pub(crate) fn load_nemochonk_checkpoint(
    path: &str,
    file: &ShardedGguf,
    budget: Option<u64>,
) -> anyhow::Result<EngineLoaded<NemochonkEngine>> {
    let mut loaded = load_engine_checkpoint(
        path,
        file,
        "NemoChonk",
        |p| load_nemochonk_engine_from_path(p, budget),
        |s| match s {
            ServedEngine::Nemochonk(e) => Some(*e),
            _ => None,
        },
    )?;
    loaded.engine.kv_dtype =
        frink_models::engine_kv_dtype("NemoChonk", crate::budget::server_host_kv_types()?)
            .map_err(anyhow::Error::msg)?;
    loaded.engine.flash_attn = crate::budget::server_flash_attn()?;
    Ok(loaded)
}

/// ZAYA1, on the host or on Metal, its experts streamed through a store of
/// `budget` bytes when given, which the host alone reads.
pub(crate) fn load_zaya1_checkpoint(
    path: &str,
    file: &ShardedGguf,
    budget: Option<u64>,
) -> anyhow::Result<EngineLoaded<Zaya1Engine>> {
    let mut loaded = load_engine_checkpoint(
        path,
        file,
        "ZAYA1",
        |p| load_zaya1_engine_from_path(p, budget),
        |s| match s {
            ServedEngine::Zaya1(e) => Some(*e),
            _ => None,
        },
    )?;
    loaded.engine.kv_dtype =
        frink_models::engine_kv_dtype("ZAYA1", crate::budget::server_host_kv_types()?)
            .map_err(anyhow::Error::msg)?;
    loaded.engine.flash_attn = crate::budget::server_flash_attn()?;
    if crate::cli::offload_ask().is_explicit() {
        loaded.engine.require_device().map_err(anyhow::Error::msg)?;
    }
    Ok(loaded)
}

/// Metis 1.6, on the host or on Metal, its experts streamed through a store
/// of `budget` bytes when given, which the host alone reads.
pub(crate) fn load_metis16_checkpoint(
    path: &str,
    file: &ShardedGguf,
    budget: Option<u64>,
) -> anyhow::Result<EngineLoaded<Metis16Engine>> {
    let mut loaded = load_engine_checkpoint(
        path,
        file,
        "Metis 1.6",
        |p| load_metis16_engine_from_path(p, budget),
        |s| match s {
            ServedEngine::Metis16(e) => Some(*e),
            _ => None,
        },
    )?;
    loaded.engine.kv_dtype =
        frink_models::engine_kv_dtype("Metis 1.6", crate::budget::server_host_kv_types()?)
            .map_err(anyhow::Error::msg)?;
    loaded.engine.flash_attn = crate::budget::server_flash_attn()?;
    if crate::cli::offload_ask().is_explicit() {
        loaded.engine.require_device().map_err(anyhow::Error::msg)?;
    }
    Ok(loaded)
}

/// Qwen4, on the host or on Metal, its experts streamed through a store
/// of `budget` bytes when given, which the host alone reads.
pub(crate) fn load_qwen4exp_checkpoint(
    path: &str,
    file: &ShardedGguf,
    budget: Option<u64>,
) -> anyhow::Result<EngineLoaded<Qwen4expEngine>> {
    let mut loaded = load_engine_checkpoint(
        path,
        file,
        "Qwen4",
        |p| load_qwen4exp_engine_from_path(p, budget),
        |s| match s {
            ServedEngine::Qwen4exp(e) => Some(*e),
            _ => None,
        },
    )?;
    loaded.engine.kv_dtype =
        frink_models::engine_kv_dtype("Qwen4", crate::budget::server_host_kv_types()?)
            .map_err(anyhow::Error::msg)?;
    loaded.engine.flash_attn = crate::budget::server_flash_attn()?;
    if crate::cli::offload_ask().is_explicit() {
        loaded.engine.require_device().map_err(anyhow::Error::msg)?;
    }
    Ok(loaded)
}

/// GLM-5.3-Flash, on the host or on Metal, its experts streamed through a
/// store of `budget` bytes when given, which the host alone reads.
pub(crate) fn load_glm5_next_checkpoint(
    path: &str,
    file: &ShardedGguf,
    budget: Option<u64>,
) -> anyhow::Result<EngineLoaded<Glm5NextEngine>> {
    let mut loaded = load_engine_checkpoint(
        path,
        file,
        "GLM-5.3-Flash",
        |p| load_glm5_next_engine_from_path(p, budget),
        |s| match s {
            ServedEngine::Glm5Next(e) => Some(*e),
            _ => None,
        },
    )?;
    loaded.engine.kv_dtype =
        frink_models::engine_kv_dtype("GLM-5.3-Flash", crate::budget::server_host_kv_types()?)
            .map_err(anyhow::Error::msg)?;
    loaded.engine.flash_attn = crate::budget::server_flash_attn()?;
    if crate::cli::offload_ask().is_explicit() {
        loaded.engine.require_device().map_err(anyhow::Error::msg)?;
    }
    Ok(loaded)
}

fn load_real_gguf_checkpoint(path: &str, file: &ShardedGguf) -> anyhow::Result<GgufLoaded> {
    let mut config = ModelConfig::from_gguf(file)?;
    config.set_run_attention(
        crate::budget::server_host_kv_types()?,
        crate::budget::server_flash_attn()?,
    );
    if let Some(arch) = file.metadata_str("general.architecture") {
        frink_models::ensure_generic_decoder(arch).map_err(|e| anyhow::anyhow!("{e}"))?;
    }
    let all_confirmed =
        config.best_effort_fields.len() == 1 && config.best_effort_fields[0].starts_with("none --");
    if !all_confirmed {
        tracing::warn!(
            "some model config fields could not be read from this GGUF file's own metadata \
             and were inferred instead: {:?}",
            config.best_effort_fields
        );
    }

    let tokenizer = ServerTokenizer::from_gguf(file)?;

    // The whole EOG set, not `eos_token_id` alone: see
    // `frink_models::tokenizer::StopTokens`.
    let stop_tokens = StopTokens::from_gguf(file);
    // Only surface BOS when llama.cpp would add it (see
    // `frink_models::tokenizer::should_add_bos_token`). Qwen2/BPE leave
    // add_bos=false; prepending `<|endoftext|>` poisons decode.
    let bos_id = if frink_models::tokenizer::should_add_bos_token(file) {
        file.metadata_u64("tokenizer.ggml.bos_token_id")
            .map(|v| v as usize)
    } else {
        None
    };

    let byte_tokenizer = matches!(tokenizer, ServerTokenizer::Byte);
    let chat_template = crate::chat_template::PromptTemplate::for_gguf(
        file,
        file.metadata_str("general.architecture"),
        byte_tokenizer,
    )?;
    tracing::info!("chat template: {}", chat_template.describe());

    // Opt-in expert streaming: with FRINK_EXPERT_CACHE_BYTES set (or
    // FRINK_SSD_STREAMING=1, which defaults the cache to 2 GiB),
    // routed experts are not loaded resident -- they stream through a
    // bounded, lease-protected cache of that many bytes (one global
    // budget across all layers), reading from the checkpoint file on
    // miss. Output is bit-identical to resident loading (same bytes,
    // same kernels); the trade is RAM footprint vs. read I/O.
    // The file's own size is the weight footprint, which is what the
    // automatic decision needs and why it cannot be made without a path.
    let expert_cache_bytes = expert_cache_bytes_for(Weights::of(file), Beside::default())?;
    let mut decoder = Decoder::from_gguf_with_expert_cache(path, config, expert_cache_bytes)?;
    // After the base, before it becomes the active model: an adapter the
    // checkpoint does not fit fails the load by name.
    crate::lora::attach_from_env(&mut decoder, file)?;
    if let Some(notice) = decoder.placement_notice() {
        use crate::srvlog::{log, Level, Sub};
        log(Level::Warn, Sub::Srv, "load_model", &notice);
    }

    Ok(GgufLoaded {
        decoder,
        tokenizer,
        stop_tokens,
        bos_id,
        facts: GgufFacts::from_gguf(file)?,
        is_synthetic: false,
        chat_template,
    })
}

/// Loads a real Kimi K3 checkpoint directory, mirroring
/// `frink-cli`'s `run-kimi` command exactly (same real file layout,
/// same real hparams/config assembly) so this is genuinely new
/// plumbing wired into the server, not a reimplementation with its own
/// untested assumptions.
fn load_real_kimi_checkpoint(dir: &str) -> anyhow::Result<KimiLoaded> {
    load_kimi_checkpoint_with_config(
        dir,
        kimi_k3(),
        frink_models::kimi_loader::KimiRealHparams::real(),
    )
}

/// The real loading logic, parametrized over `model_cfg`/`hp` so it can
/// be exercised end to end against a small synthetic checkpoint in
/// tests (Kimi K3's real shape -- 7168 hidden dim, 896 experts -- makes
/// a real-shaped on-disk fixture impractical for a unit test) --
/// mirrors how `kimi_loader::load_kimi_checkpoint` itself is already
/// generic over these two, rather than hardcoding the real preset the
/// way `frink-cli`'s `run-kimi` command does. `load_real_kimi_checkpoint`
/// (the real entry point `load()` calls) always passes the real
/// `kimi_k3()`/`KimiRealHparams::real()` -- this function's
/// parametrization is purely for testability, not a behavior change.
pub(crate) fn load_kimi_checkpoint_with_config(
    dir: &str,
    model_cfg: ModelConfig,
    hp: frink_models::kimi_loader::KimiRealHparams,
) -> anyhow::Result<KimiLoaded> {
    let dir_path = Path::new(dir);
    let index_path = dir_path.join("model.safetensors.index.json");
    tracing::info!(
        "loading real Kimi K3 checkpoint index: {}",
        index_path.display()
    );
    let shard = frink_safetensors::ShardedSafetensors::open_index(&index_path)?;

    tracing::info!(
        "loading all {} real layers (eagerly touches every routed expert's mmap range, \
         never materializes a dequantized f32 copy)...",
        model_cfg.n_layers
    );
    // Same opt-in as the GGUF path: FRINK_EXPERT_CACHE_BYTES (or
    // FRINK_SSD_STREAMING) streams routed experts through one bounded,
    // lease-protected store instead of holding every expert object
    // resident (bit-identical output).
    // Every shard beside the index, summed. An unreadable directory
    // yields 0, which resolves to Resident: refusing to guess beats
    // putting a model that would have fitted onto the slow path.
    let weight_bytes: u64 = index_path
        .parent()
        .and_then(|dir| std::fs::read_dir(dir).ok())
        .map(|entries| {
            entries
                .filter_map(|e| e.ok())
                .filter(|e| {
                    e.path()
                        .extension()
                        .is_some_and(|x| x == "safetensors" || x == "gguf")
                })
                .filter_map(|e| e.metadata().ok().map(|m| m.len()))
                .sum()
        })
        .unwrap_or(0);
    // How much of it is experts is not read here, so nothing streams
    // unless asked to: a checkpoint that does not fit loads with a
    // warning.
    let weights = Weights {
        total: weight_bytes,
        experts: 0,
    };
    let expert_cache_bytes = expert_cache_bytes_for(weights, Beside::default())?;
    let weights = frink_models::kimi_loader::load_kimi_checkpoint_with_expert_cache(
        &shard,
        &model_cfg,
        &hp,
        expert_cache_bytes,
    )?;
    tracing::info!("loaded. vocab size: {}", weights.output_head.rows());

    let vocab_path = dir_path.join("tiktoken.model");
    let vocab_text = std::fs::read_to_string(&vocab_path)?;
    let ranks = frink_models::kimi_tokenizer::parse_tiktoken_vocab(&vocab_text)?;
    let tokenizer_config_path = dir_path.join("tokenizer_config.json");
    let tokenizer_config_text = if tokenizer_config_path.exists() {
        Some(std::fs::read_to_string(&tokenizer_config_path)?)
    } else {
        None
    };
    let special_tokens = match &tokenizer_config_text {
        Some(text) => frink_models::kimi_tokenizer::parse_special_tokens(text)?,
        None => std::collections::HashMap::new(),
    };
    // Kimi K3's vocabulary is `tokenizer_config.json`, not GGUF
    // metadata, so the EOG set is derived from the special-token names
    // and from `config.json`: stopping only on `[EOS]`, which ends the
    // sequence, runs the model past its own turn.
    let stop_tokens = frink_models::kimi_tokenizer::stop_tokens(dir_path, &special_tokens)?;
    let tokenizer =
        frink_models::kimi_tokenizer::KimiTokenizer::new(ranks, special_tokens.clone())?;
    tracing::info!(
        "loaded real tokenizer: {} base tokens, {} stop tokens",
        tokenizer.vocab_size(),
        stop_tokens.len()
    );

    // Kimi K3's checkpoint carries its chat template as a top-level
    // string field in `tokenizer_config.json` (the real HuggingFace
    // convention), not GGUF metadata -- read it the same way, then
    // compile it with the same evaluator every other checkpoint uses.
    let chat_template_str = tokenizer_config_text.as_deref().and_then(|text| {
        serde_json::from_str::<serde_json::Value>(text)
            .ok()
            .and_then(|v| v.get("chat_template")?.as_str().map(str::to_string))
    });
    let chat_template =
        crate::chat_template::PromptTemplate::for_tokenizer_config(chat_template_str.as_deref())?;
    tracing::info!("chat template: {}", chat_template.describe());

    let frink_models::config::AttentionKind::KimiHybrid(hybrid) = &model_cfg.attention else {
        anyhow::bail!("kimi_k3() preset must use AttentionKind::KimiHybrid");
    };
    let decoder_cfg = frink_models::kimi_decoder::KimiDecoderConfig {
        attn_res_block_size: 12,
        rms_norm_eps: model_cfg.rms_norm_eps,
        situ_beta: 4.0,
        situ_linear_beta: 25.0,
        moe: frink_models::latent_moe::KimiMoeConfig {
            n_experts_active: model_cfg.moe.n_experts_active,
            moe_renormalize: true,
            routed_scaling_factor: 1.0,
            situ_beta: 4.0,
            situ_linear_beta: 25.0,
            rms_norm_eps: model_cfg.rms_norm_eps,
        },
    };
    let engine = KimiEngine {
        weights,
        cfg: decoder_cfg,
        mla_cfg: hybrid.mla.clone(),
        kda_cfg: hybrid.kda.clone(),
    };

    Ok(KimiLoaded {
        engine,
        tokenizer,
        stop_tokens,
        chat_template,
    })
}

fn build_synthetic_decoder(preset: &str) -> anyhow::Result<Decoder> {
    let base_cfg: ModelConfig = match preset {
        "glm-5.2" => glm_5_2(),
        "deepseek-v4-pro" => deepseek_v4_pro(),
        "kimi-k3" => kimi_k3(),
        other => anyhow::bail!("unknown preset '{other}'"),
    };
    // Small synthetic dims: this fallback demonstrates the
    // request/response/decode plumbing when no real checkpoint is
    // configured; it does not produce meaningful completions.
    let mut cfg = base_cfg;
    cfg.hidden_dim = 32;
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 8;
    cfg.moe.hidden_dim = 32;
    cfg.moe.n_experts = cfg.moe.n_experts.min(16);
    cfg.moe.expert_ffn_dim = 16;

    Ok(Decoder::new_random_small(cfg, 2, 256))
}

/// `config.json`'s `architectures[0]` of the one directory with a loader
/// of its own.
const KIMI_K3_HF: &str = "KimiK3ForConditionalGeneration";

/// Loads one checkpoint by path, with no reference to the environment.
///
/// Split out of [`load`] for `/admin/models/load`: the admin surface
/// has already resolved an id to a path it discovered itself, so
/// re-reading `FRINK_MODEL_PATH` there would load the *startup* model
/// no matter which one the user picked. What a directory is follows
/// from its `config.json`, exactly as at startup -- see the module docs.
///
/// Blocking and CPU-bound (it mmaps, and for a Kimi checkpoint touches
/// every expert range). Callers on the Tokio runtime must put it on
/// `spawn_blocking`.
pub(crate) fn load_from_path(path: &str) -> anyhow::Result<Checkpoint> {
    let path = frink_models::hf_pull::resolve_model_path(path)?;
    // Kimi K3 has a loader of its own. Any other directory reads as a
    // GGUF, or is refused there by its architecture's name.
    let arch = frink_gguf::hf_dir_architecture(Path::new(&path));
    if arch.as_deref() == Some(KIMI_K3_HF) {
        crate::lora::refuse_env_for_engine("Kimi")?;
        load_real_kimi_checkpoint(&path).map(|k| Checkpoint::flags_only(LoadedModel::Kimi(k)))
    } else {
        load_gguf_file(&path)
    }
}

#[cfg(test)]
mod directory_tests {
    use super::*;

    /// A directory goes where its `config.json` says, and one no loader
    /// takes is refused by the architecture it names.
    #[test]
    fn a_directory_is_routed_by_the_architecture_it_names() {
        let dir = std::env::temp_dir().join(format!("frink_routed_dir_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let load = |config: Option<&str>| {
            let path = dir.join("config.json");
            let _ = std::fs::remove_file(&path);
            if let Some(arch) = config {
                std::fs::write(&path, format!(r#"{{"architectures": ["{arch}"]}}"#)).unwrap();
            }
            match load_from_path(dir.to_str().unwrap()) {
                Ok(_) => panic!("{config:?} loaded"),
                Err(e) => format!("{e:#}"),
            }
        };
        let other = load(Some("Gemma3ForCausalLM"));
        assert!(other.contains("Gemma3ForCausalLM"), "{other}");
        let none = load(None);
        assert!(none.contains("config.json"), "{none}");
        // Its own loader opens the index first, and there is none here.
        let k3 = load(Some(KIMI_K3_HF));
        assert!(!k3.contains(KIMI_K3_HF) && !k3.contains("convert"), "{k3}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
