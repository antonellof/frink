//! The checkpoints of the engines that share no more than
//! [`load_engine_checkpoint`]: each one's loader, its name, and the run's
//! settings it takes.

use super::{load_engine_checkpoint, EngineLoaded};
use frink_gguf::ShardedGguf;
use frink_models::{
    load_glm5_next_engine_from_path, load_metis16_engine_from_path,
    load_nemochonk_engine_from_path, load_qwen4exp_engine_from_path, load_rwkv_engine_from_path,
    load_zaya1_engine_from_path, Glm5NextEngine, Metis16Engine, NemochonkEngine, Qwen4expEngine,
    RwkvEngine, ServedEngine, Zaya1Engine,
};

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

/// RWKV, on the host or, RWKV-7, whole on Metal. It has no K and V; the cache types are
/// held to what an engine takes.
pub(crate) fn load_rwkv_checkpoint(
    path: &str,
    file: &ShardedGguf,
) -> anyhow::Result<EngineLoaded<RwkvEngine>> {
    frink_models::engine_kv_dtype("RWKV", crate::budget::server_host_kv_types()?)
        .map_err(anyhow::Error::msg)?;
    crate::budget::server_flash_attn()?;
    let loaded = load_engine_checkpoint(
        path,
        file,
        "RWKV",
        load_rwkv_engine_from_path,
        |s| match s {
            ServedEngine::Rwkv(e) => Some(*e),
            _ => None,
        },
    )?;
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
