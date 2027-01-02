//! `rnd1`: `src/models/rnd1.cpp` at the pinned commit, a text model that
//! fills in masks (`crate::diffusion`).
//!
//! "A Qwen3Moe AR model converted to diffusion model" (`:64`), and its
//! layers are that: Q and K normed head by head, half-split RoPE, and a
//! routed FFN whose chosen experts' weights are renormalised (`:138`). The
//! one difference is the mask, which is none, nor is there a cache (`:13`,
//! `:80`): every token sees the whole text, whatever
//! `rnd1.attention.causal` says.
//!
//! The file is read under `qwen3moe` ([`renamed`]).

use frink_gguf::ShardedGguf;

use crate::decoder_encoder::renamed;
use crate::diffusion::DiffusionModel;
use crate::loader::LoadError;
use crate::ModelConfig;

/// `general.architecture`.
pub const ARCH: &str = "rnd1";

pub(crate) fn load(file: &ShardedGguf) -> Result<DiffusionModel, LoadError> {
    DiffusionModel::has_experts(ARCH, file)?;
    let view = renamed(file, ARCH, "qwen3moe", |suffix, value| {
        (suffix != "attention.causal").then(|| value.clone())
    })?;
    let config = ModelConfig::from_gguf(&view)?;
    DiffusionModel::norms_each_head(ARCH, file, &config)?;
    DiffusionModel::load(file, ARCH, &view, config)
}
