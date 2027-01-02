//! `llada-moe`: `src/models/llada-moe.cpp` at the pinned commit, a text
//! model that fills in masks (`crate::diffusion`).
//!
//! OLMoE's layers: RMS norms, half-split RoPE, Q and K normed before it, and
//! a routed FFN whose chosen experts' weights are not renormalised (`:124`),
//! without a dense or a shared part. The differences:
//!
//! - **No causal mask and no cache** (`:8`, `:68`): every token sees the
//!   whole text, whatever `llada-moe.attention.causal` says.
//! - **Q and K are normed head by head** (`:35-36`), where OLMoE's norms are
//!   as wide as all heads together. A norm's length says which it is.
//!
//! `expert_weights_norm` and `expert_weights_scale` are not read, here or
//! there. The file is read under `olmoe` ([`renamed`]).

use frink_gguf::ShardedGguf;

use crate::decoder_encoder::renamed;
use crate::diffusion::DiffusionModel;
use crate::loader::LoadError;
use crate::ModelConfig;

/// `general.architecture`.
pub const ARCH: &str = "llada-moe";

pub(crate) fn load(file: &ShardedGguf) -> Result<DiffusionModel, LoadError> {
    DiffusionModel::has_experts(ARCH, file)?;
    let view = renamed(file, ARCH, "olmoe", |suffix, value| {
        (suffix != "attention.causal").then(|| value.clone())
    })?;
    let config = ModelConfig::from_gguf(&view)?;
    DiffusionModel::heads_fill_the_width(ARCH, "llada-moe.cpp:34", &config)?;
    DiffusionModel::norms_each_head(ARCH, file, &config)?;
    DiffusionModel::load(file, ARCH, &view, config)
}
