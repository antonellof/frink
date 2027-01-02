//! `dream`: `src/models/dream.cpp` at the pinned commit, a text model that
//! fills in masks (`crate::diffusion`).
//!
//! Qwen2's hyper-parameters, layers and half-split RoPE (`:54`, "copied from
//! qwen2"), and two differences:
//!
//! - **No causal mask and no cache** (`:15`, `:68`): every token sees the
//!   whole text, whatever `dream.attention.causal` says.
//! - **No output bias**: the loader takes `output.bias` (`:26`) and the
//!   graph never adds it (`:129`), where Qwen2's does.
//!
//! The file is read under `qwen2` ([`renamed`]).

use frink_gguf::ShardedGguf;

use crate::decoder_encoder::renamed;
use crate::diffusion::DiffusionModel;
use crate::loader::LoadError;
use crate::ModelConfig;

/// `general.architecture`.
pub const ARCH: &str = "dream";

pub(crate) fn load(file: &ShardedGguf) -> Result<DiffusionModel, LoadError> {
    let view = renamed(file, ARCH, "qwen2", |suffix, value| {
        (suffix != "attention.causal").then(|| value.clone())
    })?;
    let view = DiffusionModel::without(&view, |name| name == "output.bias")?;
    let config = ModelConfig::from_gguf(&view)?;
    // `:38` makes `attn_output` a square matrix.
    let heads = config.n_heads * config.head_dim;
    if heads != config.hidden_dim {
        return Err(LoadError::UnsupportedFeature(
            ARCH.into(),
            format!(
                "its heads are {heads} wide together, and dream.cpp:38 wants the model's width {}",
                config.hidden_dim
            ),
        ));
    }
    DiffusionModel::load(file, ARCH, &view, config)
}
