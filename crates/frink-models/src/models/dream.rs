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
    DiffusionModel::heads_fill_the_width(ARCH, "dream.cpp:38", &config)?;
    DiffusionModel::load(file, ARCH, &view, config)
}
