//! `llada`: `src/models/llada.cpp` at the pinned commit, a text model that
//! fills in masks (`crate::diffusion`).
//!
//! Llama's hyper-parameters, layers and RoPE over pairs of neighbours, its
//! heads as wide as the file says (`:39-41`), and two differences:
//!
//! - **No causal mask and no cache** (`:16`, `:90`): every token sees the
//!   whole text, whatever `llada.attention.causal` says.
//! - **Tensors that are loaded and not read** ([`unread`]): the biases of
//!   `attn_output` and the FFN (`:42`, `:54-58`), for which the graph passes
//!   NULL (`:115`, `:130-132`), and `rope_freqs` (`:46`), which
//!   `get_rope_params` drops (`:62-68`). Llama's graph reads all of them.
//!
//! The file is read under `llama` ([`renamed`]).

use frink_gguf::ShardedGguf;

use crate::decoder_encoder::renamed;
use crate::diffusion::DiffusionModel;
use crate::loader::LoadError;
use crate::ModelConfig;

/// `general.architecture`.
pub const ARCH: &str = "llada";

fn unread(name: &str) -> bool {
    const BIASES: [&str; 4] = [
        "attn_output.bias",
        "ffn_gate.bias",
        "ffn_down.bias",
        "ffn_up.bias",
    ];
    let of_a_layer = name
        .strip_prefix("blk.")
        .and_then(|rest| rest.split_once('.'));
    name == "rope_freqs.weight" || of_a_layer.is_some_and(|(_, tensor)| BIASES.contains(&tensor))
}

pub(crate) fn load(file: &ShardedGguf) -> Result<DiffusionModel, LoadError> {
    let view = renamed(file, ARCH, "llama", |suffix, value| {
        (suffix != "attention.causal").then(|| value.clone())
    })?;
    let view = DiffusionModel::without(&view, unread)?;
    let config = ModelConfig::from_gguf(&view)?;
    DiffusionModel::load(file, ARCH, &view, config)
}
