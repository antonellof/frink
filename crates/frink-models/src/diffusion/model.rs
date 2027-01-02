//! A model the loop runs on: a decoder whose every token sees the whole
//! text, and what its file says about masks.

use std::path::Path;

use frink_gguf::{GgufValue, ShardedGguf};

use crate::decoder::RowAttention;
use crate::loader::LoadError;
use crate::models::{dream, llada, llada_moe, rnd1};
use crate::{Decoder, ModelConfig};

/// Whether `frink diffusion` runs this architecture, and nothing else does:
/// llama.cpp's `llama_model_is_diffusion`.
pub fn is_diffusion_arch(arch: &str) -> bool {
    loader(arch).is_some()
}

type Load = fn(&ShardedGguf) -> Result<DiffusionModel, LoadError>;

fn loader(arch: &str) -> Option<Load> {
    match arch {
        dream::ARCH => Some(dream::load),
        llada::ARCH => Some(llada::load),
        llada_moe::ARCH => Some(llada_moe::load),
        rnd1::ARCH => Some(rnd1::load),
        _ => None,
    }
}

pub struct DiffusionModel {
    decoder: Decoder,
    mask: usize,
    context_length: usize,
    shift_logits: bool,
}

impl DiffusionModel {
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self, LoadError> {
        Self::from_gguf(&ShardedGguf::open(path)?)
    }

    pub fn from_gguf(file: &ShardedGguf) -> Result<Self, LoadError> {
        let arch = file.metadata_str("general.architecture").unwrap_or("");
        let Some(load) = loader(arch) else {
            return Err(LoadError::UnsupportedFeature(
                arch.to_string(),
                "not a masked-diffusion text model Frink runs (dream, llada, llada-moe, rnd1)"
                    .into(),
            ));
        };
        load(file)
    }

    /// `view` less the tensors llama.cpp loads for this graph and never
    /// reads, which the generating graph of the same layers does.
    pub(crate) fn without(
        view: &ShardedGguf,
        unread: impl Fn(&str) -> bool,
    ) -> Result<ShardedGguf, LoadError> {
        let names = |name: &str| match unread(name) {
            true => vec![],
            false => vec![name.to_string()],
        };
        Ok(view.view(names, &[])?)
    }

    /// Refuses heads that are not as wide together as the model, where
    /// llama.cpp (`line`) makes `attn_output` a square matrix.
    pub(crate) fn heads_fill_the_width(
        arch: &str,
        line: &str,
        config: &ModelConfig,
    ) -> Result<(), LoadError> {
        let heads = config.n_heads * config.head_dim;
        if heads == config.hidden_dim {
            return Ok(());
        }
        Err(LoadError::UnsupportedFeature(
            arch.into(),
            format!(
                "its heads are {heads} wide together, and {line} wants the model's width {}",
                config.hidden_dim
            ),
        ))
    }

    /// Refuses a file without experts or without any that are chosen.
    pub(crate) fn has_experts(arch: &str, file: &ShardedGguf) -> Result<(), LoadError> {
        for key in ["expert_count", "expert_used_count"] {
            let key = format!("{arch}.{key}");
            if file.metadata(&key).is_none_or(|n| n.as_u64() == Some(0)) {
                return Err(LoadError::UnsupportedFeature(
                    arch.to_string(),
                    format!("{key} is 0 or absent, and llama.cpp stops there"),
                ));
            }
        }
        Ok(())
    }

    /// Refuses a layer whose Q or K has no norm one head wide. llama.cpp
    /// requires both; the generating graphs of these layers also run
    /// without, or with one norm for all heads.
    pub(crate) fn norms_each_head(
        arch: &str,
        file: &ShardedGguf,
        config: &ModelConfig,
    ) -> Result<(), LoadError> {
        let names = (0..config.n_layers)
            .flat_map(|l| ["q", "k"].map(|x| format!("blk.{l}.attn_{x}_norm.weight")));
        for name in names {
            let shape = file.find_tensor(&name).map(|t| t.shape.as_slice());
            if shape != Some(&[config.head_dim as u64]) {
                return Err(LoadError::UnsupportedFeature(
                    arch.to_string(),
                    format!(
                        "{name} has the shape {shape:?}, and llama.cpp wants one head's width {}",
                        config.head_dim
                    ),
                ));
            }
        }
        Ok(())
    }

    /// `file`'s `arch` through `view`, the same file under the generating
    /// architecture's name.
    pub(crate) fn load(
        file: &ShardedGguf,
        arch: &str,
        view: &ShardedGguf,
        config: ModelConfig,
    ) -> Result<Self, LoadError> {
        let refuse = |why: String| LoadError::UnsupportedFeature(arch.to_string(), why);
        // Both graphs assert it (`n_embd_head == n_rot`).
        let rotary = file.metadata_u64(&format!("{arch}.rope.dimension_count"));
        if rotary.is_some_and(|n| n as usize != config.head_dim) {
            return Err(refuse(format!(
                "its RoPE turns {} of a head's {} values, and llama.cpp aborts on less than all",
                rotary.unwrap_or(0),
                config.head_dim
            )));
        }
        let context_length = file
            .metadata_u64(&format!("{arch}.context_length"))
            .ok_or_else(|| LoadError::MissingHparam(format!("{arch}.context_length")))?;
        let vocab = config.vocab_size;
        let mask = file
            .metadata_u64("tokenizer.ggml.mask_token_id")
            .map(|id| id as usize)
            .filter(|&id| id < vocab)
            .ok_or_else(|| {
                refuse(
                    "no tokenizer.ggml.mask_token_id of its vocabulary: nothing to fill in".into(),
                )
            })?;
        Ok(Self {
            decoder: Decoder::from_open_gguf(view, config, None)?,
            mask,
            context_length: context_length as usize,
            // `diffusion-cli.cpp` compares the key's text with "true".
            shift_logits: match file.metadata("diffusion.shift_logits") {
                None => true,
                Some(GgufValue::Bool(shift)) => *shift,
                Some(GgufValue::String(text)) => text == "true",
                Some(_) => false,
            },
        })
    }

    pub fn mask(&self) -> usize {
        self.mask
    }

    /// Whether a position's logits are the row before it.
    pub fn shift_logits(&self) -> bool {
        self.shift_logits
    }

    pub fn vocab_size(&self) -> usize {
        self.decoder.config.vocab_size
    }

    /// What the file says it was trained with.
    pub fn context_length(&self) -> usize {
        self.context_length
    }

    /// The logits of every position of a text, each token seeing all of it,
    /// end to end in `out`, which keeps its allocation.
    /// On the CPU, whatever the build and the process's switches: no GPU's
    /// rows are held to llama.cpp's yet.
    pub fn logits(&self, tokens: &[usize], out: &mut Vec<f32>) -> Result<(), String> {
        let vocab = self.vocab_size();
        if let Some(id) = tokens.iter().find(|&&id| id >= vocab) {
            return Err(format!("token {id} is outside the vocabulary of {vocab}"));
        }
        let _host = frink_core::weight_matrix::HostScope::new();
        self.decoder
            .logit_rows(tokens, RowAttention::NonCausal, out)
    }

    /// [`Self::logits`] by one product of the head over the whole text.
    #[cfg(test)]
    pub(super) fn whole_logits(&self, tokens: &[usize]) -> Vec<f32> {
        let _host = frink_core::weight_matrix::HostScope::new();
        let rows = self.decoder.hidden_rows(tokens, RowAttention::NonCausal);
        let rows = rows.expect("a pass").concat();
        self.decoder.output_head.apply_batch(&rows, tokens.len())
    }
}
