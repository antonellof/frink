//! `t5encoder`: `src/models/t5encoder.cpp` at the pin, T5's encoder as an
//! embedding model. Its graph is `t5.cpp`'s `graph<true>`
//! (`models.h`, `llama_model_t5encoder::graph`), so the layers and their
//! loader are [`super::t5`]'s.
//!
//! **A token does not see the ones after it, unless the file says so.**
//! llama.cpp gives every architecture without a KV-cache rule of its own a
//! cache, this one too, so `llama_decode` does not hand the text over to
//! `llama_encode` (`llama-context.cpp:2683`), and the mask is
//! `t5encoder.attention.causal`'s, which is causal without the key
//! (`llama-hparams.h:289`). llama-server and llama-embedding both call
//! `llama_decode`, and the converter does not write the key. So this is
//! their answer for a converted file, and not the original model's; with the
//! key set to false it is the original's.
//!
//! The vector is pooled as `t5encoder.pooling_type` says, every row
//! without the key, which the converter does not write.
//!
//! Evidence: `tests/t5_graphs.rs`, against `tools/llama_logits.c --embed`.

use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::{ShardedGguf, TensorSource};

use super::t5::load::{load_encoder, load_output, load_token_embd, read_hparams};
use super::t5::{embed, EncoderContext, T5Encoder, T5Hparams};
use crate::encoder::{EncodeError, TextEncoder};
use crate::loader::required::refuse;
use crate::loader::{assert_every_tensor_consumed, LoadError};
use crate::pooling::PoolingType;
use crate::text_specials::TextSpecials;

/// `general.architecture`.
pub const ARCH: &str = "t5encoder";

pub struct T5TextEncoder {
    hp: T5Hparams,
    tok_embd: WeightMatrix,
    encoder: T5Encoder,
    specials: TextSpecials,
    pooling: PoolingType,
    causal: bool,
}

impl T5TextEncoder {
    pub(crate) fn load(file: &ShardedGguf) -> Result<Self, LoadError> {
        let pooling = PoolingType::from_gguf(file, ARCH)
            .map_err(|e| refuse(ARCH, e.to_string()))?
            .unwrap_or(PoolingType::None);
        if pooling == PoolingType::Rank {
            return Err(refuse(
                ARCH,
                "pooling type RANK: a classification head, which t5encoder.cpp creates no \
                 tensors for",
            ));
        }
        let hp = read_hparams(file, ARCH)?;
        // Created and never used upstream (`t5encoder.cpp:19`).
        load_output(file, &hp)?;
        let encoder = Self {
            tok_embd: load_token_embd(file, &hp)?,
            encoder: load_encoder(file, &hp)?,
            specials: TextSpecials::from_gguf(file),
            pooling,
            causal: file
                .metadata_bool(&format!("{ARCH}.attention.causal"))
                .unwrap_or(true),
            hp,
        };
        assert_every_tensor_consumed(file)?;
        Ok(encoder)
    }
}

impl TextEncoder for T5TextEncoder {
    fn n_embd(&self) -> usize {
        self.hp.n_embd
    }

    fn n_ctx_train(&self) -> usize {
        self.hp.n_ctx_train
    }

    fn pooling_type(&self) -> PoolingType {
        self.pooling
    }

    fn wrap_special(&self, pieces: &[u32]) -> Vec<u32> {
        self.specials.text(pieces)
    }

    fn encode_on_worker(
        &self,
        tokens: &[u32],
        segments: Option<&[u32]>,
    ) -> Result<Vec<f32>, EncodeError> {
        crate::encoder::check_text(tokens, segments, self.hp.n_ctx_train, self.hp.n_vocab)?;
        let x = embed(&self.tok_embd, tokens.iter().map(|&t| t as usize));
        let ctx = EncoderContext {
            causal: self.causal,
            // `-fa off` is refused for every embedding model.
            flash: true,
        };
        Ok(self.encoder.forward(&self.hp, x, tokens.len(), ctx))
    }
}
