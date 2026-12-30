//! A generating decoder's layers as a [`TextEncoder`]: what the embedding
//! architectures over [`Decoder`] share (`crate::models::llama_embed`,
//! `crate::models::gemma_embedding`).
//!
//! Such an architecture has the hyper-parameters, tensors and layers of a
//! generating one and no head. Its file is read under that one's name
//! ([`renamed`]), so there is no second copy of a table or of a loader,
//! and what is left of the architecture is its mask, its pooling and what
//! follows the pooling.

use frink_gguf::{GgufValue, ShardedGguf, TensorSource};

use crate::decoder::RowAttention;
use crate::encoder::{EncodeError, TextEncoder};
use crate::loader::LoadError;
use crate::pooling::PoolingType;
use crate::tokenizer::should_add_bos_token;
use crate::{Decoder, ModelConfig};
use frink_core::weight_matrix::WeightMatrix;

/// `file` under the architecture name `to`: the same tensors, and each
/// `{from}.*` key as the `{to}.*` one with the value `edit` gives it
/// (`None` leaves the key out).
pub(crate) fn renamed(
    file: &ShardedGguf,
    from: &str,
    to: &str,
    edit: impl Fn(&str, &GgufValue) -> Option<GgufValue>,
) -> Result<ShardedGguf, LoadError> {
    let mut keys = vec![(
        "general.architecture".to_string(),
        GgufValue::String(to.to_string()),
    )];
    for key in file.metadata_keys() {
        let own = key.strip_prefix(from).and_then(|k| k.strip_prefix('.'));
        if let (Some(suffix), Some(value)) = (own, file.metadata(key)) {
            if let Some(value) = edit(suffix, value) {
                keys.push((format!("{to}.{suffix}"), value));
            }
        }
    }
    Ok(file.view(|name| vec![name.to_string()], &keys)?)
}

/// `{arch}.pooling_type`, every row without the key
/// (`llama-context.cpp:332-337`). RANK is refused: it is a classification
/// head, which no converter writes for these.
pub(crate) fn read_pooling(file: &ShardedGguf, arch: &str) -> Result<PoolingType, LoadError> {
    let refuse = |why: String| LoadError::UnsupportedFeature(arch.to_string(), why);
    let pooling = PoolingType::from_gguf(file, arch)
        .map_err(|e| refuse(e.to_string()))?
        .unwrap_or(PoolingType::None);
    if pooling == PoolingType::Rank {
        return Err(refuse(
            "pooling type RANK: a classification head, which no converter writes for this \
             architecture"
                .to_string(),
        ));
    }
    Ok(pooling)
}

/// What a text has to be to run, and what goes around it.
pub(crate) struct TextInput {
    n_ctx_train: usize,
    vocab_size: usize,
    /// What the vocabulary puts before and after a text
    /// (`llama-vocab.cpp:4182-4219` for SentencePiece, the same for the
    /// others): its BOS, its EOS, each when its flag is on.
    bos: Option<u32>,
    eos: Option<u32>,
}

impl TextInput {
    pub(crate) fn read(
        file: &ShardedGguf,
        arch: &str,
        vocab_size: usize,
    ) -> Result<Self, LoadError> {
        let key = format!("{arch}.context_length");
        let n_ctx_train = file
            .metadata_u64(&key)
            .ok_or(LoadError::MissingHparam(key))? as usize;
        let id = |key: &str| file.metadata_u64(key).map(|v| v as u32);
        // `llama-vocab.cpp:3138-3142`: Unigram ends a text with EOS
        // unless told not to, and nothing else does.
        let unigram = file.metadata_str("tokenizer.ggml.model") == Some("t5");
        let add_eos = file
            .metadata_bool("tokenizer.ggml.add_eos_token")
            .unwrap_or(unigram);
        Ok(Self {
            n_ctx_train,
            vocab_size,
            bos: id("tokenizer.ggml.bos_token_id").filter(|_| should_add_bos_token(file)),
            eos: id("tokenizer.ggml.eos_token_id").filter(|_| add_eos),
        })
    }

    pub(crate) fn n_ctx_train(&self) -> usize {
        self.n_ctx_train
    }

    pub(crate) fn wrap(&self, pieces: &[u32]) -> Vec<u32> {
        let text = pieces.iter().copied();
        self.bos.into_iter().chain(text).chain(self.eos).collect()
    }

    /// `tokens` as the indices a decoder takes, or why they do not run.
    pub(crate) fn check(
        &self,
        tokens: &[u32],
        segments: Option<&[u32]>,
    ) -> Result<Vec<usize>, EncodeError> {
        if tokens.is_empty() {
            return Err(EncodeError::EmptySequence);
        }
        if tokens.len() > self.n_ctx_train {
            return Err(EncodeError::PastContext {
                got: tokens.len(),
                max: self.n_ctx_train,
            });
        }
        // There is one segment: these graphs have no token-type table.
        if let Some((pos, &id)) = segments
            .into_iter()
            .flatten()
            .enumerate()
            .find(|(_, &id)| id != 0)
        {
            return Err(EncodeError::SegmentOutOfRange {
                id,
                pos,
                n_segments: 1,
            });
        }
        let vocab_size = self.vocab_size;
        if let Some(&id) = tokens.iter().find(|&&t| t as usize >= vocab_size) {
            return Err(EncodeError::TokenOutOfRange { id, vocab_size });
        }
        Ok(tokens.iter().map(|&t| t as usize).collect())
    }
}

/// A decoder run over a whole text at once.
pub(crate) struct DecoderEncoder {
    decoder: Decoder,
    attention: RowAttention,
    pooling: PoolingType,
    input: TextInput,
    /// What each pooled row is multiplied by, in order
    /// (`build_dense_out`, `llama-graph.cpp:4917-4944`).
    dense: Vec<WeightMatrix>,
}

impl DecoderEncoder {
    /// `file`'s `arch` through `view`, the same file under the generating
    /// architecture's name. `dense` was read from `view`, whose every
    /// tensor has to be read by someone.
    pub(crate) fn load(
        file: &ShardedGguf,
        arch: &str,
        view: &ShardedGguf,
        mut config: ModelConfig,
        attention: RowAttention,
        dense: Vec<WeightMatrix>,
    ) -> Result<Self, LoadError> {
        let input = TextInput::read(file, arch, config.vocab_size)?;
        config.apply_runtime_context(input.n_ctx_train);
        Ok(Self {
            decoder: Decoder::from_open_gguf(view, config, None)?,
            attention,
            pooling: read_pooling(file, arch)?,
            input,
            dense,
        })
    }
}

impl TextEncoder for DecoderEncoder {
    fn n_embd(&self) -> usize {
        self.decoder.config.hidden_dim
    }

    fn n_ctx_train(&self) -> usize {
        self.input.n_ctx_train
    }

    fn pooling_type(&self) -> PoolingType {
        self.pooling
    }

    fn wrap_special(&self, pieces: &[u32]) -> Vec<u32> {
        self.input.wrap(pieces)
    }

    fn after_pooling(&self, pooled: Vec<f32>) -> Vec<f32> {
        self.dense.iter().fold(pooled, |x, w| w.apply_rows(&x))
    }

    fn encode_on_worker(
        &self,
        tokens: &[u32],
        segments: Option<&[u32]>,
    ) -> Result<Vec<f32>, EncodeError> {
        let ids = self.input.check(tokens, segments)?;
        self.decoder
            .hidden_rows(&ids, self.attention)
            .map(|rows| rows.concat())
            .map_err(EncodeError::Decoder)
    }
}
