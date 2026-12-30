//! `llama-embed`: `src/models/llama-embed.cpp` at the pinned commit.
//!
//! `llama`'s hyper-parameters, tensors and layers (`models.h:175-182`)
//! as an embedding model. Its graph is `llama.cpp`'s `graph<true>`,
//! which differs in three places:
//!
//! - **No head** (`llama.cpp:236-244`): the answer is `t_embd`, the
//!   stream after `output_norm`. So it is not a [`super::ModelDef`]: it
//!   has no logits, and the generating loader refuses the name.
//! - **No cache** (`:113-115`): `build_attn_inp_no_cache` masks as
//!   `{arch}.attention.causal` says (`llama-model.cpp:1400`, causal
//!   without the key). The converter writes false for the bidirectional
//!   checkpoints it registers under this name (`conversion/llama.py`'s
//!   `LlamaBidirectionalModel`). K and V are cast to f16 for ggml's flash
//!   attention, as a cache of the default type holds them, whatever
//!   `-ctk` says.
//! - **Pooling**: `{arch}.pooling_type`, every row without the key
//!   (`llama-context.cpp:332-337`), by [`crate::pooling`].
//!
//! The weights load through `llama`'s own definition: the file is read
//! under that name ([`as_llama`]), so there is no second copy of a table
//! or of a loader.
//!
//! Evidence: `tests/llama_embed_graphs.rs`, against `t_embd` as
//! `tools/llama_logits.c --embed` pools it, and `llama_embed_metal.rs`.

use frink_core::kv_store::{KvDtype, KvTypes};
use frink_gguf::{GgufValue, ShardedGguf, TensorSource};

use crate::decoder::RowAttention;
use crate::encoder::{EncodeError, TextEncoder};
use crate::loader::LoadError;
use crate::pooling::PoolingType;
use crate::tokenizer::should_add_bos_token;
use crate::{Decoder, ModelConfig};

/// `general.architecture`.
pub const ARCH: &str = "llama-embed";

/// `llama`'s decoder, run over a whole text at once.
pub struct LlamaEmbed {
    decoder: Decoder,
    attention: RowAttention,
    pooling: PoolingType,
    n_ctx_train: usize,
    /// What the vocabulary puts before and after a text
    /// (`llama-vocab.cpp:4182-4219` for SentencePiece, the same for the
    /// others): its BOS, its EOS, each when its flag is on.
    bos: Option<u32>,
    eos: Option<u32>,
}

/// `file` under the name `llama`: the same tensors, and each
/// `llama-embed.*` key as the `llama.*` one. `attention.causal` stays
/// out, since it belongs to this graph and not to the generating one,
/// which refuses it.
fn as_llama(file: &ShardedGguf) -> Result<ShardedGguf, LoadError> {
    let llama = crate::capability::canonical_architecture(ARCH);
    let mut keys = vec![(
        "general.architecture".to_string(),
        GgufValue::String(llama.to_string()),
    )];
    for key in file.metadata_keys() {
        let own = key.strip_prefix(ARCH).and_then(|k| k.strip_prefix('.'));
        if let (Some(suffix), Some(value)) = (own, file.metadata(key)) {
            if suffix != "attention.causal" {
                keys.push((format!("{llama}.{suffix}"), value.clone()));
            }
        }
    }
    Ok(file.view(|name| vec![name.to_string()], &keys)?)
}

impl LlamaEmbed {
    pub(crate) fn load(file: &ShardedGguf) -> Result<Self, LoadError> {
        let refuse = |why: String| LoadError::UnsupportedFeature(ARCH.to_string(), why);
        let pooling = PoolingType::from_gguf(file, ARCH)
            .map_err(|e| refuse(e.to_string()))?
            .unwrap_or(PoolingType::None);
        if pooling == PoolingType::Rank {
            return Err(refuse(
                "pooling type RANK: a classification head over llama's layers, which no \
                 converter writes for it"
                    .to_string(),
            ));
        }
        let llama = as_llama(file)?;
        let mut config = ModelConfig::from_gguf(&llama)?;
        config.kv_types = KvTypes::same(KvDtype::F16);
        let n_ctx_train = file
            .metadata_u64(&format!("{ARCH}.context_length"))
            .ok_or_else(|| LoadError::MissingHparam(format!("{ARCH}.context_length")))?
            as usize;
        config.apply_runtime_context(n_ctx_train);
        let causal = file.metadata_bool(&format!("{ARCH}.attention.causal"));
        let id = |key: &str| file.metadata_u64(key).map(|v| v as u32);
        // `llama-vocab.cpp:3138-3142`: Unigram ends a text with EOS
        // unless told not to, and nothing else does.
        let unigram = file.metadata_str("tokenizer.ggml.model") == Some("t5");
        let add_eos = file
            .metadata_bool("tokenizer.ggml.add_eos_token")
            .unwrap_or(unigram);
        Ok(Self {
            decoder: Decoder::from_open_gguf(&llama, config, None)?,
            attention: if causal.unwrap_or(true) {
                RowAttention::Causal
            } else {
                RowAttention::NonCausal
            },
            pooling,
            n_ctx_train,
            bos: id("tokenizer.ggml.bos_token_id").filter(|_| should_add_bos_token(file)),
            eos: id("tokenizer.ggml.eos_token_id").filter(|_| add_eos),
        })
    }
}

impl TextEncoder for LlamaEmbed {
    fn n_embd(&self) -> usize {
        self.decoder.config.hidden_dim
    }

    fn n_ctx_train(&self) -> usize {
        self.n_ctx_train
    }

    fn pooling_type(&self) -> PoolingType {
        self.pooling
    }

    fn wrap_special(&self, pieces: &[u32]) -> Vec<u32> {
        let text = pieces.iter().copied();
        self.bos.into_iter().chain(text).chain(self.eos).collect()
    }

    fn encode_on_worker(
        &self,
        tokens: &[u32],
        segments: Option<&[u32]>,
    ) -> Result<Vec<f32>, EncodeError> {
        if tokens.is_empty() {
            return Err(EncodeError::EmptySequence);
        }
        if tokens.len() > self.n_ctx_train {
            return Err(EncodeError::PastContext {
                got: tokens.len(),
                max: self.n_ctx_train,
            });
        }
        // There is one segment: the graph has no token-type table.
        if let Some(pos) = segments.and_then(|s| s.iter().position(|&id| id != 0)) {
            return Err(EncodeError::SegmentOutOfRange {
                id: segments.map_or(0, |s| s[pos]),
                pos,
                n_segments: self.n_segments(),
            });
        }
        let vocab_size = self.decoder.config.vocab_size;
        if let Some(&id) = tokens.iter().find(|&&t| t as usize >= vocab_size) {
            return Err(EncodeError::TokenOutOfRange { id, vocab_size });
        }
        let ids: Vec<usize> = tokens.iter().map(|&t| t as usize).collect();
        self.decoder
            .hidden_rows(&ids, self.attention)
            .map(|rows| rows.concat())
            .map_err(EncodeError::Decoder)
    }
}
