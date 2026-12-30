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
//!   `LlamaBidirectionalModel`). Flash attention casts K and V to f16, as
//!   the decoder reads the text's own rows (`KvTypes::attention`).
//! - **Pooling**: `{arch}.pooling_type`, by [`crate::pooling`].
//!
//! The file is read under `llama` ([`renamed`]).
//!
//! Evidence: `tests/llama_embed_graphs.rs`, against `t_embd` as
//! `tools/llama_logits.c --embed` pools it, and `llama_embed_metal.rs`.

use frink_gguf::{ShardedGguf, TensorSource};

use crate::decoder::RowAttention;
use crate::decoder_encoder::{renamed, DecoderEncoder};
use crate::loader::LoadError;
use crate::ModelConfig;

/// `general.architecture`.
pub const ARCH: &str = "llama-embed";

pub(crate) fn load(file: &ShardedGguf) -> Result<DecoderEncoder, LoadError> {
    // `attention.causal` belongs to this graph and not to the generating
    // one, which refuses it.
    let llama = crate::capability::canonical_architecture(ARCH);
    let view = renamed(file, ARCH, llama, |suffix, value| {
        (suffix != "attention.causal").then(|| value.clone())
    })?;
    let config = ModelConfig::from_gguf(&view)?;
    let attention = match file.metadata_bool(&format!("{ARCH}.attention.causal")) {
        Some(false) => RowAttention::NonCausal,
        _ => RowAttention::Causal,
    };
    DecoderEncoder::load(file, ARCH, &view, config, attention, Vec::new())
}
