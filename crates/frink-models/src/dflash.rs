//! DFlash, DFlash2 and DSpark block-diffusion drafts: llama.cpp's `dflash`
//! architecture (`src/models/dflash.cpp`) and the drafting loop around
//! it (`common/speculative.cpp`, `common_speculative_impl_draft_dflash`).
//!
//! A DFlash draft is not a language model. It is a small stack that
//! reads the TARGET's residual stream at a few layers
//! ([`crate::decoder::TappedBatch::features`]), projects every
//! committed position of it into its own KV cache ("injection"), and
//! then predicts a whole block in one non-causal pass over
//! `[anchor, mask, mask, ...]`. The target verifies the block like any
//! other draft, so the tokens the user sees are the target's.
//!
//! DFlash2 adds two things (llama.cpp#27342): a two-tap grouped dynamic
//! convolution around each sublayer ([`forward::conv`]) and a candidate
//! selector that walks one coherent path through the top-k candidates
//! of each block position ([`selector`]).
//!
//! DSpark (`src/models/dspark.cpp`) reads the same block with a Markov
//! head, which biases each position by the token drafted before it, and
//! an optional confidence head ([`markov`]). Its block may draft from the
//! anchor's own row, and its masks may have an embedding each.
//!
//! What refuses by name rather than runs: DSpark on a DeepSeek-V4 or
//! Mistral Large 4 backbone or with a recurrent Markov head, LiLiCorr
//! heads, M-RoPE targets, drafts that read the target's attention input,
//! attention sinks, per-layer output scales, rope frequency factors,
//! per-layer context mixes and the `swigluoai` activation. Each is a
//! different graph in llama.cpp, and none has a fixture.

mod config;
mod drafter;
mod forward;
mod markov;
mod selector;

pub use config::{DFlashConfig, DFlashError, DFlashHead};
pub use drafter::DFlashDrafter;
pub use forward::DFlashDraft;

/// `general.architecture` of a DFlash draft GGUF.
pub const DFLASH_ARCH: &str = "dflash";

/// Whether the GGUF at `file` is a DFlash draft, which is how llama.cpp
/// picks `--spec-type draft-dflash` when none is given
/// (`common_speculative_types_from_model`).
pub fn is_dflash_draft(file: &impl frink_gguf::TensorSource) -> bool {
    file.metadata_str("general.architecture") == Some(DFLASH_ARCH)
}
