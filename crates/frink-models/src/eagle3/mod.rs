//! EAGLE-3 drafts: llama.cpp's `eagle3` architecture
//! (`src/models/eagle3.cpp`), drafting under `--spec-type draft-eagle3`.
//!
//! # The graph
//!
//! An EAGLE-3 draft is one layer that reads the input of three target
//! layers (`t_layer_inp`, [`crate::decoder::TappedBatch::features`]):
//!
//! ```text
//! g_p     = fc([low | mid | high of token p])            (the encoder)
//! a       = [attn_norm(embedding of token p + 1) | attn_norm_2(g_p)]
//! x       = g_p + attention(a)                           (at position p)
//! h_{p+1} = x + ffn(ffn_norm(x))
//! logits  = head(output_norm(h_{p+1}))
//! ```
//!
//! So a token is read beside the row of the one before it, as an MTP head
//! reads it, and the same loop drives both ([`crate::stream_head`]). Two
//! things are this head's own. The pair stands at the position of its ROW,
//! one before its token's, so the first token of a sequence has none. And
//! `h` is taken before the output norm: a drafted token is read beside it
//! where a decoded one is read beside `g`.
//!
//! The options of the file: a norm over the three layers before `fc`
//! (`norm_before_fc`), the normed row in the residual
//! (`norm_before_residual`), a table and an output head of its own where it
//! does not take the target's, a reduced vocabulary with its map to the
//! target's (`d2t`), and Llama 3's rope factors.
//!
//! Refused by name: more than one layer, other than three target layers,
//! and the stream after the target's last one. llama.cpp reads that from
//! `t_h_nextn`, which is before the final norm in some graphs and after it
//! in others.
//!
//! Evidence: `tests/eagle3_graphs.rs`, against libllama.

mod forward;

pub use forward::{Eagle3Draft, Eagle3Head};

use crate::draft_shape::ShapeError;
use crate::stream_head::HeadDrafter;

/// `general.architecture` of an EAGLE-3 draft GGUF.
pub const EAGLE3_ARCH: &str = "eagle3";

/// One sequence's drafts from an [`Eagle3Draft`]. `T` is how the target is
/// held, as in [`crate::dflash::DFlashDrafter`].
pub type Eagle3Drafter<T> = HeadDrafter<Eagle3Head<T>>;

/// Why an EAGLE-3 draft cannot be loaded or paired with a target.
#[derive(Debug, thiserror::Error)]
pub enum Eagle3Error {
    #[error("not an EAGLE-3 draft: general.architecture is {0:?}, not \"eagle3\"")]
    NotEagle3(Option<String>),
    #[error("the EAGLE-3 draft is missing metadata key '{0}'")]
    MissingKey(String),
    #[error("this EAGLE-3 draft is {0}, which frink does not run")]
    Unsupported(String),
    #[error("the EAGLE-3 draft does not fit its target: {0}")]
    Mismatch(String),
    #[error(transparent)]
    Load(#[from] crate::loader::LoadError),
    #[error(transparent)]
    Taps(#[from] crate::decoder::LayerTapError),
}

impl From<ShapeError> for Eagle3Error {
    fn from(e: ShapeError) -> Self {
        match e {
            ShapeError::Missing(key) => Self::MissingKey(key),
            ShapeError::Unsupported(what) => Self::Unsupported(what),
        }
    }
}
