//! The MTP block as a drafter (`graph_mtp`, `qwen4exp.cpp:669-770`).
//!
//! One full-attention layer of the trunk's kind between another input and
//! an output reduction of its own:
//!
//! ```text
//! x_s    = eh_proj([enorm(embedding of token p) | hnorm(h of p - 1)_s])
//! h_p    = layer(x)                      every stream s
//! logits = output(hc_head(h_p))
//! ```
//!
//! `h` is every residual stream together, the target's after its last
//! layer ([`STREAMS_TAP`]) or the block's own for a token it drafted. It is
//! not normed on the way: `hnorm` is one RMS over all of them. The other
//! families' heads read one row after the final norm and load as a
//! one-layer [`crate::Decoder`] ([`crate::mtp`]); this one loads as a
//! one-layer Qwen4 engine and runs the same walk. The block never reads the
//! n-gram table.
//!
//! The drafting loop is [`crate::stream_head`]'s, with one head
//! (`common_speculative_impl_draft_mtp`).

use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;

use frink_core::weight_matrix::HostScope;
use frink_gguf::ShardedGguf;

use super::graph::{self, Input, Rows, Want};
use super::{load, Qwen4expEngine, Qwen4expState, QWEN4EXP_ARCH, STREAMS_TAP};
use crate::engine::Engine;
use crate::loader::LoadError;
use crate::models::deepseek4::graph::N_UBATCH;
use crate::mtp::MtpError;
use crate::ngram_draft::choice::{DraftFile, DraftModelType, SpecChoice};
use crate::stream_head::{HeadDrafter, StreamHead};

/// One sequence's drafts from a [`Qwen4expHead`].
pub type Qwen4expDrafter = HeadDrafter<Arc<Qwen4expHead>>;

/// A file's MTP block, loaded once and shared by every drafter.
pub struct Qwen4expHead(Qwen4expEngine);

impl Qwen4expHead {
    /// Loads the block of the file at `path`: the one `target` was read
    /// from, or one that holds the block alone. It runs where the target
    /// does, with its cache types.
    pub fn load(path: impl AsRef<Path>, target: &Qwen4expEngine) -> Result<Self, MtpError> {
        let file = ShardedGguf::open(path).map_err(LoadError::from)?;
        let arch = file.metadata_str("general.architecture").unwrap_or("");
        if arch != QWEN4EXP_ARCH {
            return Err(MtpError::Family(arch.into(), QWEN4EXP_ARCH.into()));
        }
        let header = load::read_hparams(&file)?;
        match header.trunk.n_mtp_blocks {
            0 => return Err(MtpError::NoBlock(QWEN4EXP_ARCH.into())),
            1 => {}
            chained => return Err(MtpError::Chained(chained)),
        }
        let mut engine = load::load_mtp_block(&file, header)?;
        engine.kv_dtype = target.kv_dtype;
        engine.flash_attn = target.flash_attn;
        let head = Self(engine);
        head.check_target(target)?;
        #[cfg(feature = "metal")]
        if super::metal::runs(target) {
            if let Some(why) = head.0.device_refusal() {
                let why = format!("the target runs on Metal, and the block cannot: {why}");
                return Err(MtpError::Rows(why));
            }
        }
        Ok(head)
    }

    /// The head that `choice` and `-md` name for the model at `model_path`,
    /// read once for both front ends. `None` where only n-grams draft.
    ///
    /// The other kinds of draft model are paired with the generic decoder:
    /// they read its layers or its configuration, which this engine does not
    /// have.
    pub fn chosen(
        choice: &SpecChoice,
        draft_path: Option<&str>,
        model_path: &str,
        target: &Qwen4expEngine,
    ) -> Result<Option<Self>, String> {
        let named = match draft_path {
            Some(path) => {
                let file = ShardedGguf::open(path).map_err(|e| format!("{path}: {e}"))?;
                Some(choice.model_type(path, DraftFile::of(&file))?)
            }
            None => choice.model,
        };
        let path = draft_path.unwrap_or(model_path);
        match named {
            None => Ok(None),
            Some(DraftModelType::Mtp) => Self::load(path, target)
                .map(Some)
                .map_err(|e| format!("{path}: {e}")),
            Some(other) => Err(format!(
                "{} is not implemented for the {QWEN4EXP_ARCH} engine, which drafts with an MTP \
                 head (--mtp, or -md FILE with one) and the ngram types; refusing rather than \
                 decoding without the draft",
                other.flag()
            )),
        }
    }

    /// Whether this head can read `target`'s streams and draft its tokens.
    pub fn check_target(&self, target: &Qwen4expEngine) -> Result<(), MtpError> {
        let (head, target) = (&self.0.hp, &target.hp);
        if (head.width(), head.n_vocab) == (target.width(), target.n_vocab) {
            return Ok(());
        }
        Err(MtpError::Mismatch {
            head: head.width(),
            head_vocab: head.n_vocab,
            target: target.width(),
            target_vocab: target.n_vocab,
        })
    }
}

impl StreamHead for Arc<Qwen4expHead> {
    type Kv = Qwen4expState;

    fn target_layers(&self) -> &[usize] {
        &[STREAMS_TAP]
    }

    fn width(&self) -> usize {
        self.0.hp.width()
    }

    fn new_kv(&self) -> Qwen4expState {
        self.0.new_state()
    }

    fn truncate(&self, kv: &mut Qwen4expState, len: usize) {
        kv.cut(&self.0, len);
    }

    fn target_rows<'a>(&self, features: &'a [Vec<f32>]) -> Cow<'a, [Vec<f32>]> {
        Cow::Borrowed(features)
    }

    fn forward<'a>(
        &self,
        tokens: &[usize],
        before: impl Iterator<Item = &'a [f32]>,
        start_pos: usize,
        kv: &mut Qwen4expState,
    ) -> Option<Vec<Vec<f32>>> {
        let before: Vec<&[f32]> = before.collect();
        let want = Want {
            logits: Rows::None,
            streams: true,
        };
        let mut rows = Vec::with_capacity(tokens.len());
        let chunks = tokens.chunks(N_UBATCH).zip(before.chunks(N_UBATCH));
        for (i, (tokens, before)) in chunks.enumerate() {
            let input = Input::Pairs(tokens, before);
            let answer = self.0.batch(input, start_pos + i * N_UBATCH, kv, want);
            if let Some(why) = self.0.failure(kv) {
                eprintln!("frink: the MTP block drafts no more in this sequence: {why}");
                return None;
            }
            rows.extend(self.0.stream_rows(&answer));
        }
        Some(rows)
    }

    fn logits(&self, row: &[f32]) -> Option<Vec<f32>> {
        #[cfg(feature = "metal")]
        if super::metal::runs(&self.0) {
            let logits = super::metal::project(&self.0, row);
            return logits
                .inspect_err(|why| eprintln!("frink: the MTP block's output failed: {why}"))
                .ok();
        }
        let _host = HostScope::new();
        Some(graph::project(&self.0, row, 1))
    }
}
