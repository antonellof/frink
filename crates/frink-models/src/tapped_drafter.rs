//! The drafters that read the target's stream and not only its tokens, as
//! one: a DFlash block draft ([`crate::dflash`]) and an MTP head
//! ([`crate::mtp`]). Both are shown every position the target decodes and
//! take back the ones it rejects, so a decode loop drives either the same
//! way.

use std::ops::Deref;

use crate::decoder::Decoder;
use crate::dflash::DFlashDrafter;
use crate::mtp::MtpDrafter;
use crate::speculative::Drafter;

#[derive(Clone)]
pub enum TappedDrafter<T: Deref<Target = Decoder>> {
    DFlash(DFlashDrafter<T>),
    Mtp(MtpDrafter),
}

impl<T: Deref<Target = Decoder>> TappedDrafter<T> {
    /// Up to `max` tokens after `anchor`, the token at `anchor_pos`, whether
    /// the target has decoded it yet or not.
    pub fn draft_after(&mut self, anchor: usize, anchor_pos: usize, max: usize) -> Vec<usize> {
        let block = match self {
            Self::DFlash(d) => d.draft_after(anchor, anchor_pos, max),
            Self::Mtp(d) => d.draft_after(anchor, anchor_pos, max),
        };
        block.into_iter().map(|(token, _)| token).collect()
    }

    /// The target took back every position from `len` on.
    pub fn rollback(&mut self, len: usize) {
        match self {
            Self::DFlash(d) => d.rollback(len),
            Self::Mtp(d) => d.rollback(len),
        }
    }

    /// The most tokens one block drafts.
    pub fn n_max(&self) -> usize {
        match self {
            Self::DFlash(d) => d.n_max(),
            Self::Mtp(d) => d.n_max(),
        }
    }

    fn as_drafter(&mut self) -> &mut dyn Drafter {
        match self {
            Self::DFlash(d) => d,
            Self::Mtp(d) => d,
        }
    }
}

impl<T: Deref<Target = Decoder>> Drafter for TappedDrafter<T> {
    fn propose(&mut self, history: &[usize], target_hidden: &[f32], max_len: usize) -> Vec<usize> {
        self.as_drafter().propose(history, target_hidden, max_len)
    }

    fn target_layers(&self) -> &[usize] {
        match self {
            Self::DFlash(d) => d.target_layers(),
            Self::Mtp(d) => d.target_layers(),
        }
    }

    fn observe_target(&mut self, start_pos: usize, tokens: &[usize], features: &[Vec<f32>]) {
        self.as_drafter()
            .observe_target(start_pos, tokens, features);
    }
}
