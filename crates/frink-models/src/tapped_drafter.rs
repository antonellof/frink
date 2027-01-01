//! The drafters that read the target's stream and not only its tokens, as
//! one: a DFlash block draft ([`crate::dflash`]), an EAGLE-3 draft
//! ([`crate::eagle3`]) and an MTP head ([`crate::mtp`]). Each is shown every
//! position the target decodes and takes back the ones it rejects, so a
//! decode loop drives any of them the same way.

use crate::sampling::usable_row::UnusableRow;
use std::ops::Deref;

use crate::decoder::Decoder;
use crate::dflash::DFlashDrafter;
use crate::eagle3::Eagle3Drafter;
use crate::mtp::MtpDrafter;
use crate::speculative::Drafter;

pub enum TappedDrafter<T: Deref<Target = Decoder>> {
    DFlash(DFlashDrafter<T>),
    Eagle3(Eagle3Drafter<T>),
    Mtp(MtpDrafter),
}

impl<T: Deref<Target = Decoder>> TappedDrafter<T> {
    /// Up to `max` tokens after `anchor`, the token at `anchor_pos`, whether
    /// the target has decoded it yet or not.
    pub fn draft_after(
        &mut self,
        anchor: usize,
        anchor_pos: usize,
        max: usize,
    ) -> Result<Vec<usize>, UnusableRow> {
        let block = match self {
            Self::DFlash(d) => d.draft_after(anchor, anchor_pos, max),
            Self::Eagle3(d) => d.draft_after(anchor, anchor_pos, max),
            Self::Mtp(d) => d.draft_after(anchor, anchor_pos, max),
        }?;
        Ok(block.into_iter().map(|(token, _)| token).collect())
    }

    /// A drafter for another completion of the prompt this one has seen.
    pub fn fork(&mut self) -> Self
    where
        T: Clone,
    {
        match self {
            Self::DFlash(d) => Self::DFlash(d.clone()),
            Self::Eagle3(d) => Self::Eagle3(d.fork()),
            Self::Mtp(d) => Self::Mtp(d.fork()),
        }
    }

    /// The target took back every position from `len` on.
    pub fn rollback(&mut self, len: usize) {
        match self {
            Self::DFlash(d) => d.rollback(len),
            Self::Eagle3(d) => d.rollback(len),
            Self::Mtp(d) => d.rollback(len),
        }
    }

    /// The most tokens one block drafts.
    pub fn n_max(&self) -> usize {
        match self {
            Self::DFlash(d) => d.n_max(),
            Self::Eagle3(d) => d.n_max(),
            Self::Mtp(d) => d.n_max(),
        }
    }

    fn as_drafter(&mut self) -> &mut dyn Drafter {
        match self {
            Self::DFlash(d) => d,
            Self::Eagle3(d) => d,
            Self::Mtp(d) => d,
        }
    }
}

impl<T: Deref<Target = Decoder>> Drafter for TappedDrafter<T> {
    fn propose(
        &mut self,
        history: &[usize],
        target_hidden: &[f32],
        max_len: usize,
    ) -> Result<Vec<usize>, UnusableRow> {
        self.as_drafter().propose(history, target_hidden, max_len)
    }

    fn target_layers(&self) -> &[usize] {
        match self {
            Self::DFlash(d) => d.target_layers(),
            Self::Eagle3(d) => d.target_layers(),
            Self::Mtp(d) => d.target_layers(),
        }
    }

    fn observe_target(&mut self, start_pos: usize, tokens: &[usize], features: &[Vec<f32>]) {
        self.as_drafter()
            .observe_target(start_pos, tokens, features);
    }
}
