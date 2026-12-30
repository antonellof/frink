//! Multi-head latent attention with a lightning indexer: the attention of
//! `glm5-next.cpp`, `glm-dsa.cpp` and the graphs written after them.
//!
//! A position is cached as one row, its normed latent and then, where the
//! architecture rotates, the rotated channels. The row is K whole, and its
//! latent is V. A query head is taken into the latent's space by
//! `attn_k_b`, attends there over the positions the layer's indexer keeps,
//! and what it reads is taken back out by `attn_v_b`. A layer without an
//! indexer reads what the last one with one kept.
//!
//! [`attn`] is the attention, [`index`] the indexer and [`load`] their
//! tensors; [`engine`] is the model that is nothing else unusual. What
//! differs is in their shapes: whether anything is rotated and how, whether a key stands
//! for a position or for a pooled block, and whether the index keys are
//! cached under a Hadamard rotation.

pub mod attn;
pub mod engine;
pub mod index;
pub mod load;
#[cfg(feature = "metal")]
pub(crate) mod metal;

use crate::config::MlaRopeConfig;
use crate::mla::rotate_pe;

/// A rotation of `n_rot` of a head's channels: the last ones of an
/// attention head, the first ones of an indexer head.
#[derive(Debug, Clone, Copy)]
pub struct HeadRope {
    pub n_rot: usize,
    pub cfg: MlaRopeConfig,
}

impl HeadRope {
    fn turn(&self, channels: &mut [f32], pos: usize) {
        debug_assert_eq!(channels.len(), self.n_rot);
        rotate_pe(channels, pos, &self.cfg, None);
    }
}
