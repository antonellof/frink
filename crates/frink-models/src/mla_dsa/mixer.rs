//! What a layer of [`super::engine`] mixes its tokens with: the latent
//! attention, or on the hybrids Kimi's delta attention
//! ([`crate::delta_attn`]), and the history each keeps.

use frink_core::kv_store::KvDtype;
use frink_core::recurrent_state::RecurrentState;
use frink_core::weight_matrix::WeightMatrix;

use super::attn::{LatentAttn, LayerCache};
use crate::delta_attn::{Kda, KdaHparams};

/// The layers that are delta attention. Nothing reads what a header says of
/// their latent attention or indexer.
#[derive(Debug, Clone, PartialEq)]
pub struct DeltaLayers {
    pub hp: KdaHparams,
    /// The shape of `ssm_a`, which holds a number a head.
    pub a_dims: Vec<usize>,
    /// Layer by layer.
    pub at: Vec<bool>,
}

/// One layer's.
pub enum Mixer {
    Latent(Box<LatentAttn>),
    Delta(Box<Kda>),
}

/// One layer's history.
pub enum Held {
    Rows(LayerCache),
    State(RecurrentState),
}

impl Mixer {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        match self {
            Self::Latent(a) => a.matrices(),
            Self::Delta(k) => k.matrices(),
        }
    }

    pub fn new_history(&self, dtype: KvDtype) -> Held {
        match self {
            Self::Latent(a) => Held::Rows(a.new_cache(dtype)),
            Self::Delta(k) => Held::State(k.zero_state()),
        }
    }

    pub fn latent(&self) -> Option<&LatentAttn> {
        match self {
            Self::Latent(a) => Some(a),
            Self::Delta(_) => None,
        }
    }

    pub fn latent_mut(&mut self) -> Option<&mut LatentAttn> {
        match self {
            Self::Latent(a) => Some(a),
            Self::Delta(_) => None,
        }
    }

    pub fn delta_mut(&mut self) -> Option<&mut Kda> {
        match self {
            Self::Latent(_) => None,
            Self::Delta(k) => Some(k),
        }
    }
}

impl Held {
    /// The rows a latent layer left. [`Mixer::new_history`] makes every
    /// history, so a layer meets its own kind.
    pub(super) fn rows(&self) -> &LayerCache {
        match self {
            Self::Rows(rows) => rows,
            Self::State(_) => unreachable!("a latent layer with a delta layer's history"),
        }
    }
}
