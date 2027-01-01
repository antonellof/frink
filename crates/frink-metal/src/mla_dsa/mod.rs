//! A model that is latent attention, and on some layers delta attention, or
//! grouped-query attention over chosen blocks (`minimax-m3`),
//! under plain pre-norm residual blocks (`glm-dsa`, `kimi-linear`), under
//! attention over the residual (`kimi-k3`) or with several residual streams
//! (`raon1`, `xing4_0`, `hy_v4`, `hy_v4_flash`), whole on the device: every layer of a batch, a prompt's ubatch
//! or one decode token, in ONE command buffer with one wait. The host's body is `frink_models::mla_dsa::engine`.
//!
//! - [`MlaDsaMetal`] describes the model: `crate::latent_attn`'s layers,
//!   `crate::delta_attn`'s, `crate::grouped_attn`'s and the crate's own feed-forward block ([`PrefillFfnBlock`]).
//! - [`MlaDsaDevice`] is one sequence's state.
//! - [`MlaDsaRun`] is one batch. The order of its calls is the engine's
//!   walk, the same one the host takes (ADR 0004).
//!
//! The host dequantizes the tokens' embedding rows, uploaded before the
//! command buffer is committed. Nothing else crosses but the logits.

mod looped;
mod residual;
mod run;
mod streams;

use std::ops::Range;
use std::sync::Arc;

use crate::delta_attn::{KdaMetal, KdaStore};
use crate::engram::EngramMetal;
use crate::gdn_prefill::routed::PrefillRouted;
use crate::gdn_prefill::{cols_of, PrefillFfnBlock};
use crate::gpu::{shared_metal, MetalError, MulMmSgLaunch};
use crate::grouped_attn::{GroupedMetal, GroupedStore};
use crate::latent_attn::{LatentMetal, LatentStore};

pub use looped::{LoopGateMetal, LoopMetal};
pub use residual::ResidualMetal;
pub use run::MlaDsaRun;
pub use streams::{ApartMetal, ChartMetal, SinkhornMetal, Sites, StreamSite, StreamsMetal};

/// What a layer mixes its tokens with.
pub enum MixerMetal<'a> {
    Latent(Box<LatentMetal<'a>>),
    Delta(Box<KdaMetal<'a>>),
    Grouped(Box<GroupedMetal<'a>>),
}

impl<'a> MixerMetal<'a> {
    fn latent(&self) -> Option<&LatentMetal<'a>> {
        match self {
            Self::Latent(a) => Some(a),
            Self::Delta(_) | Self::Grouped(_) => None,
        }
    }

    fn delta(&self) -> Option<&KdaMetal<'a>> {
        match self {
            Self::Delta(k) => Some(k),
            Self::Latent(_) | Self::Grouped(_) => None,
        }
    }

    fn grouped(&self) -> Option<&GroupedMetal<'a>> {
        match self {
            Self::Grouped(a) => Some(a),
            Self::Latent(_) | Self::Delta(_) => None,
        }
    }
}

/// A layer's feed-forward.
pub enum FfnMetal<'a> {
    /// A dense one, or routed experts beside a shared one.
    Block(Box<PrefillFfnBlock<'a>>),
    /// Routed experts alone.
    Experts(Box<PrefillRouted<'a>>),
}

impl FfnMetal<'_> {
    fn fits(&self, d: usize) -> bool {
        match self {
            Self::Block(b) => b.fits(d),
            Self::Experts(r) => r.fits(d),
        }
    }

    fn raise_lens(&self, lens: &mut [usize], n: usize, d: usize) {
        match self {
            Self::Block(b) => b.raise_lens(lens, n),
            Self::Experts(r) => r.raise_lens(lens, n, d),
        }
    }
}

pub struct LayerMetal<'a> {
    pub attn_norm: &'a Arc<[f32]>,
    pub mixer: MixerMetal<'a>,
    pub ffn_norm: &'a Arc<[f32]>,
    pub ffn: FfnMetal<'a>,
    /// RMS norms of the two answers, before the residual takes them.
    pub post: Option<[&'a Arc<[f32]>; 2]>,
}

/// The model as the run takes it.
pub struct MlaDsaMetal<'a> {
    pub n_embd: usize,
    pub rms_eps: f32,
    /// Of the norms of the latents.
    pub latent_eps: f32,
    pub layers: Vec<LayerMetal<'a>>,
    pub output_norm: &'a Arc<[f32]>,
    pub output: MulMmSgLaunch<'a>,
    /// `final_logit_softcapping`.
    pub logit_cap: Option<f32>,
    /// The layers that run twice, where some do.
    pub looped: Option<LoopMetal<'a>>,
    /// Where the residual is attended over.
    pub residual: Option<ResidualMetal<'a>>,
    /// Where the residual is several streams.
    pub streams: Option<StreamsMetal<'a>>,
    /// The n-gram memory that writes into the streams, where there is one.
    pub engram: Option<EngramMetal<'a>>,
}

impl MlaDsaMetal<'_> {
    fn latent_layers(&self) -> impl Iterator<Item = &LatentMetal<'_>> {
        self.layers.iter().filter_map(|l| l.mixer.latent())
    }

    fn delta_layers(&self) -> impl Iterator<Item = &KdaMetal<'_>> {
        self.layers.iter().filter_map(|l| l.mixer.delta())
    }

    fn grouped_layers(&self) -> impl Iterator<Item = &GroupedMetal<'_>> {
        self.layers.iter().filter_map(|l| l.mixer.grouped())
    }

    /// The layers of the second pass.
    fn second_pass(&self) -> Range<usize> {
        self.looped.as_ref().map_or(0..0, |l| l.layers.clone())
    }

    /// Whether every width agrees with every other and with what the
    /// kernels serve. A model that passes is not refused later: the run
    /// itself only fails to allocate or to compile.
    pub fn check(&self) -> Result<(), MetalError> {
        let d = self.n_embd;
        crate::latent_attn::check(self.latent_layers(), d)?;
        self.delta_layers().try_for_each(|k| k.check(d))?;
        self.grouped_layers().try_for_each(|a| a.check(d))?;
        let ok = |ok: bool, why: &'static str| match ok {
            true => Ok(()),
            false => Err(MetalError::Unsupported(why)),
        };
        for l in &self.layers {
            let post = l.post.iter().flatten().all(|w| w.len() == d);
            let normed = l.attn_norm.len() == d && l.ffn_norm.len() == d && post;
            ok(normed, "a layer's norms")?;
            ok(l.ffn.fits(d), "the feed-forward's shape")?;
        }
        if let Some(l) = &self.looped {
            let range = !l.layers.is_empty() && l.layers.end <= self.layers.len();
            let mut mixers = self.layers.iter().map(|l| l.mixer.latent());
            let rows = mixers.all(|a| a.is_some_and(LatentMetal::fits_a_loop));
            ok(range && rows && l.fits(d), "the layers that run twice")?;
        }
        if let Some(r) = &self.residual {
            let fits = r.fits(d, self.layers.len()) && self.looped.is_none();
            ok(fits, "the attention over the residual")?;
        }
        if let Some(s) = &self.streams {
            let alone = self.looped.is_none() && self.residual.is_none();
            let fits = alone && s.fits(d, self.layers.len());
            ok(fits, "the residual streams")?;
        }
        if let Some(e) = &self.engram {
            let count = self.streams.as_ref().map(StreamsMetal::count);
            let fits = count.is_some_and(|count| e.fits(self.layers.len(), count, d));
            ok(fits, "the n-gram memory")?;
        }
        ok(
            self.output_norm.len() == d && cols_of(&self.output) == d,
            "the output's widths",
        )
    }
}

/// One layer's history on the device.
enum LayerDevice {
    Latent(LatentStore),
    Delta(KdaStore),
    Grouped(GroupedStore),
}

/// One sequence's state on the device.
pub struct MlaDsaDevice {
    n_past: usize,
    /// A layer each, then one for each second pass.
    layers: Vec<LayerDevice>,
}

// SAFETY: the buffers are shared-storage `MTLBuffer`s, which any thread
// may use; the state is behind `&mut` for the length of a run, and a run
// waits for its command buffer before giving it back.
unsafe impl Send for MlaDsaDevice {}
// SAFETY: as above; `&MlaDsaDevice` reaches no buffer's contents.
unsafe impl Sync for MlaDsaDevice {}

impl MlaDsaDevice {
    /// An empty sequence of `model`, which has passed
    /// [`MlaDsaMetal::check`].
    pub fn new(model: &MlaDsaMetal<'_>) -> Result<Self, MetalError> {
        let device = &shared_metal()?.device;
        let first = model.layers.iter().map(|l| {
            Ok(match &l.mixer {
                MixerMetal::Latent(a) => LayerDevice::Latent(LatentStore::new(device, a)?),
                MixerMetal::Delta(k) => LayerDevice::Delta(KdaStore::new(device, k)?),
                MixerMetal::Grouped(a) => LayerDevice::Grouped(GroupedStore::new(device, a)?),
            })
        });
        let again = model.layers[model.second_pass()].iter();
        let again = again.filter_map(|l| l.mixer.latent());
        let layers =
            first.chain(again.map(|a| Ok(LayerDevice::Latent(LatentStore::rows_only(device, a)?))));
        Ok(Self {
            n_past: 0,
            layers: layers.collect::<Result<_, MetalError>>()?,
        })
    }

    /// Room for `n` more positions in every store.
    fn reserve(&mut self, n: usize) -> Result<(), MetalError> {
        let device = &shared_metal()?.device;
        let (held, total) = (self.n_past, self.n_past + n);
        let mut layers = self.layers.iter_mut();
        layers.try_for_each(|l| match l {
            LayerDevice::Latent(rows) => rows.reserve(device, total, held),
            LayerDevice::Grouped(rows) => rows.reserve(device, total, held),
            // A state is as wide after a thousand tokens as after one.
            LayerDevice::Delta(_) => Ok(()),
        })
    }
}
