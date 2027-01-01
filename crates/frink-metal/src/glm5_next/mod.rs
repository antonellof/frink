//! GLM-5.3-Flash (`glm5-next`) whole on the device: every layer of a
//! batch, a prompt's ubatch or one decode token, in ONE command buffer
//! with one wait.
//!
//! - [`Glm5NextMetal`] describes the model: the crate's own feed-forward
//!   block ([`PrefillFfnBlock`]) and the matrices of the parts only this
//!   graph has.
//! - [`Glm5NextDevice`] is one sequence's state: the delta nets' two
//!   recurrences, and each latent-attention layer's rows and index keys.
//! - [`Glm5NextRun`] is one batch. The order of its calls is the engine's
//!   walk, the same one the host takes (ADR 0004).
//!
//! The host dequantizes the tokens' embedding rows, uploaded before the
//! command buffer is committed. Nothing else crosses but the logits.
//!
//! The matrix products are the crate's GEMMs, few-row and per-row kernels
//! by the batch's width (`crate::few_row`). The delta attention is
//! `crate::delta_attn`, the sparse latent attention `crate::latent_attn`,
//! and the streams are `crate::streams`.

mod run;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::delta_attn::KdaStore;
use crate::gdn_prefill::{cols_of, PrefillFfnBlock};
use crate::gpu::{shared_metal, MetalError, MulMmSgLaunch};
use crate::latent_attn::LatentStore;
use crate::streams::{HcForm, Streams, STREAMS};

pub use crate::delta_attn::KdaMetal;
pub use crate::latent_attn::{HeadsMetal, IndexerMetal, LatentMetal, PoolMetal};
pub use crate::streams::SiteMetal;
pub use run::Glm5NextRun;

/// A layer's token mixer.
// One per layer and batch, borrowed: boxing the larger form would
// allocate per layer.
#[allow(clippy::large_enum_variant)]
pub enum MixerMetal<'a> {
    Linear(KdaMetal<'a>),
    Latent(LatentMetal<'a>),
}

pub struct LayerMetal<'a> {
    pub hc_attn: SiteMetal<'a>,
    pub mixer: MixerMetal<'a>,
    pub hc_ffn: SiteMetal<'a>,
    pub ffn: PrefillFfnBlock<'a>,
}

/// The model as the run takes it.
pub struct Glm5NextMetal<'a> {
    pub n_embd: usize,
    pub rms_eps: f32,
    /// `hyper_connection.{sinkhorn_iterations,epsilon}`.
    pub sinkhorn_iters: usize,
    pub hc_eps: f32,
    /// `[4 * n_embd]` ones: the streams' norm has no weight.
    pub ones: &'a Arc<[f32]>,
    pub layers: Vec<LayerMetal<'a>>,
    pub output_norm: &'a Arc<[f32]>,
    pub output: MulMmSgLaunch<'a>,
}

impl Glm5NextMetal<'_> {
    fn width(&self) -> usize {
        STREAMS * self.n_embd
    }

    fn streams(&self) -> Streams<'_> {
        Streams {
            form: HcForm::DeepSeek,
            n_embd: self.n_embd,
            rms_eps: self.rms_eps,
            sinkhorn_iters: self.sinkhorn_iters,
            hc_eps: self.hc_eps,
            ones: self.ones,
        }
    }

    fn linear_layers(&self) -> impl Iterator<Item = &KdaMetal<'_>> {
        self.layers.iter().filter_map(|l| match &l.mixer {
            MixerMetal::Linear(k) => Some(k),
            MixerMetal::Latent(_) => None,
        })
    }

    fn latent_layers(&self) -> impl Iterator<Item = &LatentMetal<'_>> {
        self.layers.iter().filter_map(|l| match &l.mixer {
            MixerMetal::Latent(a) => Some(a),
            MixerMetal::Linear(_) => None,
        })
    }

    /// Whether every width agrees with every other and with what the
    /// kernels serve. A model that passes is not refused later: the run
    /// itself only fails to allocate or to compile.
    pub fn check(&self) -> Result<(), MetalError> {
        let ok = |ok: bool, why: &'static str| match ok {
            true => Ok(()),
            false => Err(MetalError::Unsupported(why)),
        };
        let d = self.n_embd;
        ok(self.ones.len() == self.width(), "the streams' width")?;
        for l in &self.layers {
            ok(
                l.hc_attn.fits(d) && l.hc_ffn.fits(d),
                "the hyper-connections' widths",
            )?;
            match &l.mixer {
                MixerMetal::Linear(k) => k.check(d)?,
                // Below, with every other of its kind.
                MixerMetal::Latent(_) => (),
            }
            ok(l.ffn.fits(d), "the feed-forward's shape")?;
        }
        crate::latent_attn::check(self.latent_layers(), d)?;
        ok(
            self.output_norm.len() == d && cols_of(&self.output) == d,
            "the output's widths",
        )
    }
}

/// One layer's history.
enum LayerDevice {
    Linear(KdaStore),
    Latent(LatentStore),
}

/// One sequence's state on the device.
pub struct Glm5NextDevice {
    n_past: usize,
    layers: Vec<LayerDevice>,
}

// SAFETY: the buffers are shared-storage `MTLBuffer`s, which any thread
// may use; the state is behind `&mut` for the length of a run, and a run
// waits for its command buffer before giving it back.
unsafe impl Send for Glm5NextDevice {}
// SAFETY: as above; `&Glm5NextDevice` reaches no buffer's contents.
unsafe impl Sync for Glm5NextDevice {}

impl Glm5NextDevice {
    /// An empty sequence of `model`, which has passed
    /// [`Glm5NextMetal::check`].
    pub fn new(model: &Glm5NextMetal<'_>) -> Result<Self, MetalError> {
        let device = &shared_metal()?.device;
        let layers = model.layers.iter().map(|l| {
            Ok(match &l.mixer {
                MixerMetal::Linear(k) => LayerDevice::Linear(KdaStore::new(device, k)?),
                MixerMetal::Latent(a) => LayerDevice::Latent(LatentStore::new(device, a)?),
            })
        });
        Ok(Self {
            n_past: 0,
            layers: layers.collect::<Result<_, MetalError>>()?,
        })
    }

    /// Room for `n` more positions in every store. A batch makes its own; a
    /// caller that knows how long the sequence gets spares it the growth.
    pub fn reserve(&mut self, n: usize) -> Result<(), MetalError> {
        let device = &shared_metal()?.device;
        let (held, total) = (self.n_past, self.n_past + n);
        for l in &mut self.layers {
            if let LayerDevice::Latent(store) = l {
                store.reserve(device, total, held)?;
            }
        }
        Ok(())
    }
}
