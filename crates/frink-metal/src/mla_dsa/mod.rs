//! A model that is latent attention with an indexer under plain pre-norm
//! residual blocks (`glm-dsa`), whole on the device: every layer of a
//! batch, a prompt's ubatch or one decode token, in ONE command buffer
//! with one wait. The host's body is `frink_models::mla_dsa::engine`.
//!
//! - [`MlaDsaMetal`] describes the model: `crate::latent_attn`'s layers and
//!   the crate's own feed-forward block ([`PrefillFfnBlock`]).
//! - [`MlaDsaDevice`] is one sequence's state.
//! - [`MlaDsaRun`] is one batch. The order of its calls is the engine's
//!   walk, the same one the host takes (ADR 0004).
//!
//! The host dequantizes the tokens' embedding rows, uploaded before the
//! command buffer is committed. Nothing else crosses but the logits.

mod run;

use std::sync::Arc;

use crate::gdn_prefill::{cols_of, PrefillFfnBlock};
use crate::gpu::{shared_metal, MetalError, MulMmSgLaunch};
use crate::latent_attn::{LatentMetal, LatentStore};

pub use run::MlaDsaRun;

pub struct LayerMetal<'a> {
    pub attn_norm: &'a Arc<[f32]>,
    pub attn: LatentMetal<'a>,
    pub ffn_norm: &'a Arc<[f32]>,
    pub ffn: PrefillFfnBlock<'a>,
}

/// The model as the run takes it.
pub struct MlaDsaMetal<'a> {
    pub n_embd: usize,
    pub rms_eps: f32,
    pub layers: Vec<LayerMetal<'a>>,
    pub output_norm: &'a Arc<[f32]>,
    pub output: MulMmSgLaunch<'a>,
    /// `final_logit_softcapping`.
    pub logit_cap: Option<f32>,
}

impl MlaDsaMetal<'_> {
    fn latent_layers(&self) -> impl Iterator<Item = &LatentMetal<'_>> {
        self.layers.iter().map(|l| &l.attn)
    }

    /// Whether every width agrees with every other and with what the
    /// kernels serve. A model that passes is not refused later: the run
    /// itself only fails to allocate or to compile.
    pub fn check(&self) -> Result<(), MetalError> {
        let d = self.n_embd;
        crate::latent_attn::check(self.latent_layers(), d)?;
        let ok = |ok: bool, why: &'static str| match ok {
            true => Ok(()),
            false => Err(MetalError::Unsupported(why)),
        };
        for l in &self.layers {
            let normed = l.attn_norm.len() == d && l.ffn_norm.len() == d;
            ok(normed, "a layer's norms")?;
            ok(l.ffn.fits(d), "the feed-forward's shape")?;
        }
        ok(
            self.output_norm.len() == d && cols_of(&self.output) == d,
            "the output's widths",
        )
    }
}

/// One sequence's state on the device.
pub struct MlaDsaDevice {
    n_past: usize,
    layers: Vec<LatentStore>,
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
        let layers = model.latent_layers().map(|a| LatentStore::new(device, a));
        Ok(Self {
            n_past: 0,
            layers: layers.collect::<Result<_, _>>()?,
        })
    }

    /// Room for `n` more positions in every store.
    fn reserve(&mut self, n: usize) -> Result<(), MetalError> {
        let device = &shared_metal()?.device;
        let (held, total) = (self.n_past, self.n_past + n);
        let mut layers = self.layers.iter_mut();
        layers.try_for_each(|l| l.reserve(device, total, held))
    }
}
