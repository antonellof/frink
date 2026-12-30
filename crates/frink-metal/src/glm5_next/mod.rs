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
//! by the batch's width (`crate::few_row`). The delta rule is
//! `crate::gdn_chunk`'s with a decay a channel, and the sparse latent
//! attention `crate::latent_attn`. The streams are `crate::streams`. What
//! only this graph has is in [`kernels`].

mod kernels;
mod run;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

use crate::gdn::{DeltaShape, HeadMapKind};
use crate::gdn_prefill::{cols_of, PrefillFfnBlock};
use crate::gpu::{shared_metal, MetalError, MulMmSgLaunch};
use crate::latent_attn::LatentStore;
use crate::streams::{Streams, STREAMS};

pub use crate::latent_attn::{HeadsMetal, IndexerMetal, LatentMetal, PoolMetal};
pub use crate::streams::SiteMetal;
pub use run::Glm5NextRun;

type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;

/// Kimi's delta attention. `d_inner` is `n_head * head_dim`.
pub struct KdaMetal<'a> {
    pub n_head: usize,
    pub head_dim: usize,
    pub d_conv: usize,
    pub qkv: [MulMmSgLaunch<'a>; 3],
    /// `ssm_conv1d_{q,k,v}`, `[d_inner][d_conv]` each.
    pub taps: [&'a Arc<[f32]>; 3],
    /// `ssm_f_a` then `ssm_f_b`.
    pub decay: [MulMmSgLaunch<'a>; 2],
    /// `[d_inner]`.
    pub decay_bias: &'a Arc<[f32]>,
    /// `[n_head]`.
    pub a: &'a Arc<[f32]>,
    /// `kda.gate_lower_bound`.
    pub lower_bound: Option<f32>,
    pub beta: MulMmSgLaunch<'a>,
    /// `ssm_g_a` then `ssm_g_b`.
    pub gate: [MulMmSgLaunch<'a>; 2],
    /// `[head_dim]`.
    pub norm: &'a Arc<[f32]>,
    pub wo: MulMmSgLaunch<'a>,
}

impl KdaMetal<'_> {
    fn d_inner(&self) -> usize {
        self.n_head * self.head_dim
    }

    fn shape(&self) -> DeltaShape {
        DeltaShape {
            n_k_heads: self.n_head,
            n_v_heads: self.n_head,
            head_dim: self.head_dim,
            map: HeadMapKind::Tiled,
        }
    }

    fn fits(&self, d: usize) -> bool {
        let inner = self.d_inner();
        let two = |[a, b]: &[MulMmSgLaunch<'_>; 2]| {
            cols_of(a) == d && cols_of(b) == a.rows && b.rows == inner
        };
        self.qkv.iter().all(|m| m.rows == inner && cols_of(m) == d)
            && self.taps.iter().all(|t| t.len() == inner * self.d_conv)
            && two(&self.decay)
            && two(&self.gate)
            && self.decay_bias.len() == inner
            && self.a.len() == self.n_head
            && self.beta.rows == self.n_head
            && cols_of(&self.beta) == d
            && self.norm.len() == self.head_dim
            && self.wo.rows == d
            && cols_of(&self.wo) == inner
    }
}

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
            n_embd: self.n_embd,
            rms_eps: self.rms_eps,
            sinkhorn_iters: self.sinkhorn_iters,
            hc_eps: self.hc_eps,
            ones: self.ones,
        }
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
                MixerMetal::Linear(k) => {
                    ok(
                        k.head_dim.is_power_of_two()
                            && (4..=crate::gdn_chunk::MAX_HEAD_DIM).contains(&k.head_dim),
                        "kda.head_dim is not a power of two from 4 to 128",
                    )?;
                    ok(
                        (2..=8).contains(&k.d_conv),
                        "ssm.conv_kernel is not 2 to 8 taps",
                    )?;
                    ok(k.fits(d), "the delta attention's shape")?;
                }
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
    /// The delta state, and the last inputs of Q's, K's and V's
    /// convolution.
    Linear {
        ssm: Buf,
        conv: [Buf; 3],
    },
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
        let zeros = |n: usize| crate::attn::upload_f32(device, &vec![0.0; n]);
        let layers = model.layers.iter().map(|l| {
            Ok(match &l.mixer {
                MixerMetal::Linear(k) => {
                    let history = || zeros((k.d_conv - 1) * k.d_inner());
                    LayerDevice::Linear {
                        ssm: zeros(k.n_head * k.head_dim * k.head_dim)?,
                        conv: [history()?, history()?, history()?],
                    }
                }
                MixerMetal::Latent(a) => LayerDevice::Latent(LatentStore::new(device, a)?),
            })
        });
        Ok(Self {
            n_past: 0,
            layers: layers.collect::<Result<_, MetalError>>()?,
        })
    }

    /// Room for `n` more positions in every store.
    fn reserve(&mut self, n: usize) -> Result<(), MetalError> {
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
