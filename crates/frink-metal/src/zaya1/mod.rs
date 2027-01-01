//! ZAYA1 whole on the device, one command buffer and one wait a batch
//! (#1212).
//!
//! - [`Zaya1Metal`] describes the model: launches of its weights and the
//!   small vectors between them, borrowed from the engine.
//! - [`Zaya1Device`] is one sequence's state: every layer's K and V rows, the
//!   last two rows of its raw queries and keys, and the last row of its
//!   second value.
//! - [`run_batch`] encodes one batch, a prompt's ubatch or one token.
//! - [`kernels`] holds the ops of the two convolutions and of the router. The
//!   attention past its queries and keys is `crate::gdn_prefill_attn`'s, the
//!   grouped convolution's products are `crate::by_head`'s, and the experts'
//!   are `crate::gpu`'s.
//!
//! The rows that carry over to the next batch are written beside the ones
//! this batch reads, and become the sequence's only once the device has
//! finished without an error.

mod kernels;
mod run;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::attn::{MetalKvBuffers, MetalKvDtype};
use crate::bind::Dev;
use crate::by_head::HeadsMetal;
use crate::gdn_prefill::cols_of;
use crate::gdn_prefill_attn::PrefillAttnBlock;
use crate::gpu::{shared_metal, MetalError, MoePackedQ4, MulMmSgLaunch};
use crate::routed_log::RoutedSlot;

pub use run::run_batch;

/// K/V heads: the token's value and the one before.
const N_KV: usize = 2;
/// Rows a new sequence has room for.
const FIRST_CAPACITY: usize = 256;

type Buffer = objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>>;

/// `hs * s_hs + (x * s_x + bias)`, each `[n_embd]`.
pub struct JoinMetal<'a> {
    pub s_hs: &'a Arc<[f32]>,
    pub s_x: &'a Arc<[f32]>,
    pub bias: &'a Arc<[f32]>,
}

/// A matrix and the bias that follows it.
pub struct AffineMetal<'a> {
    pub w: MulMmSgLaunch<'a>,
    pub b: &'a Arc<[f32]>,
}

/// The attention: its products, and what makes its queries and keys of them.
pub struct CcaMetal<'a> {
    /// `attn.q` and `attn.k` give the raw rows.
    pub attn: PrefillAttnBlock<'a>,
    pub head_dim: usize,
    /// `[n_qk][2]` and `[n_qk]`.
    pub depthwise: &'a Arc<[f32]>,
    pub depthwise_b: &'a Arc<[f32]>,
    /// `[2][heads + 2][hd][hd]`, the earlier token's tap first.
    pub grouped: &'a [f32],
    pub grouped_b: &'a Arc<[f32]>,
    /// One a K/V head.
    pub temperature: &'a Arc<[f32]>,
}

/// What picks a token's expert, or none.
pub struct RouterMetal<'a> {
    pub down: AffineMetal<'a>,
    /// The weight of the state of the layer before, `None` on the first.
    pub eda: Option<&'a Arc<[f32]>>,
    pub norm: &'a Arc<[f32]>,
    pub fc1: AffineMetal<'a>,
    pub fc2: AffineMetal<'a>,
    /// A row an expert, and one for none of them.
    pub out: MulMmSgLaunch<'a>,
    /// Added to every class's probability to choose by.
    pub selection_bias: &'a Arc<[f32]>,
}

pub struct LayerMetal<'a> {
    pub attn_norm: &'a Arc<[f32]>,
    pub cca: CcaMetal<'a>,
    pub attn_join: JoinMetal<'a>,
    pub ffn_norm: &'a Arc<[f32]>,
    pub router: RouterMetal<'a>,
    pub experts: MoePackedQ4<'a>,
    pub ffn_join: JoinMetal<'a>,
    /// Where the layer's choices go when somebody wants them: the expert, or
    /// the number of experts for a token that skips.
    pub report: Option<RoutedSlot<'a>>,
}

/// The model as the device runs it.
pub struct Zaya1Metal<'a> {
    pub n_embd: usize,
    pub rms_eps: f32,
    pub layers: Vec<LayerMetal<'a>>,
    pub output_norm: &'a Arc<[f32]>,
    pub output: MulMmSgLaunch<'a>,
}

impl JoinMetal<'_> {
    fn fits(&self, d: usize) -> bool {
        [self.s_hs, self.s_x, self.bias]
            .iter()
            .all(|v| v.len() == d)
    }
}

impl AffineMetal<'_> {
    pub(crate) fn fits(&self, from: usize, to: usize) -> bool {
        cols_of(&self.w) == from && self.w.rows == to && self.b.len() == to
    }
}

impl CcaMetal<'_> {
    /// Heads of the grouped convolution: the queries' and the keys'.
    fn groups(&self) -> usize {
        self.attn.n_heads + N_KV
    }

    /// Channels of a token's queries and keys.
    fn n_qk(&self) -> usize {
        self.groups() * self.head_dim
    }

    /// The earlier token's tap of the grouped convolution, and the token's.
    fn taps(&self) -> [HeadsMetal<'_>; 2] {
        let (before, now) = self.grouped.split_at(self.grouped.len() / 2);
        [before, now].map(|w| HeadsMetal {
            weights: crate::host_copy::bytes_of(w),
            kind: "F32",
            heads: self.groups(),
            rows: self.head_dim,
            scales: None,
        })
    }

    fn fits(&self, d: usize) -> Result<bool, MetalError> {
        let (hd, n_qk) = (self.head_dim, self.n_qk());
        if hd == 0 || self.grouped.len() != 2 * n_qk * hd {
            return Ok(false);
        }
        let kv = MetalKvBuffers::with_capacity_dtype(N_KV, hd, 1, MetalKvDtype::F16)?;
        let plain = !self.attn.q_gate
            && self.attn.value_anchor.is_none()
            && self.attn.fold_x.is_none()
            && !self.attn.extras.encodes_anything();
        Ok(plain
            && self.attn.is_supported(d, &kv, 1, 0)
            && self.depthwise.len() == 2 * n_qk
            && self.depthwise_b.len() == n_qk
            && self.grouped_b.len() == n_qk
            && self.temperature.len() == N_KV
            && self.taps().iter().all(|t| t.fits(self.groups(), hd, hd)))
    }
}

impl RouterMetal<'_> {
    fn width(&self) -> usize {
        self.norm.len()
    }

    fn fits(&self, d: usize, experts: usize) -> bool {
        let h = self.width();
        self.down.fits(d, h)
            && self.eda.is_none_or(|e| e.len() == h)
            && self.fc1.fits(h, h)
            && self.fc2.fits(h, h)
            && cols_of(&self.out) == h
            && self.out.rows == experts + 1
            && self.selection_bias.len() == experts + 1
    }
}

impl Zaya1Metal<'_> {
    /// Whether every width agrees with every other and with what the
    /// kernels serve. A model that passes is not refused later: the run
    /// itself only fails to allocate or to compile.
    pub fn check(&self) -> Result<(), MetalError> {
        let ok = |ok: bool, why: &'static str| match ok {
            true => Ok(()),
            false => Err(MetalError::Unsupported(why)),
        };
        let d = self.n_embd;
        let first = self.layers.first();
        let first = first.ok_or(MetalError::Unsupported("a model without layers"))?;
        for (il, l) in self.layers.iter().enumerate() {
            ok(
                l.attn_norm.len() == d && l.ffn_norm.len() == d,
                "the norms' widths",
            )?;
            ok(
                l.attn_join.fits(d) && l.ffn_join.fits(d),
                "the residual scales' widths",
            )?;
            ok(l.cca.fits(d)?, "the attention's shape")?;
            // One list of the heads and one state of the router serve all.
            ok(
                (l.cca.groups(), l.router.width()) == (first.cca.groups(), first.router.width()),
                "layers of several shapes",
            )?;
            let e = &l.experts;
            ok(l.router.fits(d, e.n_experts), "the router's shape")?;
            ok(
                l.router.eda.is_some() == (il > 0),
                "a router's state on the wrong layer",
            )?;
            ok(
                (1..=1024).contains(&e.n_experts) && e.hidden_rows == d && e.has_kernels(),
                "no Metal kernels for the experts' count or kind",
            )?;
        }
        ok(
            self.output_norm.len() == d && cols_of(&self.output) == d,
            "the output's widths",
        )
    }
}

/// One layer's history. Of the pairs, [`Zaya1Device::side`] is what the
/// next batch reads, and the other is where it writes.
struct LayerDevice {
    kv: MetalKvBuffers,
    /// `[2][n_qk]`: the last two tokens' raw queries and keys.
    raw: [Buffer; 2],
    /// `[hd]`: the second half of the last token's raw value.
    value: [Buffer; 2],
}

/// One sequence's state on the device.
pub struct Zaya1Device {
    n_past: usize,
    side: usize,
    layers: Vec<LayerDevice>,
}

// SAFETY: the buffers are shared-storage `MTLBuffer`s, which any thread
// may use; the state is behind `&mut` for the length of a batch, which
// waits for its command buffer before giving it back.
unsafe impl Send for Zaya1Device {}
// SAFETY: as above; `&Zaya1Device` reaches no buffer's contents.
unsafe impl Sync for Zaya1Device {}

impl Zaya1Device {
    /// An empty sequence of `model`, which has passed
    /// [`Zaya1Metal::check`].
    pub fn new(model: &Zaya1Metal<'_>) -> Result<Self, MetalError> {
        let device = &shared_metal()?.device;
        let layers = model.layers.iter().map(|l| {
            let hd = l.cca.head_dim;
            Ok(LayerDevice {
                kv: MetalKvBuffers::with_capacity_dtype(
                    N_KV,
                    hd,
                    FIRST_CAPACITY,
                    MetalKvDtype::F16,
                )?,
                raw: zeros(device, 2 * l.cca.n_qk())?,
                value: zeros(device, hd)?,
            })
        });
        Ok(Self {
            n_past: 0,
            side: 0,
            layers: layers.collect::<Result<_, MetalError>>()?,
        })
    }

    /// Tokens the sequence holds.
    pub fn n_past(&self) -> usize {
        self.n_past
    }
}

fn zeros(device: &Dev, n: usize) -> Result<[Buffer; 2], MetalError> {
    let zeros = vec![0.0f32; n];
    let one = || crate::host_copy::upload(device, &zeros);
    Ok([one()?, one()?])
}
