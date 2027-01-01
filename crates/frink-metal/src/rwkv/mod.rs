//! RWKV whole on the device, one command buffer and one wait a batch (#1242):
//! `rwkv7`, `arwkv7`, `rwkv6` and `rwkv6qwen2`.
//!
//! - [`RwkvMetal`] describes the model: launches of its weights and the
//!   vectors between them, borrowed from the engine.
//! - [`RwkvDevice`] is one sequence's state: in every layer the last token's
//!   normed rows and a matrix a head, all in single precision.
//! - [`run_batch`] encodes one batch, a prompt's ubatch or one token.
//! - [`kernels`] holds the ops of its own, [`kernels6`] those of RWKV-6's time
//!   mix. The matrix products and the RMS norms without a bias are the crate's.
//!
//! The state the next batch reads is written beside the one this batch reads,
//! and becomes the sequence's only once the device has finished without an
//! error.

mod kernels;
mod kernels6;
mod run;
#[cfg(test)]
mod tests;
#[cfg(test)]
mod tests6;

use std::sync::Arc;

use crate::bind::Dev;
use crate::gdn_prefill::cols_of;
use crate::gpu::{shared_metal, MetalError, MulMmSgLaunch};

pub use run::run_batch;

/// A head's width. `kernel_rwkv_wkv7_f32` and `kernel_rwkv_wkv6_f32` have it
/// built in and take a model of any other for one of this. ggml-metal has no
/// gated linear attention, and this crate's has the same width.
pub const HEAD_SIZE: usize = 64;
/// The group norm's epsilon (`rwkv7-base.cpp:121`, `rwkv6-base.cpp:165`).
const GROUP_EPS: f32 = 64e-5;

type Buffer = objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>>;

/// A norm of a whole row.
#[derive(Clone, Copy)]
pub struct NormMetal<'a> {
    pub weight: &'a Arc<[f32]>,
    pub bias: Option<&'a Arc<[f32]>>,
    /// A LayerNorm, which has a bias; an RMS norm otherwise.
    pub centred: bool,
}

/// `up @ f(down @ x)`, and a bias where the graph adds one.
pub struct LowRankMetal<'a> {
    pub down: MulMmSgLaunch<'a>,
    pub up: MulMmSgLaunch<'a>,
    pub bias: Option<&'a Arc<[f32]>>,
}

/// A projection, and its bias where the file has one.
pub struct LinearMetal<'a> {
    pub weight: MulMmSgLaunch<'a>,
    pub bias: Option<&'a Arc<[f32]>>,
}

/// Which recurrence RWKV-6's time mix has, and what goes with it.
pub enum Recurrence<'a> {
    /// `rwkv6`: `time_mix_first` and the norm over each head, with a SiLU gate.
    Wkv6 {
        first: &'a Arc<[f32]>,
        group_norm: [&'a Arc<[f32]>; 2],
    },
    /// `rwkv6qwen2`: the gated linear attention, with a sigmoid gate.
    GatedLinear,
}

/// One layer's time mix in RWKV-6.
pub struct TimeMix6Metal<'a> {
    pub lerp_x: &'a Arc<[f32]>,
    /// `[5 * rank][n_embd]`.
    pub mix_down: MulMmSgLaunch<'a>,
    /// `[5][n_embd][rank]`.
    pub mix_up: &'a Arc<[f32]>,
    /// A row each for the decay, the key, the value, the receptance and the
    /// gate.
    pub lerp: &'a Arc<[f32]>,
    pub decay: LowRankMetal<'a>,
    /// As wide as the heads of keys and values.
    pub key: LinearMetal<'a>,
    pub value: LinearMetal<'a>,
    pub receptance: LinearMetal<'a>,
    pub gate: MulMmSgLaunch<'a>,
    pub output: MulMmSgLaunch<'a>,
    pub recurrence: Recurrence<'a>,
}

/// A layer's time mix, of either version.
pub enum TimeMetal<'a> {
    Rwkv6(Box<TimeMix6Metal<'a>>),
    Rwkv7(Box<TimeMixMetal<'a>>),
}

/// One layer's time mix in RWKV-7.
pub struct TimeMixMetal<'a> {
    /// A row each for the receptance, the decay, the key, the value, the
    /// learning rate and, where there is one, the gate.
    pub lerp: &'a Arc<[f32]>,
    pub receptance: MulMmSgLaunch<'a>,
    pub key: MulMmSgLaunch<'a>,
    pub value: MulMmSgLaunch<'a>,
    pub output: MulMmSgLaunch<'a>,
    pub decay: LowRankMetal<'a>,
    pub learning_rate: LowRankMetal<'a>,
    /// `None` in the first layer alone.
    pub first_value: Option<LowRankMetal<'a>>,
    pub gate: Option<LowRankMetal<'a>>,
    pub k_k: &'a Arc<[f32]>,
    pub k_a: &'a Arc<[f32]>,
    pub r_k: &'a Arc<[f32]>,
    /// The weight and the bias of the norm over each head.
    pub group_norm: Option<[&'a Arc<[f32]>; 2]>,
}

/// What follows the time mix in a layer.
pub enum FfnMetal<'a> {
    /// `value @ relu(key @ mixed)^2`, `mixed` with the token before, and in
    /// RWKV-6 times `sigmoid(receptance @ mixed)`, mixed by its own weights.
    ChannelMix {
        lerp: &'a Arc<[f32]>,
        key: MulMmSgLaunch<'a>,
        value: MulMmSgLaunch<'a>,
        receptance: Option<(&'a Arc<[f32]>, MulMmSgLaunch<'a>)>,
    },
    /// `down @ (silu(gate @ x) * (up @ x))`.
    Gated {
        gate: MulMmSgLaunch<'a>,
        up: MulMmSgLaunch<'a>,
        down: MulMmSgLaunch<'a>,
    },
}

pub struct LayerMetal<'a> {
    pub time_norm: NormMetal<'a>,
    pub time: TimeMetal<'a>,
    pub ffn_norm: NormMetal<'a>,
    pub ffn: FfnMetal<'a>,
}

/// The model as the device runs it.
pub struct RwkvMetal<'a> {
    pub n_embd: usize,
    /// Of a head, which has to be [`HEAD_SIZE`].
    pub head_size: usize,
    /// Of every norm but the time mix's group norm.
    pub eps: f32,
    /// Layers after which the stream is halved; 0 is never.
    pub rescale_every: usize,
    /// The embedding's own norm, where the model has one.
    pub tok_norm: Option<NormMetal<'a>>,
    pub layers: Vec<LayerMetal<'a>>,
    pub output_norm: NormMetal<'a>,
    pub output: MulMmSgLaunch<'a>,
}

impl NormMetal<'_> {
    fn fits(&self, d: usize) -> bool {
        self.weight.len() == d
            && self.bias.is_none_or(|b| b.len() == d)
            && (self.bias.is_some() || !self.centred)
    }
}

fn shaped(m: &MulMmSgLaunch<'_>, from: usize, to: usize) -> bool {
    cols_of(m) == from && m.rows == to
}

impl LowRankMetal<'_> {
    fn fits(&self, d: usize, bias: bool) -> bool {
        cols_of(&self.down) == d
            && shaped(&self.up, self.down.rows, d)
            && self.bias.is_some() == bias
            && self.bias.is_none_or(|b| b.len() == d)
    }
}

impl LinearMetal<'_> {
    fn fits(&self, from: usize, to: usize) -> bool {
        shaped(&self.weight, from, to) && self.bias.is_none_or(|b| b.len() == to)
    }
}

impl TimeMix6Metal<'_> {
    /// The rank of a mix's low-rank term.
    fn rank(&self) -> usize {
        self.mix_down.rows / 5
    }

    /// How many heads in a row read one of keys and values.
    fn kv_repeat(&self, d: usize) -> usize {
        d / self.key.weight.rows
    }

    fn fits(&self, d: usize) -> bool {
        let (down, kv) = (&self.mix_down, self.key.weight.rows);
        cols_of(down) == d
            && down.rows > 0
            && down.rows.is_multiple_of(5)
            && self.mix_up.len() == down.rows * d
            && self.lerp_x.len() == d
            && self.lerp.len() == 5 * d
            && self.decay.fits(d, true)
            && kv > 0
            && kv.is_multiple_of(HEAD_SIZE)
            && d.is_multiple_of(kv)
            && self.key.fits(d, kv)
            && self.value.fits(d, kv)
            && self.receptance.fits(d, d)
            && shaped(&self.gate, d, d)
            && shaped(&self.output, d, d)
            && match &self.recurrence {
                // One a head, as upstream's `rwkv6` has.
                Recurrence::Wkv6 { first, group_norm } => {
                    kv == d && first.len() == d && group_norm.iter().all(|v| v.len() == d)
                }
                Recurrence::GatedLinear => true,
            }
    }
}

impl TimeMixMetal<'_> {
    fn fits(&self, d: usize) -> bool {
        let mixes = 5 + usize::from(self.gate.is_some());
        let square = [&self.receptance, &self.key, &self.value, &self.output];
        // A file without a gate may have its mix, which nothing reads.
        self.lerp.len().is_multiple_of(d)
            && self.lerp.len() >= mixes * d
            && square.iter().all(|m| shaped(m, d, d))
            && self.decay.fits(d, true)
            && self.learning_rate.fits(d, true)
            && self.first_value.as_ref().is_none_or(|l| l.fits(d, true))
            && self.gate.as_ref().is_none_or(|l| l.fits(d, false))
            && [self.k_k, self.k_a, self.r_k].iter().all(|v| v.len() == d)
            && self
                .group_norm
                .is_none_or(|n| n.iter().all(|v| v.len() == d))
    }
}

impl FfnMetal<'_> {
    fn fits(&self, d: usize) -> bool {
        match self {
            Self::ChannelMix {
                lerp,
                key,
                value,
                receptance,
            } => {
                let other = receptance.as_ref();
                lerp.len() == d
                    && cols_of(key) == d
                    && shaped(value, key.rows, d)
                    && other.is_none_or(|(l, m)| l.len() == d && shaped(m, d, d))
            }
            Self::Gated { gate, up, down } => {
                cols_of(gate) == d && shaped(up, d, gate.rows) && shaped(down, gate.rows, d)
            }
        }
    }

    /// Rows of the token before that the layer keeps, with the time mix's.
    fn kept(&self) -> usize {
        match self {
            Self::ChannelMix { .. } => 2,
            Self::Gated { .. } => 1,
        }
    }
}

impl RwkvMetal<'_> {
    fn heads(&self) -> usize {
        self.n_embd / HEAD_SIZE
    }

    /// Whether every width agrees with every other and with what the kernels
    /// serve. A model that passes is not refused later: the run itself only
    /// fails to allocate or to compile.
    pub fn check(&self) -> Result<(), MetalError> {
        let ok = |ok: bool, why: &'static str| match ok {
            true => Ok(()),
            false => Err(MetalError::Unsupported(why)),
        };
        let d = self.n_embd;
        // ggml-metal's own recurrences have this width and no other.
        let own = |l: &LayerMetal<'_>| matches!(&l.time, TimeMetal::Rwkv6(t) if matches!(t.recurrence, Recurrence::GatedLinear));
        ok(
            self.head_size == HEAD_SIZE,
            match self.layers.iter().any(own) {
                true => {
                    "`wkv.head_size` is not 64, the one width Frink's gated linear attention has"
                }
                false => "`wkv.head_size` is not 64, the one width ggml-metal's recurrence has",
            },
        )?;
        ok(
            d > 0 && d.is_multiple_of(HEAD_SIZE) && !self.layers.is_empty(),
            "a model without heads or layers",
        )?;
        for (il, l) in self.layers.iter().enumerate() {
            ok(
                l.time_norm.fits(d) && l.ffn_norm.fits(d),
                "the norms' widths",
            )?;
            let (fits, first) = match &l.time {
                TimeMetal::Rwkv6(t) => (t.fits(d), il > 0),
                TimeMetal::Rwkv7(t) => (t.fits(d), t.first_value.is_some()),
            };
            ok(fits, "the time mix's shape")?;
            ok(
                first == (il > 0),
                "a mix with the first value on the wrong layer",
            )?;
            ok(l.ffn.fits(d), "the feed-forward's shape")?;
        }
        ok(
            self.tok_norm.is_none_or(|n| n.fits(d))
                && self.output_norm.fits(d)
                && cols_of(&self.output) == d,
            "the widths of the model's ends",
        )
    }
}

/// One layer's history. Of the pairs, [`RwkvDevice::side`] is what the next
/// batch reads, and the other is where it writes.
struct LayerDevice {
    /// `[1 or 2][n_embd]`: the last token's normed row, of the time mix and
    /// of a channel mix.
    kept: [Buffer; 2],
    /// `[heads][HEAD_SIZE][HEAD_SIZE]`.
    matrices: [Buffer; 2],
}

/// One sequence's state on the device.
pub struct RwkvDevice {
    side: usize,
    layers: Vec<LayerDevice>,
}

// SAFETY: the buffers are shared-storage `MTLBuffer`s, which any thread
// may use; the state is behind `&mut` for the length of a batch, which
// waits for its command buffer before giving it back.
unsafe impl Send for RwkvDevice {}
// SAFETY: as above; `&RwkvDevice` reaches no buffer's contents.
unsafe impl Sync for RwkvDevice {}

impl RwkvDevice {
    /// An empty sequence of `model`, which has passed [`RwkvMetal::check`].
    pub fn new(model: &RwkvMetal<'_>) -> Result<Self, MetalError> {
        let device = &shared_metal()?.device;
        let d = model.n_embd;
        let layers = model.layers.iter().map(|l| {
            Ok(LayerDevice {
                kept: zeros(device, l.ffn.kept() * d)?,
                matrices: zeros(device, d * HEAD_SIZE)?,
            })
        });
        Ok(Self {
            side: 0,
            layers: layers.collect::<Result<_, MetalError>>()?,
        })
    }
}

fn zeros(device: &Dev, n: usize) -> Result<[Buffer; 2], MetalError> {
    let zeros = vec![0.0f32; n];
    let one = || crate::host_copy::upload(device, &zeros);
    Ok([one()?, one()?])
}
