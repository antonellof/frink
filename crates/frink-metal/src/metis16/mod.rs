//! Metis 1.6 whole on the device, one command buffer and one wait a batch
//! (#1212).
//!
//! - [`Metis16Metal`] describes the model: launches of its weights and the
//!   small vectors between them, borrowed from the engine. Its layers are
//!   the stored ones, run [`Metis16Metal::passes`] times over.
//! - [`Metis16Device`] is one sequence's state: for every layer of every
//!   pass its K and V rows or Mamba-2's two states.
//! - [`run_batch`] encodes one batch, a prompt's ubatch or one token.
//! - [`kernels`] holds the ops of the depth memory, of the router and of the
//!   continuation. The streams are `crate::streams`', the attention past its
//!   queries, keys and values is `crate::gdn_prefill_attn`'s, Mamba-2 is
//!   `crate::ssm_decode`'s, and the experts' products are `crate::gpu`'s.
//!
//! The memory of a token's way through the layers is the batch's own. What a
//! sequence carries is written beside what the batch reads, and becomes the
//! sequence's only once the device has finished without an error: a row of K
//! and V behind the last, and Mamba-2's states, which are advanced in place,
//! in a copy.

mod kernels;
mod run;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::attn::{MetalKvBuffers, MetalKvDtype};
use crate::bind::Dev;
use crate::gdn_prefill::cols_of;
use crate::gdn_prefill_attn::PrefillAttnBlock;
use crate::gpu::{shared_metal, MetalError, MoePackedQ4, MulMmSgLaunch};
use crate::routed_log::RoutedSlot;
use crate::ssm_decode::Mamba2Weights;
use crate::streams::MOST_STREAMS;
pub use crate::zaya1::AffineMetal;

pub use run::run_batch;

/// Rows a new sequence has room for.
const FIRST_CAPACITY: usize = 256;

type Buffer = objc2::rc::Retained<objc2::runtime::ProtocolObject<dyn objc2_metal::MTLBuffer>>;

/// Where a sublayer sits in the streams.
pub struct SiteMetal<'a> {
    pub norm: &'a Arc<[f32]>,
    /// A pass' constants, `[read | write | mix]`, the weight of stream `src`
    /// in stream `dst` at `dst + streams * src` of the last.
    pub tables: &'a [Arc<[f32]>],
}

/// The attention, whose fused projection has a low-rank term.
pub struct AttentionMetal<'a> {
    /// `q`, `k` and `v` are the rows of `qkv`. Nothing runs them: they tell
    /// the widths.
    pub attn: PrefillAttnBlock<'a>,
    pub n_kv: usize,
    pub head_dim: usize,
    pub qkv: MulMmSgLaunch<'a>,
    pub lora_down: MulMmSgLaunch<'a>,
    pub lora_up: MulMmSgLaunch<'a>,
    /// What the low-rank term counts for, one a pass.
    pub gates: &'a [f32],
}

pub enum MixerMetal<'a> {
    Attention(Box<AttentionMetal<'a>>),
    Mamba2(Box<Mamba2Weights<'a, MulMmSgLaunch<'a>>>),
}

/// The experts, all in a latent width, and what picks them.
pub struct FeatureMoeMetal<'a> {
    pub down: MulMmSgLaunch<'a>,
    /// Over `[latent | features]`.
    pub router: AffineMetal<'a>,
    /// Added to the logits to choose by.
    pub selection_bias: &'a Arc<[f32]>,
    pub used: usize,
    pub experts: MoePackedQ4<'a>,
    /// `[experts][features]`.
    pub identity: &'a Arc<[f32]>,
    /// The shared expert's gate, up and down.
    pub shared: [MulMmSgLaunch<'a>; 3],
    pub up: MulMmSgLaunch<'a>,
    /// Where the layer's choices go when somebody wants them.
    pub report: Option<RoutedSlot<'a>>,
}

pub struct LayerMetal<'a> {
    pub mixer: MixerMetal<'a>,
    pub mixer_site: SiteMetal<'a>,
    pub moe: FeatureMoeMetal<'a>,
    pub ffn_site: SiteMetal<'a>,
}

/// Products of up to four inputs, summed with one bias.
pub struct JoinedMetal<'a> {
    pub parts: [MulMmSgLaunch<'a>; 4],
    pub b: &'a Arc<[f32]>,
}

/// The depth memory.
pub struct MemoryMetal<'a> {
    pub state_write: MulMmSgLaunch<'a>,
    pub meta_write: MulMmSgLaunch<'a>,
    /// A row an entry.
    pub entry_bias: &'a Arc<[f32]>,
    pub query: AffineMetal<'a>,
    pub key: AffineMetal<'a>,
    pub value: AffineMetal<'a>,
    pub out: AffineMetal<'a>,
    /// `[streams][n_embd]` and `[streams]`.
    pub gate: &'a Arc<[f32]>,
    pub gate_b: &'a Arc<[f32]>,
    pub route: JoinedMetal<'a>,
}

pub struct ContinuationMetal<'a> {
    pub hidden: JoinedMetal<'a>,
    pub output: AffineMetal<'a>,
    /// What its logit is held within, on either side.
    pub limit: f32,
}

/// The model as the device runs it.
pub struct Metis16Metal<'a> {
    pub n_embd: usize,
    pub rms_eps: f32,
    pub passes: usize,
    /// `[streams][n_embd]`: what sets the streams apart.
    pub starts: &'a Arc<[f32]>,
    /// `1 / streams` for each: the weights of their mean.
    pub even: &'a Arc<[f32]>,
    pub layers: Vec<LayerMetal<'a>>,
    pub memory: MemoryMetal<'a>,
    pub continuation: ContinuationMetal<'a>,
    pub output_norm: &'a Arc<[f32]>,
    pub output: MulMmSgLaunch<'a>,
}

fn is(m: &MulMmSgLaunch<'_>, from: usize, to: usize) -> bool {
    cols_of(m) == from && m.rows == to
}

impl SiteMetal<'_> {
    fn fits(&self, d: usize, s: usize, passes: usize) -> bool {
        self.norm.len() == d
            && self.tables.len() == passes
            && self.tables.iter().all(|t| t.len() == s * (2 + s))
    }
}

impl AttentionMetal<'_> {
    /// Channels of a token's queries, and of its keys or its values.
    fn widths(&self) -> (usize, usize) {
        (self.attn.n_heads * self.head_dim, self.n_kv * self.head_dim)
    }

    fn fits(&self, d: usize, passes: usize) -> Result<bool, MetalError> {
        let (q, k) = self.widths();
        if q == 0 || k == 0 {
            return Ok(false);
        }
        let kv =
            MetalKvBuffers::with_capacity_dtype(self.n_kv, self.head_dim, 1, MetalKvDtype::F16)?;
        let plain = !self.attn.q_gate
            && self.attn.value_anchor.is_none()
            && self.attn.fold_x.is_none()
            && !self.attn.extras.encodes_anything();
        Ok(plain
            && self.attn.is_supported(d, &kv, 1, 0)
            && is(&self.qkv, d, q + 2 * k)
            && is(&self.lora_down, d, cols_of(&self.lora_up))
            && self.lora_up.rows == q + 2 * k
            && self.gates.len() == passes)
    }
}

impl FeatureMoeMetal<'_> {
    fn latent(&self) -> usize {
        self.down.rows
    }

    fn fits(&self, d: usize, route: usize) -> bool {
        let (z, e) = (self.latent(), self.experts.n_experts);
        let [gate, up, down] = &self.shared;
        is(&self.down, d, z)
            && self.router.fits(z + route, e)
            && self.selection_bias.len() == e
            && self.identity.len() == e * route
            && (1..=e).contains(&self.used)
            && is(gate, z, down.cols())
            && is(up, z, gate.rows)
            && down.rows == z
            && is(&self.up, z, d)
    }
}

impl JoinedMetal<'_> {
    fn fits(&self, d: usize, route: usize) -> bool {
        let from = [d, d, d, route];
        let parts = self.parts.iter().zip(from);
        self.b.len() == route && parts.into_iter().all(|(m, from)| is(m, from, route))
    }
}

impl MemoryMetal<'_> {
    /// Width of an entry's key and value, and of the features.
    fn widths(&self) -> (usize, usize) {
        (self.query.b.len(), self.route.b.len())
    }

    fn fits(&self, d: usize, s: usize, entries: usize) -> bool {
        let (m, route) = self.widths();
        m > 0
            && is(&self.state_write, d, m)
            && is(&self.meta_write, route + 3, m)
            && self.entry_bias.len() == entries * m
            && self.query.fits(d, m)
            && self.key.fits(m, m)
            && self.value.fits(m, m)
            && self.out.fits(m, d)
            && self.gate.len() == s * d
            && self.gate_b.len() == s
            && self.route.fits(d, route)
    }
}

impl Metis16Metal<'_> {
    fn streams(&self) -> usize {
        self.even.len()
    }

    /// Entries a token's memory has in the end: one an attention layer and
    /// one a pass.
    fn entries(&self) -> usize {
        let attention = |l: &&LayerMetal<'_>| matches!(l.mixer, MixerMetal::Attention(_));
        self.passes * (self.layers.iter().filter(attention).count() + 1)
    }

    /// Whether every width agrees with every other and with what the
    /// kernels serve. A model that passes is not refused later: the run
    /// itself only fails to allocate or to compile.
    pub fn check(&self) -> Result<(), MetalError> {
        let ok = |ok: bool, why: &'static str| match ok {
            true => Ok(()),
            false => Err(MetalError::Unsupported(why)),
        };
        let (d, s, route) = (self.n_embd, self.streams(), self.memory.widths().1);
        ok(s <= MOST_STREAMS, "more than 8 residual streams")?;
        ok(
            d > 0 && s > 0 && self.starts.len() == s * d,
            "the streams' widths",
        )?;
        ok(
            self.passes > 0 && !self.layers.is_empty(),
            "a model without layers",
        )?;
        for l in &self.layers {
            ok(
                l.mixer_site.fits(d, s, self.passes) && l.ffn_site.fits(d, s, self.passes),
                "the streams' constants",
            )?;
            match &l.mixer {
                MixerMetal::Attention(a) => ok(a.fits(d, self.passes)?, "the attention's shape")?,
                MixerMetal::Mamba2(w) => ok(
                    w.fits() && cols_of(&w.in_proj) == d && w.out_proj.rows == d,
                    "the Mamba-2 layer's shape",
                )?,
            }
            ok(l.moe.fits(d, route), "the router's or the experts' shape")?;
            let e = &l.moe.experts;
            ok(
                (1..=1024).contains(&e.n_experts)
                    && e.hidden_rows == l.moe.latent()
                    && e.has_kernels(),
                "no Metal kernels for the experts' count or kind",
            )?;
        }
        ok(
            self.memory.fits(d, s, self.entries()),
            "the depth memory's shape",
        )?;
        let c = &self.continuation;
        ok(
            c.hidden.fits(d, route) && c.output.fits(route, 1),
            "the continuation's shape",
        )?;
        ok(
            self.output_norm.len() == d && cols_of(&self.output) == d,
            "the output's widths",
        )
    }
}

/// What one layer of one pass keeps of a sequence.
enum LayerDevice {
    Attention(MetalKvBuffers),
    /// The convolution's window and the scan's state. Of the pairs,
    /// [`Metis16Device::side`] is what the next batch reads, and the other is
    /// where it writes.
    Mamba2([[Buffer; 2]; 2]),
}

/// One sequence's state on the device, pass after pass.
pub struct Metis16Device {
    n_past: usize,
    side: usize,
    layers: Vec<LayerDevice>,
}

// SAFETY: the buffers are shared-storage `MTLBuffer`s, which any thread
// may use; the state is behind `&mut` for the length of a batch, which
// waits for its command buffer before giving it back.
unsafe impl Send for Metis16Device {}
// SAFETY: as above; `&Metis16Device` reaches no buffer's contents.
unsafe impl Sync for Metis16Device {}

impl Metis16Device {
    /// An empty sequence of `model`, which has passed
    /// [`Metis16Metal::check`].
    pub fn new(model: &Metis16Metal<'_>) -> Result<Self, MetalError> {
        let device = &shared_metal()?.device;
        let passes = (0..model.passes).flat_map(|_| &model.layers);
        let layers = passes.map(|l| {
            Ok(match &l.mixer {
                MixerMetal::Attention(a) => {
                    LayerDevice::Attention(MetalKvBuffers::with_capacity_dtype(
                        a.n_kv,
                        a.head_dim,
                        FIRST_CAPACITY,
                        MetalKvDtype::F16,
                    )?)
                }
                MixerMetal::Mamba2(w) => {
                    let [conv, ssm] = w.state_floats();
                    LayerDevice::Mamba2([zeros(device, conv)?, zeros(device, ssm)?])
                }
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
