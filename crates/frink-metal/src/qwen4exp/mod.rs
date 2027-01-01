//! Qwen4 (`qwen4exp`) whole on the device: every layer of a batch, a
//! prompt's ubatch or one decode token, in ONE command buffer with one
//! wait.
//!
//! - [`Qwen4expMetal`] describes the model: the crate's own blocks for the
//!   delta net ([`PrefillGdnBlock`]), the attention ([`PrefillAttnBlock`])
//!   and the feed-forward ([`PrefillFfnBlock`]), and the matrices of the
//!   parts only this graph has.
//! - [`Qwen4expDevice`] is one sequence's state: the delta nets' two
//!   recurrences, each full-attention layer's f16 K/V mirror and index
//!   keys, and the n-gram convolution's history.
//! - [`Qwen4expRun`] is one batch. The order of its calls is the engine's
//!   walk, the same one the host takes (ADR 0004).
//!
//! The host dequantizes the tokens' embedding rows and reads the rows of
//! the hashed n-gram table, which stays in the file; both are uploaded
//! before the command buffer is committed. Nothing else crosses but the
//! logits, the streams where an MTP block is to read them, and the two
//! recurrences where a batch may be taken back ([`DeviceCheckpoint`]).
//!
//! The matrix products are the crate's GEMMs, few-row and per-row kernels
//! by the batch's width (`crate::few_row`), the experts `mul_mm_id` and
//! `mul_mv_id`, the block-sparse attention `gqa_prefill` under
//! `AttnMask::blocks`. What only this graph has is in [`kernels`].

mod kernels;
mod run;
#[cfg(test)]
mod tests;

use crate::block_index::Own;
use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice};

use crate::attn::{MetalKvBuffers, MetalKvDtype};
use crate::gdn_prefill::{cols_of, PrefillFfnBlock, PrefillGdnBlock};
use crate::gdn_prefill_attn::PrefillAttnBlock;
use crate::gpu::{shared_metal, MetalError, MulMmSgLaunch};
use kernels::Blocks;

pub use run::{Answer, InputRows, Positions, Qwen4expRun, Wanted};

type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;

/// The gate that reduces the streams (`hc_*_{norm,down,up}`).
pub struct ReduceMetal<'a> {
    /// `[streams][n_embd]`.
    pub norm: &'a Arc<[f32]>,
    pub down: MulMmSgLaunch<'a>,
    pub up: MulMmSgLaunch<'a>,
}

/// The streams around one sublayer.
pub struct SiteMetal<'a> {
    pub reduce: ReduceMetal<'a>,
    /// `hc_*_inject`, `None` where `down` holds its rows after its own.
    pub inject: Option<MulMmSgLaunch<'a>>,
}

/// A full-attention layer's `indexer.*`.
pub struct IndexerMetal<'a> {
    /// Positions a block holds.
    pub block: usize,
    /// Blocks a token keeps.
    pub kept: usize,
    pub wq: MulMmSgLaunch<'a>,
    pub wk: MulMmSgLaunch<'a>,
    /// `[dim]` each.
    pub q_norm: &'a Arc<[f32]>,
    pub k_norm: &'a Arc<[f32]>,
}

impl IndexerMetal<'_> {
    fn blocks(&self) -> Blocks {
        let dim = self.k_norm.len();
        Blocks {
            block: self.block,
            kept: self.kept,
            heads: self.wq.rows / dim,
            dim,
            own: Own::Scored,
        }
    }
}

/// A layer's token mixer.
// One per layer and batch, borrowed: boxing the larger form would
// allocate per layer.
#[allow(clippy::large_enum_variant)]
pub enum MixerMetal<'a> {
    Linear(PrefillGdnBlock<'a>),
    /// The attention, its K/V geometry and the indexer of a sparse layer.
    /// The index keys turn as the attention's own.
    Full {
        attn: PrefillAttnBlock<'a>,
        n_head_kv: usize,
        head_dim: usize,
        indexer: Option<IndexerMetal<'a>>,
    },
}

pub struct LayerMetal<'a> {
    pub hc_attn: SiteMetal<'a>,
    pub mixer: MixerMetal<'a>,
    pub hc_ffn: SiteMetal<'a>,
    pub ffn: PrefillFfnBlock<'a>,
}

/// What one layer adds from the hashed n-gram table (`ple_*`).
pub struct PleMetal<'a> {
    pub key: MulMmSgLaunch<'a>,
    pub value: MulMmSgLaunch<'a>,
    /// `[streams][n_embd]` each.
    pub key_norm: &'a Arc<[f32]>,
    pub query_norm: &'a Arc<[f32]>,
    pub conv_norm: &'a Arc<[f32]>,
    /// `[streams * n_embd][kernel]`, the oldest tap first.
    pub conv: &'a Arc<[f32]>,
    /// Tokens between two taps.
    pub dilation: usize,
}

impl PleMetal<'_> {
    fn kernel(&self) -> usize {
        self.conv.len() / self.conv_norm.len()
    }

    /// Floats of the convolution's history.
    fn history(&self) -> usize {
        (self.kernel() - 1) * self.dilation * self.conv_norm.len()
    }
}

/// The model as the run takes it.
pub struct Qwen4expMetal<'a> {
    pub streams: usize,
    pub n_embd: usize,
    pub eps: f32,
    /// `nextn.eh_proj` of an MTP block, whose input is [`InputRows::Pairs`].
    pub pair: Option<MulMmSgLaunch<'a>>,
    pub layers: Vec<LayerMetal<'a>>,
    pub ple: Option<PleMetal<'a>>,
    /// The output's reduction, and `output` or the tied embedding.
    pub head: ReduceMetal<'a>,
    pub output: MulMmSgLaunch<'a>,
}

impl Qwen4expMetal<'_> {
    fn width(&self) -> usize {
        self.streams * self.n_embd
    }

    fn check_reduce(&self, r: &ReduceMetal<'_>, rest: usize) -> bool {
        let width = self.width();
        r.norm.len() == width
            && cols_of(&r.down) == width
            && r.up.rows == width
            && r.down.rows == cols_of(&r.up) + rest
    }

    fn check_site(&self, s: &SiteMetal<'_>) -> bool {
        match &s.inject {
            None => self.check_reduce(&s.reduce, self.streams),
            Some(i) => {
                self.check_reduce(&s.reduce, 0)
                    && i.rows == self.streams
                    && cols_of(i) == self.width()
            }
        }
    }

    /// Whether `at` places each of `n` rows after `held` and each block
    /// they finish, band by band.
    fn placed(&self, held: usize, n: usize, at: &Positions<'_>) -> bool {
        self.layers.iter().all(|l| match &l.mixer {
            MixerMetal::Linear(_) => true,
            MixerMetal::Full {
                attn,
                head_dim,
                indexer,
                ..
            } => {
                let finished = |ix: &IndexerMetal<'_>| (held + n) / ix.block - held / ix.block;
                at.rows.len() == n
                    && at.band_stream.len()
                        == crate::rope_positions::rope_bands(attn.rope, *head_dim)
                    && indexer
                        .as_ref()
                        .is_none_or(|ix| at.blocks.len() == finished(ix))
            }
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
        if let Some(p) = &self.pair {
            ok(
                p.rows == d && cols_of(p) == 2 * d,
                "the MTP block's input projection",
            )?;
        }
        for l in &self.layers {
            ok(
                self.check_site(&l.hc_attn) && self.check_site(&l.hc_ffn),
                "the hyper-connections' widths",
            )?;
            match &l.mixer {
                MixerMetal::Linear(g) => ok(g.is_supported(d), "the gated delta net's shape")?,
                MixerMetal::Full {
                    attn,
                    n_head_kv,
                    head_dim,
                    indexer,
                } => {
                    let kv = MetalKvBuffers::with_capacity_dtype(
                        *n_head_kv,
                        *head_dim,
                        1,
                        MetalKvDtype::F16,
                    )?;
                    ok(attn.is_supported(d, &kv, 1, 0), "the attention's shape")?;
                    ok(
                        attn.layer_rope.is_some(),
                        "an attention layer with no rotation",
                    )?;
                    if let Some(ix) = indexer {
                        let b = ix.blocks();
                        ok(
                            b.block > 0
                                && b.kept > 0
                                && b.heads * b.dim == ix.wq.rows
                                && ix.q_norm.len() == b.dim
                                && ix.wk.rows == b.dim
                                && cols_of(&ix.wq) == d
                                && cols_of(&ix.wk) == d,
                            "the indexer's shape",
                        )?;
                    }
                }
            }
            ok(l.ffn.fits(d), "the feed-forward's shape")?;
        }
        if let Some(p) = &self.ple {
            let width = self.width();
            ok(
                [p.key_norm, p.query_norm, p.conv_norm]
                    .iter()
                    .all(|n| n.len() == width)
                    && p.conv.len().is_multiple_of(width)
                    && p.key.rows == width
                    && p.value.rows == d
                    && cols_of(&p.key) == d
                    && cols_of(&p.value) == d
                    && p.dilation > 0,
                "the n-gram embedding's widths",
            )?;
            ok(
                (2..=8).contains(&p.kernel()),
                "an n-gram convolution of other than 2 to 8 taps",
            )?;
        }
        ok(
            self.check_reduce(&self.head, 0) && cols_of(&self.output) == d,
            "the output's widths",
        )
    }
}

/// One layer's history.
enum LayerDevice {
    Linear {
        ssm: Buf,
        conv: Buf,
    },
    Full {
        kv: MetalKvBuffers,
        /// A sparse layer's index keys, one head of the indexer's width:
        /// row `p` of `k` is position `p`'s raw key, row `b` of `v` the
        /// finished block `b`'s. One store, so both grow with the K/V.
        index: Option<MetalKvBuffers>,
    },
}

/// One sequence's state on the device.
pub struct Qwen4expDevice {
    /// Rows held. Where they are for the rotation comes with each batch
    /// ([`Positions`]).
    n_past: usize,
    layers: Vec<LayerDevice>,
    /// The n-gram convolution's last inputs.
    history: Option<Buf>,
}

/// Every delta net's state and the n-gram convolution's history, copied.
pub struct DeviceCheckpoint(Vec<Vec<f32>>);

fn read_all(buf: &Buf) -> Vec<f32> {
    crate::host_copy::read(buf, buf.length() / size_of::<f32>())
}

// SAFETY: the buffers are shared-storage `MTLBuffer`s, which any thread
// may use; the state is behind `&mut` for the length of a run, and a run
// waits for its command buffer before giving it back.
unsafe impl Send for Qwen4expDevice {}
// SAFETY: as above; `&Qwen4expDevice` reaches no buffer's contents.
unsafe impl Sync for Qwen4expDevice {}

/// Positions a sequence's stores hold before they first grow.
const FIRST_CAPACITY: usize = 256;

fn zeros(device: &Retained<ProtocolObject<dyn MTLDevice>>, n: usize) -> Result<Buf, MetalError> {
    crate::attn::upload_f32(device, &vec![0.0; n])
}

impl Qwen4expDevice {
    /// An empty sequence of `model`, which has passed
    /// [`Qwen4expMetal::check`].
    pub fn new(model: &Qwen4expMetal<'_>) -> Result<Self, MetalError> {
        let device = &shared_metal()?.device;
        let store = |heads, dim| {
            MetalKvBuffers::with_capacity_dtype(heads, dim, FIRST_CAPACITY, MetalKvDtype::F16)
        };
        let layers = model.layers.iter().map(|l| {
            Ok(match &l.mixer {
                MixerMetal::Linear(g) => LayerDevice::Linear {
                    ssm: {
                        let s = g.shape;
                        zeros(device, s.n_v_heads * s.head_dim * s.head_dim)?
                    },
                    conv: zeros(device, g.head.conv_state_len())?,
                },
                MixerMetal::Full {
                    n_head_kv,
                    head_dim,
                    indexer,
                    ..
                } => LayerDevice::Full {
                    kv: store(*n_head_kv, *head_dim)?,
                    index: match indexer {
                        Some(ix) => Some(store(1, ix.k_norm.len())?),
                        None => None,
                    },
                },
            })
        });
        Ok(Self {
            n_past: 0,
            layers: layers.collect::<Result<_, MetalError>>()?,
            history: match &model.ple {
                Some(p) => Some(zeros(device, p.history())?),
                None => None,
            },
        })
    }

    /// What of the sequence [`Self::cut`] cannot take back. No run is in
    /// flight: each waits for its command buffer.
    pub fn checkpoint(&self) -> DeviceCheckpoint {
        DeviceCheckpoint(self.recurrences().map(read_all).collect())
    }

    /// Puts back what [`Self::checkpoint`] copied. [`Self::cut`] takes the
    /// rest of the sequence to where it was.
    pub fn restore(&mut self, at: &DeviceCheckpoint) {
        for (buf, was) in self.recurrences().zip(&at.0) {
            crate::host_copy::write(buf, was);
        }
    }

    /// Leaves the first `len` positions of the full-attention layers. An
    /// indexer's finished blocks past them are written again as they fill.
    pub fn cut(&mut self, len: usize) {
        self.stores().for_each(|s| s.seq_len = len);
        self.n_past = len;
    }

    fn recurrences(&self) -> impl Iterator<Item = &Buf> {
        let layers = self.layers.iter().flat_map(|l| match l {
            LayerDevice::Linear { ssm, conv } => [Some(ssm), Some(conv)],
            LayerDevice::Full { .. } => [None, None],
        });
        layers.flatten().chain(&self.history)
    }

    fn stores(&mut self) -> impl Iterator<Item = &mut MetalKvBuffers> {
        self.layers
            .iter_mut()
            .flat_map(|l| match l {
                LayerDevice::Linear { .. } => [None, None],
                LayerDevice::Full { kv, index } => [Some(kv), index.as_mut()],
            })
            .flatten()
    }
}
