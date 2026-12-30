//! GLM-5.3-Flash (`glm5-next`) whole on the device: every layer of a
//! batch, a prompt's ubatch or one decode token, in ONE command buffer
//! with one wait.
//!
//! - [`Glm5NextMetal`] describes the model: the crate's own feed-forward
//!   block ([`PrefillFfnBlock`]) and the matrices of the parts only this
//!   graph has.
//! - [`Glm5NextDevice`] is one sequence's state: the delta nets' two
//!   recurrences, each latent-attention layer's f16 latents, and its
//!   indexer's f16 keys.
//! - [`Glm5NextRun`] is one batch. The order of its calls is the engine's
//!   walk, the same one the host takes (ADR 0004).
//!
//! The host dequantizes the tokens' embedding rows, uploaded before the
//! command buffer is committed. Nothing else crosses but the logits.
//!
//! The matrix products are the crate's GEMMs, few-row and per-row kernels
//! by the batch's width (`crate::few_row`); those of a matrix a head
//! (`attn_k_b`, `attn_v_b`) are the routed experts' id kernels, every head
//! an expert every token takes ([`HeadsMetal`]). The delta rule is
//! `crate::gdn_chunk`'s with a decay a channel, the attention
//! `gqa_prefill`'s with the latents bound as K and as V, and the choice of
//! blocks `crate::block_index`'s. What only this graph has is in
//! [`kernels`].

mod kernels;
mod run;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use crate::block_index::Blocks;
use crate::gdn::{DeltaShape, HeadMapKind};
use crate::gdn_prefill::{cols_of, PrefillFfnBlock};
use crate::gpu::{
    moe_packed_mul_mv_id_supported, moe_x_stride, mul_mm_id_meta, shared_metal, MetalError,
    MulMmSgLaunch,
};
use kernels::{MIX, STREAMS};

pub use run::Glm5NextRun;

type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;

/// One sublayer's hyper-connection (`hc_{attn,ffn}_{fn,base,scale}`) and
/// its norm.
pub struct SiteMetal<'a> {
    pub fun: MulMmSgLaunch<'a>,
    /// `[24]`.
    pub base: &'a Arc<[f32]>,
    /// The scales of the pre gates, the post gates and the mix.
    pub scale: [f32; 3],
    /// `attn_norm` or `ffn_norm`, `[n_embd]`.
    pub norm: &'a Arc<[f32]>,
}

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

/// A matrix a head, side by side: `[heads][rows][cols]`.
pub struct HeadsMetal<'a> {
    pub weights: &'a [u8],
    pub kind: &'static str,
    pub heads: usize,
    /// Rows of one head's.
    pub rows: usize,
    /// What each head's product is multiplied by.
    pub scales: Option<&'a [f32]>,
}

impl HeadsMetal<'_> {
    fn stride(&self) -> usize {
        self.weights.len() / self.heads
    }

    fn row_bytes(&self) -> usize {
        self.stride() / self.rows
    }

    fn cols(&self) -> usize {
        moe_x_stride(self.row_bytes(), self.kind).map_or(0, |c| c as usize)
    }

    /// Whether the plane is `heads` matrices of `rows` by `cols` of a kind
    /// both id kernels have.
    fn fits(&self, heads: usize, rows: usize, cols: usize) -> bool {
        self.heads == heads
            && heads > 0
            && self.rows == rows
            && rows > 0
            && self.weights.len() == heads * rows * self.row_bytes()
            && self.cols() == cols
            && self.scales.is_none_or(|s| s.len() == heads)
            && moe_packed_mul_mv_id_supported(self.kind, self.kind, self.kind)
            && mul_mm_id_meta(self.kind).is_some()
    }
}

/// `indexer.*` and `indexer_compressor_*`.
pub struct IndexerMetal<'a> {
    /// Positions a block holds.
    pub block: usize,
    /// Blocks a token keeps.
    pub kept: usize,
    pub heads: usize,
    /// Reads the attention's `q_a`, normed.
    pub q_b: MulMmSgLaunch<'a>,
    pub k: MulMmSgLaunch<'a>,
    /// `[dim]` each.
    pub k_norm: &'a Arc<[f32]>,
    pub k_norm_bias: &'a Arc<[f32]>,
    pub k_norm_eps: f32,
    pub proj: MulMmSgLaunch<'a>,
    pub gate: MulMmSgLaunch<'a>,
    /// `[block][dim]`.
    pub ape: &'a Arc<[f32]>,
}

impl IndexerMetal<'_> {
    fn blocks(&self) -> Blocks {
        Blocks {
            block: self.block,
            kept: self.kept,
            heads: self.heads,
            dim: self.k_norm.len(),
        }
    }

    fn fits(&self, d: usize, q_lora: usize) -> bool {
        let b = self.blocks();
        b.block > 0
            && b.kept > 0
            && b.dim > 0
            && self.q_b.rows == b.heads * b.dim
            && cols_of(&self.q_b) == q_lora
            && self.proj.rows == b.heads
            && [&self.k, &self.gate].iter().all(|m| m.rows == b.dim)
            && [&self.k, &self.gate, &self.proj]
                .iter()
                .all(|m| cols_of(m) == d)
            && self.k_norm_bias.len() == b.dim
            && self.ape.len() == b.block * b.dim
    }
}

/// Latent attention: one normed latent a position, K and V both.
pub struct LatentMetal<'a> {
    pub n_head: usize,
    /// `attention.key_length_mla`, whose root the scores are divided by.
    pub k_head_dim: usize,
    pub q_a: MulMmSgLaunch<'a>,
    pub q_a_norm: &'a Arc<[f32]>,
    pub q_b: MulMmSgLaunch<'a>,
    pub kv_a: MulMmSgLaunch<'a>,
    pub kv_a_norm: &'a Arc<[f32]>,
    pub k_b: HeadsMetal<'a>,
    pub v_b: HeadsMetal<'a>,
    pub wo: MulMmSgLaunch<'a>,
    /// `None` reads what the last layer with one kept.
    pub indexer: Option<IndexerMetal<'a>>,
}

/// The widest latent the attention kernel has threadgroup memory for.
const MAX_LATENT: usize = 4096;

impl LatentMetal<'_> {
    fn latent(&self) -> usize {
        self.kv_a_norm.len()
    }

    fn fits(&self, d: usize) -> bool {
        let (nh, q_lora, latent) = (self.n_head, self.q_a_norm.len(), self.latent());
        self.q_a.rows == q_lora
            && cols_of(&self.q_a) == d
            && self.q_b.rows == nh * self.k_head_dim
            && cols_of(&self.q_b) == q_lora
            && self.kv_a.rows == latent
            && cols_of(&self.kv_a) == d
            && self.k_b.fits(nh, latent, self.k_head_dim)
            && self.v_b.fits(nh, self.v_b.rows, latent)
            && self.wo.rows == d
            && cols_of(&self.wo) == nh * self.v_b.rows
            && self.indexer.as_ref().is_none_or(|ix| ix.fits(d, q_lora))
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

    fn check_site(&self, s: &SiteMetal<'_>) -> bool {
        s.fun.rows == MIX
            && cols_of(&s.fun) == self.width()
            && s.base.len() == MIX
            && s.norm.len() == self.n_embd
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
        // The choice in force: a layer without an indexer reads the last.
        let mut chosen = false;
        for l in &self.layers {
            ok(
                self.check_site(&l.hc_attn) && self.check_site(&l.hc_ffn),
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
                MixerMetal::Latent(a) => {
                    ok(
                        a.latent() <= MAX_LATENT,
                        "attention.kv_lora_rank is above 4096",
                    )?;
                    ok(
                        a.fits(d),
                        "the latent attention's shape, or attn_k_b's or attn_v_b's kind",
                    )?;
                    chosen |= a.indexer.is_some();
                    ok(chosen, "a layer that shares an indexer before there is one")?;
                }
            }
            ok(l.ffn.fits(d), "the feed-forward's shape")?;
        }
        ok(
            self.output_norm.len() == d && cols_of(&self.output) == d,
            "the output's widths",
        )
    }
}

/// Positions a sequence's stores hold before they first grow.
const FIRST_CAPACITY: usize = 256;

/// f16 rows of one width, a row a position or a block, that grow.
struct RowStore {
    buf: Buf,
    width: usize,
    rows: usize,
}

impl RowStore {
    fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        width: usize,
        rows: usize,
    ) -> Result<Self, MetalError> {
        let buf = device
            .newBufferWithLength_options(width * rows * 2, MTLResourceOptions::StorageModeShared)
            .ok_or(MetalError::BufferAllocFailed)?;
        Ok(Self { buf, width, rows })
    }

    /// Makes room for `rows` rows, keeping the first `held`. No run may be
    /// in flight: each waits for its command buffer.
    fn reserve(
        &mut self,
        device: &ProtocolObject<dyn MTLDevice>,
        rows: usize,
        held: usize,
    ) -> Result<(), MetalError> {
        if rows <= self.rows {
            return Ok(());
        }
        let grown = Self::new(device, self.width, rows.next_power_of_two())?;
        let was = crate::host_copy::read::<u16>(&self.buf, held * self.width);
        crate::host_copy::write(&grown.buf, &was);
        *self = grown;
        Ok(())
    }
}

/// An indexer's history: each position's normed key and pool gate, and the
/// key of each finished block.
struct IndexStore {
    keys: RowStore,
    gates: RowStore,
    pooled: RowStore,
    block: usize,
}

/// One layer's history.
enum LayerDevice {
    /// The delta state, and the last inputs of Q's, K's and V's
    /// convolution.
    Linear { ssm: Buf, conv: [Buf; 3] },
    Latent {
        latents: RowStore,
        index: Option<IndexStore>,
    },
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
                MixerMetal::Latent(a) => LayerDevice::Latent {
                    latents: RowStore::new(device, a.latent(), FIRST_CAPACITY)?,
                    index: match &a.indexer {
                        None => None,
                        Some(ix) => {
                            let b = ix.blocks();
                            let blocks = FIRST_CAPACITY.div_ceil(b.block);
                            Some(IndexStore {
                                keys: RowStore::new(device, b.dim, FIRST_CAPACITY)?,
                                gates: RowStore::new(device, b.dim, FIRST_CAPACITY)?,
                                pooled: RowStore::new(device, b.dim, blocks)?,
                                block: b.block,
                            })
                        }
                    },
                },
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
            let LayerDevice::Latent { latents, index } = l else {
                continue;
            };
            latents.reserve(device, total, held)?;
            if let Some(ix) = index {
                ix.keys.reserve(device, total, held)?;
                ix.gates.reserve(device, total, held)?;
                ix.pooled
                    .reserve(device, total.div_ceil(ix.block), held / ix.block)?;
            }
        }
        Ok(())
    }
}
