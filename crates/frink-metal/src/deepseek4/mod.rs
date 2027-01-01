//! DeepSeek-V4 (`deepseek4`) on the device: every layer of a batch, a
//! prompt's ubatch or one decode token. With the experts in memory that is
//! ONE command buffer with one wait; with streamed ones the caller stops
//! where it has to say what is held ([`routed`]).
//!
//! - [`Deepseek4Metal`] describes the model: the crate's own feed-forward
//!   block ([`PrefillFfnBlock`]) and the matrices of the attention.
//! - [`Deepseek4Device`] is one sequence's state: each layer's raw rows
//!   inside the sliding window, its compressed blocks and their index keys
//!   (f16), and the rows of the blocks being filled (f32).
//! - [`Deepseek4Run`] is one batch. The order of its calls is the engine's
//!   walk, the same one the host takes (ADR 0004).
//!
//! The host dequantizes the tokens' embedding rows and looks up the experts
//! of the hash-routed layers; both are uploaded before the command buffer
//! is committed. Nothing else crosses but the logits.
//!
//! No kernel is this graph's alone. The streams are `crate::streams`, a
//! block's row `crate::block_pool`, the choice of blocks
//! `crate::block_index`, the grouped output `crate::by_head`, and the
//! attention `gqa_prefill` with the blocks as its second store
//! (`AttnMask::more`). The rotations are the crate's RoPE bound at a head's
//! trailing channels: YaRN, the inverse, and a block's step of `ratio`
//! positions are each a divisor a band ([`RopeMetal`]).

mod routed;
mod run;
#[cfg(test)]
mod tests;

use std::sync::Arc;

use crate::block_index::{Blocks, Own};
use crate::by_head::HeadsMetal;
use crate::gdn_prefill::{cols_of, PrefillFfnBlock};
use crate::gpu::{shared_metal, ExpertsAt, MetalError, MulMmSgLaunch};
use crate::hadamard::FoldPlan;
use crate::row_store::{RowStore, Window};
use crate::streams::{HcForm, SiteMetal, Streams, STREAMS};

pub use routed::GUESSED_ROWS;
pub use run::{Deepseek4Run, Submissions};

/// The rotation of a head's trailing `n_rot` channels, adjacent pairs.
/// Each table divides the angle of its band, `[n_rot / 2]`.
#[derive(Clone, Copy)]
pub struct RopeMetal<'a> {
    pub n_rot: usize,
    pub freq_base: f32,
    /// What the cosines and sines are multiplied by.
    pub mscale: f32,
    pub divisors: &'a Arc<[f32]>,
    /// The inverse's: the same, negated.
    pub back: &'a Arc<[f32]>,
}

impl RopeMetal<'_> {
    fn fits(&self, head_dim: usize) -> bool {
        self.n_rot > 0
            && self.n_rot.is_multiple_of(2)
            && self.n_rot <= head_dim
            && [self.divisors, self.back]
                .iter()
                .all(|d| d.len() == self.n_rot / 2)
    }
}

/// `*_compressor_{kv,gate,ape,norm}`: `ratio` tokens to a row.
pub struct CompressorMetal<'a> {
    pub ratio: usize,
    /// Whether a block also pools the one before it.
    pub overlap: bool,
    pub kv: MulMmSgLaunch<'a>,
    pub gate: MulMmSgLaunch<'a>,
    /// `[ratio][width]`.
    pub ape: &'a Arc<[f32]>,
    /// `[head_dim]`.
    pub norm: &'a Arc<[f32]>,
    /// [`RopeMetal::divisors`] over `ratio`: block `b` turns by the
    /// position of its first token.
    pub divisors: &'a Arc<[f32]>,
}

impl CompressorMetal<'_> {
    /// Width of a token's projected row.
    fn width(&self) -> usize {
        self.norm.len() * if self.overlap { 2 } else { 1 }
    }

    /// The rows before a batch that a block it completes may pool.
    fn keep(&self) -> usize {
        self.ratio * if self.overlap { 2 } else { 1 } - 1
    }

    fn fits(&self, d: usize, head_dim: usize, n_rot: usize) -> bool {
        self.ratio > 0
            && self.norm.len() == head_dim
            && [&self.kv, &self.gate]
                .iter()
                .all(|m| m.rows == self.width() && cols_of(m) == d)
            && self.ape.len() == self.ratio * self.width()
            && self.divisors.len() == n_rot / 2
    }
}

/// `indexer.*` and `indexer_compressor_*`: which blocks a token attends to.
pub struct IndexerMetal<'a> {
    pub keys: CompressorMetal<'a>,
    /// Reads the attention's `q_a`, normed.
    pub q_b: MulMmSgLaunch<'a>,
    pub proj: MulMmSgLaunch<'a>,
    /// Blocks a token keeps.
    pub kept: usize,
    /// The Hadamard block its queries and keys are rotated by.
    pub rotation: usize,
}

impl IndexerMetal<'_> {
    fn blocks(&self) -> Blocks {
        Blocks {
            block: self.keys.ratio,
            kept: self.kept,
            heads: self.proj.rows,
            dim: self.keys.norm.len(),
            own: Own::Scored,
        }
    }

    fn fold(&self) -> FoldPlan<'static> {
        FoldPlan {
            block: self.rotation,
            signs: None,
            perm: None,
        }
    }

    fn fits(&self, d: usize, q_lora: usize, n_rot: usize) -> bool {
        let b = self.blocks();
        b.kept > 0
            && n_rot <= b.dim
            && self.keys.fits(d, b.dim, n_rot)
            && self.fold().check(b.dim).is_ok()
            && self.q_b.rows == b.heads * b.dim
            && cols_of(&self.q_b) == q_lora
            && cols_of(&self.proj) == d
    }
}

/// One K row a token, V too, over the sliding window and the compressed
/// blocks of the history.
pub struct AttentionMetal<'a> {
    pub n_head: usize,
    /// `attention.sliding_window`: the raw rows a token sees, its own
    /// included.
    pub window: usize,
    pub q_a: MulMmSgLaunch<'a>,
    pub q_a_norm: &'a Arc<[f32]>,
    pub q_b: MulMmSgLaunch<'a>,
    /// `[head_dim]` ones: a head's norm has no weight.
    pub ones: &'a Arc<[f32]>,
    pub kv: MulMmSgLaunch<'a>,
    /// `[head_dim]`.
    pub kv_norm: &'a Arc<[f32]>,
    /// `[n_head]`.
    pub sinks: &'a Arc<[f32]>,
    /// `attn_output_a`, a matrix a group of heads.
    pub o_a: HeadsMetal<'a>,
    pub o_b: MulMmSgLaunch<'a>,
    pub rope: RopeMetal<'a>,
    /// On a compressed layer.
    pub compressor: Option<CompressorMetal<'a>>,
    /// Where the layer chooses among its blocks; else it reads them all.
    pub indexer: Option<IndexerMetal<'a>>,
}

/// The widest head the attention kernel has threadgroup memory for.
const MAX_HEAD_DIM: usize = 4096;

impl AttentionMetal<'_> {
    fn head_dim(&self) -> usize {
        self.kv_norm.len()
    }

    fn fits(&self, d: usize) -> bool {
        let (nh, hd, q_lora) = (self.n_head, self.head_dim(), self.q_a_norm.len());
        let (groups, n_rot) = (self.o_a.heads, self.rope.n_rot);
        nh > 0
            && self.window > 0
            && hd <= MAX_HEAD_DIM
            && self.q_a.rows == q_lora
            && cols_of(&self.q_a) == d
            && self.q_b.rows == nh * hd
            && cols_of(&self.q_b) == q_lora
            && self.ones.len() == hd
            && self.kv.rows == hd
            && cols_of(&self.kv) == d
            && self.sinks.len() == nh
            && groups > 0
            && nh.is_multiple_of(groups)
            && self.o_a.fits(groups, self.o_a.rows, nh / groups * hd)
            && self.o_b.rows == d
            && cols_of(&self.o_b) == groups * self.o_a.rows
            && self.rope.fits(hd)
            && self
                .compressor
                .as_ref()
                .is_none_or(|c| c.fits(d, hd, n_rot))
            && self.indexer.as_ref().is_none_or(|ix| {
                let ratio = self.compressor.as_ref().map(|c| c.ratio);
                ratio == Some(ix.keys.ratio) && ix.fits(d, q_lora, n_rot)
            })
    }
}

pub struct LayerMetal<'a> {
    pub hc_attn: SiteMetal<'a>,
    pub attn: AttentionMetal<'a>,
    pub hc_ffn: SiteMetal<'a>,
    pub ffn: PrefillFfnBlock<'a>,
}

/// `output_hc_{fn,base,scale}`: the output's pre gates.
pub struct HeadGates<'a> {
    pub fun: MulMmSgLaunch<'a>,
    /// `[4]`.
    pub base: &'a Arc<[f32]>,
    pub scale: f32,
}

/// The model as the run takes it.
pub struct Deepseek4Metal<'a> {
    pub n_embd: usize,
    pub rms_eps: f32,
    /// `hyper_connection.{sinkhorn_iterations,epsilon}`.
    pub sinkhorn_iters: usize,
    pub hc_eps: f32,
    /// `[4 * n_embd]` ones: the streams' norm has no weight.
    pub ones: &'a Arc<[f32]>,
    pub layers: Vec<LayerMetal<'a>>,
    pub hc_head: HeadGates<'a>,
    pub output_norm: &'a Arc<[f32]>,
    pub output: MulMmSgLaunch<'a>,
}

impl Deepseek4Metal<'_> {
    fn width(&self) -> usize {
        STREAMS * self.n_embd
    }

    /// Whether some layer's experts are not all in memory.
    fn streams_experts(&self) -> bool {
        let held = |l: &LayerMetal<'_>| {
            let at = l.ffn.routed.as_ref().map(|r| r.moe.experts_at);
            matches!(at, Some(ExpertsAt::Held { .. }))
        };
        self.layers.iter().any(held)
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
            ok(
                l.attn.fits(d),
                "the attention's shape, or attn_output_a's kind",
            )?;
            let wide = |r: &crate::gdn_prefill::PrefillRouted| r.latent.is_none();
            let wide = l.ffn.routed.as_ref().is_none_or(wide);
            ok(l.ffn.fits(d) && wide, "the feed-forward's shape")?;
        }
        let h = &self.hc_head;
        ok(
            h.fun.rows == STREAMS
                && cols_of(&h.fun) == self.width()
                && h.base.len() == STREAMS
                && self.output_norm.len() == d
                && cols_of(&self.output) == d,
            "the output's widths",
        )
    }
}

/// Blocks a sequence's stores hold before they first grow.
const FIRST_BLOCKS: usize = 64;

/// A compressor's history: the projected rows of the blocks being filled,
/// and the finished blocks.
struct Compressed {
    kv: Window,
    gates: Window,
    blocks: RowStore,
    ratio: usize,
}

impl Compressed {
    fn new(device: &crate::bind::Dev, c: &CompressorMetal<'_>) -> Result<Self, MetalError> {
        let rows = || {
            let first = Window::capacity(c.keep());
            RowStore::f32(device, c.width(), first).map(|r| Window::new(r, c.keep()))
        };
        Ok(Self {
            kv: rows()?,
            gates: rows()?,
            blocks: RowStore::half(device, c.norm.len(), FIRST_BLOCKS)?,
            ratio: c.ratio,
        })
    }

    fn reserve(
        &mut self,
        device: &crate::bind::Dev,
        start: usize,
        n: usize,
    ) -> Result<(), MetalError> {
        self.kv.reserve(device, start, n)?;
        self.gates.reserve(device, start, n)?;
        let blocks = (start + n) / self.ratio;
        self.blocks.reserve(device, blocks, start / self.ratio)
    }

    fn bytes(&self) -> usize {
        self.kv.rows.bytes() + self.gates.rows.bytes() + self.blocks.bytes()
    }
}

/// One layer's history.
struct LayerDevice {
    raw: Window,
    compressed: Option<Compressed>,
    index: Option<Compressed>,
}

/// One sequence's state on the device.
pub struct Deepseek4Device {
    n_past: usize,
    layers: Vec<LayerDevice>,
}

// SAFETY: the buffers are shared-storage `MTLBuffer`s, which any thread
// may use; the state is behind `&mut` for the length of a run, and a run
// waits for its command buffer before giving it back.
unsafe impl Send for Deepseek4Device {}
// SAFETY: as above; `&Deepseek4Device` reaches no buffer's contents.
unsafe impl Sync for Deepseek4Device {}

impl Deepseek4Device {
    /// An empty sequence of `model`, which has passed
    /// [`Deepseek4Metal::check`].
    pub fn new(model: &Deepseek4Metal<'_>) -> Result<Self, MetalError> {
        let device = &shared_metal()?.device;
        let layers = model.layers.iter().map(|l| {
            let a = &l.attn;
            let keep = a.window - 1;
            let raw = RowStore::half(device, a.head_dim(), Window::capacity(keep))?;
            let compressed = |c: &CompressorMetal<'_>| Compressed::new(device, c);
            Ok(LayerDevice {
                raw: Window::new(raw, keep),
                compressed: a.compressor.as_ref().map(compressed).transpose()?,
                index: a
                    .indexer
                    .as_ref()
                    .map(|ix| compressed(&ix.keys))
                    .transpose()?,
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
        let start = self.n_past;
        for l in &mut self.layers {
            l.raw.reserve(device, start, n)?;
            for c in l.compressed.iter_mut().chain(&mut l.index) {
                c.reserve(device, start, n)?;
            }
        }
        Ok(())
    }

    /// The bytes of the sequence's stores.
    pub fn bytes(&self) -> usize {
        let layer = |l: &LayerDevice| {
            let blocks = l.compressed.iter().chain(&l.index);
            l.raw.rows.bytes() + blocks.map(Compressed::bytes).sum::<usize>()
        };
        self.layers.iter().map(layer).sum()
    }
}
