//! Grouped-query attention whose K/V heads each choose the blocks of the
//! history that they read, MiniMax-M3's, one layer of a batch at a time: the
//! device's side of `frink_models::mla_dsa::grouped`.
//!
//! - [`GroupedMetal`] describes one layer's, [`BlockIndexerMetal`] its indexer.
//! - [`GroupedStore`] is a layer's history: K, V and the index keys.
//! - [`GroupedPass`] encodes the layers of one batch.
//!
//! What a block scores is a matrix product in `minimax-m3.cpp`, of the index
//! keys by the queries, so it is one here: the kernel that ggml-metal takes
//! for that many queries, over the keys as a matrix. ggml pads the keys to
//! 256 cells and so does this. The choice is `crate::block_index`'s
//! `block_top`, a list a K/V head, and the attention `gqa_prefill`'s. Only
//! this is here:
//!
//! | kernel         | upstream                                                  |
//! |----------------|-----------------------------------------------------------|
//! | `index_store`  | the index keys' way through their f16 cache               |
//! | `block_best`   | the mask by position, `ggml_pool_2d`, the last ones' bias |

use std::sync::Arc;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder};

use crate::attn::{encode_gqa_prefill, AttnMask, KeptBlocks, PrefillAttnKernel, Score};
use crate::bind::{self, bind, elementwise, size, u, At, Dev};
use crate::block_index::{encode_top, score_stride, Blocks, Own};
use crate::dispatch::dispatch_counted;
use crate::gdn_prefill::{cols_of, encode_gemm, raise, Enc};
use crate::gpu::{
    encode_mul_mm_sg, ensure_pipeline, resident_f32_shared, MetalError, MulMmSgLaunch,
    ResidentWeightBuffer,
};
use crate::latent_attn::{encode_turn, TurnMetal};
use crate::rope_positions::EncodedPositions;
use crate::row_store::{store_rows, RowStore};
use crate::scratch_pool::Scratch;
use frink_quant::tie_order::TieOrder;

type Buffer = ProtocolObject<dyn MTLBuffer>;

const GROUPED_ATTN_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// An f32 row stored with the bits that a half keeps of it.
kernel void index_store(
    device const float* from [[buffer(0)]],
    device float* to [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) to[i] = float(half(from[i]));
}

// Row `y` is one K/V head of token `y / lists`, which sees the first
// `seen + y / lists` of its `width` cells. Block `x` scores the best of the
// cells it sees of it, and the last `local` blocks 1e30 more.
kernel void block_best(
    device const float* cells [[buffer(0)]],
    device float* scores [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    constant uint& stride [[buffer(3)]],
    constant uint& seen [[buffer(4)]],
    constant uint& block [[buffer(5)]],
    constant uint& local_blocks [[buffer(6)]],
    constant uint& lists [[buffer(7)]],
    uint2 at [[thread_position_in_grid]]
) {
    const uint sees = seen + at.y / lists;
    const uint blocks = (sees + block - 1u) / block;
    if (at.x >= blocks) return;
    device const float* row = cells + (size_t)at.y * width;
    float best = -INFINITY;
    for (uint p = at.x * block; p < min((at.x + 1u) * block, sees); ++p) {
        best = max(best, row[p]);
    }
    scores[(size_t)at.y * stride + at.x] = at.x + local_blocks >= blocks ? best + 1e30f : best;
}
"#;

/// One layer's `indexer.*`.
pub struct BlockIndexerMetal<'a> {
    /// Positions a block holds, blocks a K/V head keeps, and how many of
    /// those are the last ones whatever they score.
    pub block: usize,
    pub kept: usize,
    pub local: usize,
    /// A query for each K/V head.
    pub q: MulMmSgLaunch<'a>,
    pub k: MulMmSgLaunch<'a>,
    pub q_norm: &'a Arc<[f32]>,
    pub k_norm: &'a Arc<[f32]>,
}

/// One layer's tensors.
pub struct GroupedMetal<'a> {
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    /// Of every norm in the layer.
    pub rms_eps: f32,
    /// On the first channels of a head, and of an index key.
    pub turn: TurnMetal<'a>,
    pub q: MulMmSgLaunch<'a>,
    pub k: MulMmSgLaunch<'a>,
    pub v: MulMmSgLaunch<'a>,
    pub wo: MulMmSgLaunch<'a>,
    /// One head wide.
    pub q_norm: &'a Arc<[f32]>,
    pub k_norm: &'a Arc<[f32]>,
    /// `None` reads every position.
    pub indexer: Option<BlockIndexerMetal<'a>>,
}

impl BlockIndexerMetal<'_> {
    fn dim(&self) -> usize {
        self.k_norm.len()
    }

    /// As `block_top` takes them, which reads no head and no width.
    fn blocks(&self) -> Blocks {
        Blocks {
            block: self.block,
            kept: self.kept,
            heads: 1,
            dim: self.dim(),
            own: Own::Begun,
        }
    }

    /// The cells of a product over `held` positions
    /// (`llama_kv_cache_msa_context::get_n_pos`, then whole blocks).
    fn cells(&self, held: usize) -> usize {
        held.next_multiple_of(FIRST_CAPACITY)
            .next_multiple_of(self.block)
    }

    /// Whether a token that sees `held` positions has blocks to choose from.
    fn chooses(&self, held: usize) -> bool {
        self.blocks().scored(held) > self.kept
    }

    fn fits(&self, d: usize, lists: usize, n_rot: usize) -> bool {
        let of = |m: &MulMmSgLaunch<'_>, rows| m.rows == rows && cols_of(m) == d;
        self.block > 0
            && self.local <= self.kept
            && self.kept > 0
            && n_rot <= self.dim()
            && self.q_norm.len() == self.dim()
            && of(&self.q, lists * self.dim())
            && of(&self.k, self.dim())
    }
}

impl GroupedMetal<'_> {
    fn fits(&self, d: usize) -> bool {
        let (hd, n_rot) = (self.head_dim, self.turn.n_rot);
        let of = |m: &MulMmSgLaunch<'_>, heads: usize| m.rows == heads * hd && cols_of(m) == d;
        self.n_head_kv > 0
            && self.n_head.is_multiple_of(self.n_head_kv)
            && of(&self.q, self.n_head)
            && of(&self.k, self.n_head_kv)
            && of(&self.v, self.n_head_kv)
            && self.wo.rows == d
            && cols_of(&self.wo) == self.n_head * hd
            && [self.q_norm, self.k_norm].iter().all(|w| w.len() == hd)
            && n_rot <= hd
            && self.turn.fits()
            && (self.indexer.as_ref()).is_none_or(|ix| ix.fits(d, self.n_head_kv, n_rot))
    }

    /// Whether the layer, in a model `d` wide, is what [`GroupedPass`]
    /// serves.
    pub(crate) fn check(&self, d: usize) -> Result<(), MetalError> {
        match self.fits(d) {
            true => Ok(()),
            false => Err(MetalError::Unsupported(
                "the grouped-query attention's shape",
            )),
        }
    }
}

/// Positions a sequence's stores hold before they first grow, and the cells
/// that ggml pads the keys of a score to.
const FIRST_CAPACITY: usize = 256;

/// One layer's history on the device.
pub(crate) struct GroupedStore {
    k: RowStore,
    v: RowStore,
    /// The index keys as an f16 cache leaves them, in f32, which is what the
    /// graph multiplies by.
    index: Option<(RowStore, usize)>,
}

impl GroupedStore {
    pub(crate) fn new(device: &Dev, a: &GroupedMetal<'_>) -> Result<Self, MetalError> {
        let half = || RowStore::half(device, a.n_head_kv * a.head_dim, FIRST_CAPACITY);
        let index = a.indexer.as_ref().map(|ix| {
            let cells = ix.cells(FIRST_CAPACITY);
            Ok((RowStore::f32(device, ix.dim(), cells)?, ix.block))
        });
        Ok(Self {
            k: half()?,
            v: half()?,
            index: index.transpose()?,
        })
    }

    /// Room for `total` positions, `held` of them there.
    pub(crate) fn reserve(
        &mut self,
        device: &Dev,
        total: usize,
        held: usize,
    ) -> Result<(), MetalError> {
        self.k.reserve(device, total, held)?;
        self.v.reserve(device, total, held)?;
        let Some((keys, block)) = &mut self.index else {
            return Ok(());
        };
        let cells = total.next_multiple_of(FIRST_CAPACITY);
        keys.reserve(device, cells.next_multiple_of(*block), held)
    }
}

/// The scratch of a batch.
mod slot {
    /// A projection before its norm.
    pub const RAW: usize = 0;
    pub const Q: usize = 1;
    /// K, V, or an index key.
    pub const KV: usize = 2;
    /// The index queries.
    pub const QUERY: usize = 3;
    /// What they make of every cell, the blocks' scores, and the blocks kept.
    pub const CELLS: usize = 4;
    pub const SCORES: usize = 5;
    pub const KEPT: usize = 6;
    pub const ATTENDED: usize = 7;
    pub const COUNT: usize = 8;
}

/// `n` floats stored with the bits that a half keeps of them.
fn encode_index_store(
    enc: &bind::Enc,
    dev: &Dev,
    from: At<'_>,
    to: At<'_>,
    n: usize,
) -> Result<(), MetalError> {
    let pipe = ensure_pipeline(dev, GROUPED_ATTN_SRC, "index_store")?;
    enc.setComputePipelineState(&pipe.0);
    bind(enc, &[from, to], &[u(n)]);
    elementwise(enc, n);
    Ok(())
}

/// `block_best` for `n` tokens of `lists` K/V heads, the first of which sees
/// `seen` of the `width` cells in a row of `cells`. `scores` has room for
/// `stride` blocks a row.
fn encode_best(
    enc: &bind::Enc,
    dev: &Dev,
    cells: At<'_>,
    scores: At<'_>,
    [width, stride, seen, lists]: [usize; 4],
    (block, local): (usize, usize),
    n: usize,
) -> Result<(), MetalError> {
    let pipe = ensure_pipeline(dev, GROUPED_ATTN_SRC, "block_best")?;
    enc.setComputePipelineState(&pipe.0);
    let consts = [width, stride, seen, block, local, lists].map(u);
    bind(enc, &[cells, scores], &consts);
    let blocks = (seen + n - 1).div_ceil(block);
    dispatch_counted(enc, size(blocks.div_ceil(64), n * lists), size(64, 1));
    Ok(())
}

/// The grouped-query layers of one batch: `n` tokens after `start`.
pub(crate) struct GroupedPass {
    sc: Scratch,
    n: usize,
    start: usize,
}

impl GroupedPass {
    /// For `layers`, which have passed [`GroupedMetal::check`].
    pub(crate) fn begin<'m, 'a: 'm>(
        device: &Dev,
        layers: impl Iterator<Item = &'m GroupedMetal<'a>>,
        (n, start): (usize, usize),
    ) -> Result<Self, MetalError> {
        use slot::{ATTENDED, CELLS, KEPT, KV, Q, QUERY, RAW, SCORES};
        let mut lens = [1; slot::COUNT];
        for a in layers {
            for s in [RAW, Q] {
                raise(&mut lens, s, n * a.q.rows);
            }
            let answer = crate::attn::answer_len(a.n_head, a.head_dim, &[n]);
            raise(&mut lens, ATTENDED, answer);
            raise(&mut lens, KV, n * a.k.rows);
            let Some(ix) = &a.indexer else {
                continue;
            };
            raise(&mut lens, RAW, n * ix.q.rows);
            raise(&mut lens, KV, n * ix.dim());
            let held = start + n;
            if ix.chooses(held) {
                let rows = n * a.n_head_kv;
                raise(&mut lens, QUERY, n * ix.q.rows);
                raise(&mut lens, CELLS, rows * ix.cells(held));
                let stride = score_stride(ix.blocks().scored(held));
                raise(&mut lens, SCORES, rows * stride);
                raise(&mut lens, KEPT, rows * ix.kept);
            }
        }
        let sc = Scratch::take(device, &lens).ok_or(MetalError::BufferAllocFailed)?;
        Ok(Self { sc, n, start })
    }

    fn buf(&self, i: usize) -> &Buffer {
        self.sc.buf(i)
    }

    /// The `heads` a token that `m` makes of `x`, normed by `gamma` and
    /// turned, into slot `to`.
    fn heads(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        a: &GroupedMetal<'_>,
        (m, gamma, heads): (&MulMmSgLaunch<'_>, &Arc<[f32]>, usize),
        x: &Buffer,
        to: usize,
    ) -> Result<(), MetalError> {
        let (raw, out, n) = (self.buf(slot::RAW), self.buf(to), self.n);
        encode_gemm(enc.span("mla_project")?, dev, m, x, raw, n)?;
        let weight = resident_f32_shared(dev, gamma)?;
        let (dim, rows) = (gamma.len() as u32, (n * heads) as u32);
        let encoder = enc.span("mla_norm")?;
        let eps = a.rms_eps;
        crate::norm::encode_rms_norm_batch(encoder, dev, raw, &weight.buffer, out, dim, rows, eps)?;
        let at = EncodedPositions::Run(self.start as u32);
        encode_turn(enc, dev, a.turn, out, (heads, gamma.len(), 0), (at, n))
    }

    /// Stores the index keys of the batch. `true` when a token scores more
    /// blocks than a K/V head keeps, and `slot::KEPT` then holds the choices.
    fn choose(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        a: &GroupedMetal<'_>,
        (ix, keys): (&BlockIndexerMetal<'_>, &RowStore),
        x: &Buffer,
    ) -> Result<bool, MetalError> {
        let (n, start, held) = (self.n, self.start, self.start + self.n);
        let (dim, lists) = (ix.dim(), a.n_head_kv);
        self.heads(enc, dev, a, (&ix.k, ix.k_norm, 1), x, slot::KV)?;
        let (made, to) = (self.buf(slot::KV), At::row(&keys.buf, start, dim));
        let encoder = enc.span("mla_index_keys")?;
        encode_index_store(encoder, dev, At::of(made), to, n * dim)?;
        if !ix.chooses(held) {
            return Ok(false);
        }
        self.heads(enc, dev, a, (&ix.q, ix.q_norm, lists), x, slot::QUERY)?;
        let cells = ix.cells(held);
        let product = MulMmSgLaunch {
            weights: &[],
            rows: cells,
            row_bytes: dim * 4,
            fn_name: "f32_mul_mm_sg",
            block_bytes: 4,
            block_elems: 1,
            scale: None,
        };
        let matrix = ResidentWeightBuffer::computed(keys.buf.clone(), 0);
        let (query, every) = (self.buf(slot::QUERY), self.buf(slot::CELLS));
        let encoder = enc.span("mla_index")?;
        encode_mul_mm_sg(encoder, dev, &product, &matrix, query, every, n * lists)?;
        let blocks = ix.blocks();
        let scored = blocks.scored(held);
        let stride = score_stride(scored);
        let scores = At::of(self.buf(slot::SCORES));
        let (shape, rule) = ([cells, stride, start + 1, lists], (ix.block, ix.local));
        encode_best(encoder, dev, At::of(every), scores, shape, rule, n)?;
        let bufs = [scores, At::of(self.buf(slot::KEPT))];
        // Only the last blocks tie, at 1e30, and all of them are kept.
        let ties = TieOrder::LowestIndex;
        encode_top(
            encoder,
            dev,
            bufs,
            stride,
            (n, start),
            (blocks, lists),
            ties,
        )?;
        Ok(true)
    }

    /// One layer: `x`, `[n][n_embd]`, through `a` into `out`, `store` moved
    /// past the batch.
    pub(crate) fn encode(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        a: &GroupedMetal<'_>,
        store: &GroupedStore,
        x: &Buffer,
        out: &Buffer,
    ) -> Result<(), MetalError> {
        let (n, start, kv) = (self.n, self.start, self.buf(slot::KV));
        self.heads(enc, dev, a, (&a.q, a.q_norm, a.n_head), x, slot::Q)?;
        self.heads(enc, dev, a, (&a.k, a.k_norm, a.n_head_kv), x, slot::KV)?;
        store_rows(enc.span("mla_store")?, dev, kv, &store.k, start, n)?;
        encode_gemm(enc.span("mla_project")?, dev, &a.v, x, kv, n)?;
        store_rows(enc.span("mla_store")?, dev, kv, &store.v, start, n)?;
        let blocks = match (&a.indexer, &store.index) {
            (None, None) => None,
            (Some(ix), Some((keys, _))) => {
                let chose = self.choose(enc, dev, a, (ix, keys), x)?;
                chose.then(|| KeptBlocks {
                    ids: self.buf(slot::KEPT),
                    kept: ix.kept as u32,
                    block: ix.block as u32,
                    own: Own::Begun,
                    by_kv_head: true,
                })
            }
            _ => return Err(MetalError::Unsupported("a state made for another model")),
        };
        let attended = self.buf(slot::ATTENDED);
        encode_gqa_prefill(
            enc.span("mla_attend")?,
            dev,
            self.buf(slot::Q),
            &store.k.buf,
            &store.v.buf,
            attended,
            a.n_head as u32,
            a.n_head_kv as u32,
            a.head_dim as u32,
            n as u32,
            start as u32,
            Score::per_head_width(None),
            AttnMask {
                blocks,
                ..AttnMask::default()
            },
            PrefillAttnKernel::Auto,
            crate::kv_wire::MetalKvDtype::F16,
        )?;
        encode_gemm(enc.span("mla_project")?, dev, &a.wo, attended, out, n)
    }
}

#[cfg(test)]
mod tests;
