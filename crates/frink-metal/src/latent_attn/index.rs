//! The indexer of a latent attention layer: the keys it stores, one a
//! position or one a block of them, and the keys each token keeps.

use std::sync::Arc;

use super::store::{IndexStore, PoolStore};
use super::{cols_of, raise, slot, Buffer, GainMetal, LatentPass, TurnMetal};
use crate::bind::{At, Dev};
use crate::block_index::{
    encode_select_weighted, score_stride, BlockKeys, Blocks, HeadWeights, Own,
};
use crate::block_pool::{encode_pool, Pool};
use crate::gdn_prefill::{encode_gemm, Enc};
use crate::gpu::{resident_f32_shared, MetalError, MulMmSgLaunch};
use crate::index_rotation::encode_index_rotation;
use crate::rope_positions::RopePositions;
use crate::row_store::{store_rows, RowStore};
use frink_quant::tie_order::Columns;

/// Keys that stand for blocks of positions (`indexer_compressor_*`).
pub struct PoolMetal<'a> {
    /// Positions a block holds.
    pub block: usize,
    /// What ggml ranks to choose among the blocks.
    pub columns: Columns,
    /// Reads the layer's input, or with `projected` the normed keys.
    pub gate: MulMmSgLaunch<'a>,
    /// `[block][dim]`.
    pub ape: &'a Arc<[f32]>,
    pub projected: Option<ProjectedMetal<'a>>,
}

/// A pool of what a matrix makes of the normed keys, which is normed and
/// turned at its block's first position. Its key is f32, and no token
/// scores the block it is in (`hy-v4-flash.cpp`'s `build_pool_select`).
pub struct ProjectedMetal<'a> {
    /// `[dim, dim]`.
    pub value: MulMmSgLaunch<'a>,
    /// An RMS norm's weight.
    pub norm: &'a Arc<[f32]>,
}

impl PoolMetal<'_> {
    fn fits(&self, dim: usize, d: usize) -> bool {
        let gate_of = if self.projected.is_some() { dim } else { d };
        let square = |p: &ProjectedMetal<'_>| {
            p.value.rows == dim && cols_of(&p.value) == dim && p.norm.len() == dim
        };
        self.gate.rows == dim
            && cols_of(&self.gate) == gate_of
            && self.ape.len() == self.block * dim
            && self.projected.as_ref().is_none_or(square)
    }
}

/// A LayerNorm's weight and bias.
pub type ScaleAndBias<'a> = (&'a Arc<[f32]>, &'a Arc<[f32]>);

/// `indexer.*`.
pub struct IndexerMetal<'a> {
    /// Keys a token keeps of those it scores.
    pub kept: usize,
    pub heads: usize,
    /// Reads the attention's query latent, or the layer's input.
    pub q_b: MulMmSgLaunch<'a>,
    /// `indexer.q_norm`, `[n_embd]` each: a LayerNorm of the layer's input,
    /// which `q_b` then reads.
    pub q_norm: Option<ScaleAndBias<'a>>,
    /// `indexer.ssmax`, on the queries.
    pub gain: Option<GainMetal<'a>>,
    pub k: MulMmSgLaunch<'a>,
    /// `[dim]` each: a LayerNorm, or without a bias an RMS norm.
    pub k_norm: &'a Arc<[f32]>,
    pub k_norm_bias: Option<&'a Arc<[f32]>>,
    pub k_norm_eps: f32,
    pub proj: MulMmSgLaunch<'a>,
    pub turn: Option<TurnMetal<'a>>,
    /// The first channel that `turn` rotates.
    pub turn_from: usize,
    /// Whether the keys are stored under the Walsh-Hadamard rotation, and
    /// the queries brought under it.
    pub rotated: bool,
    /// `None` keeps a key a position.
    pub pool: Option<PoolMetal<'a>>,
}

impl IndexerMetal<'_> {
    pub(super) fn blocks(&self) -> Blocks {
        Blocks {
            block: self.pool.as_ref().map_or(1, |p| p.block),
            kept: self.kept,
            heads: self.heads,
            dim: self.k_norm.len(),
            own: match self.projected() {
                Some(_) => Own::Read,
                None => Own::Scored,
            },
        }
    }

    fn projected(&self) -> Option<&ProjectedMetal<'_>> {
        self.pool.as_ref()?.projected.as_ref()
    }

    pub(super) fn fits(&self, d: usize, q_lora: usize) -> bool {
        let b = self.blocks();
        let of = |m: &MulMmSgLaunch<'_>, rows: usize| m.rows == rows && cols_of(m) == d;
        b.block > 0
            && b.kept > 0
            && b.dim > 0
            && (!self.rotated || b.dim.is_power_of_two())
            && self.q_b.rows == b.heads * b.dim
            && cols_of(&self.q_b) == if self.q_norm.is_some() { d } else { q_lora }
            && self
                .q_norm
                .is_none_or(|(w, b)| w.len() == d && b.len() == d)
            && self.gain.is_none_or(|g| g.fits(b.heads))
            && of(&self.proj, b.heads)
            && of(&self.k, b.dim)
            && self.k_norm_bias.is_none_or(|bias| bias.len() == b.dim)
            && self
                .turn
                .is_none_or(|t| self.turn_from + t.n_rot <= b.dim && t.fits())
            && self.pool.as_ref().is_none_or(|p| p.fits(b.dim, d))
    }
}

impl LatentPass {
    /// `each` indexer heads a token in slot `x`, turned and rotated as the
    /// scores read them, and the slot they are then in.
    fn as_scored(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        ix: &IndexerMetal<'_>,
        x: usize,
        each: usize,
    ) -> Result<usize, MetalError> {
        let dim = ix.k_norm.len();
        if let Some(t) = ix.turn {
            self.turn(enc, dev, t, x, (each, dim, ix.turn_from))?;
        }
        if !ix.rotated {
            return Ok(x);
        }
        let bufs = [self.buf(x), self.buf(slot::ROTATED)];
        encode_index_rotation(enc.span("mla_index_rotate")?, dev, bufs, dim, each, self.n)?;
        Ok(slot::ROTATED)
    }

    /// The tokens' normed keys, and the slot they are in.
    fn index_keys(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        ix: &IndexerMetal<'_>,
        x: &Buffer,
    ) -> Result<(), MetalError> {
        let raw = self.buf(slot::RAW_KEY);
        encode_gemm(enc.span("mla_project")?, dev, &ix.k, x, raw, self.n)?;
        let Some(bias) = ix.k_norm_bias else {
            let (rows, eps) = (self.n, ix.k_norm_eps);
            return self.norm_rows(enc, dev, [slot::RAW_KEY, slot::KEY], ix.k_norm, rows, eps);
        };
        let w = resident_f32_shared(dev, ix.k_norm)?;
        let bias = resident_f32_shared(dev, bias)?;
        crate::vision::encode_layer_norm_rows(
            enc.span("mla_index_keys")?,
            dev,
            raw,
            self.buf(slot::KEY),
            Some(&*w.buffer),
            Some(&*bias.buffer),
            ix.k_norm.len(),
            self.n,
            ix.k_norm_eps,
        )
    }

    /// Stores what the blocks of `p` pool, a row a token, and the keys of
    /// those the batch finishes, `had` of them finished before it.
    fn pool(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        ix: &IndexerMetal<'_>,
        (p, held, values): (&PoolMetal<'_>, &PoolStore, &RowStore),
        x: &Buffer,
    ) -> Result<(), MetalError> {
        let (n, start, dim) = (self.n, self.start, ix.k_norm.len());
        let buf = |i: usize| self.buf(i);
        let (rows, gates_of) = match &p.projected {
            None => (buf(self.as_scored(enc, dev, ix, slot::KEY, 1)?), x),
            Some(of) => {
                let (keys, value) = (buf(slot::KEY), buf(slot::POOL_VALUE));
                encode_gemm(enc.span("mla_project")?, dev, &of.value, keys, value, n)?;
                (value, keys)
            }
        };
        let encoder = enc.span("mla_index_keys")?;
        store_rows(encoder, dev, rows, values, start, n)?;
        let gates = buf(slot::POOL_GATE);
        encode_gemm(encoder, dev, &p.gate, gates_of, gates, n)?;
        store_rows(encoder, dev, gates, &held.gates, start, n)?;
        let had = start / p.block;
        let new = (start + n) / p.block - had;
        if new == 0 {
            return Ok(());
        }
        let ape = resident_f32_shared(dev, p.ape)?;
        let from = [&*values.buf, &*held.gates.buf, &*ape.buffer].map(At::of);
        let pool = Pool {
            first: had,
            blocks: new,
            block: p.block,
            dim,
            overlap: false,
            base: 0,
            half: true,
        };
        encode_pool(encoder, dev, from, At::of(buf(slot::POOLED)), pool)?;
        let mut made = slot::POOLED;
        if let Some(of) = &p.projected {
            let slots = [slot::POOLED, slot::POOLED_KEY];
            self.norm_rows(enc, dev, slots, of.norm, new, ix.k_norm_eps)?;
            made = slot::POOLED_KEY;
            if let Some(t) = ix.turn {
                let firsts: Vec<usize> = (had..had + new).map(|b| b * p.block).collect();
                let at = RopePositions::Rows(&firsts).upload(dev, new, t.n_rot / 2)?;
                let shape = (1, dim, ix.turn_from);
                self.turn_at(enc, dev, t, made, shape, (at.encoded(), new))?;
            }
        }
        let encoder = enc.span("mla_index_keys")?;
        store_rows(encoder, dev, buf(made), &held.pooled, had, new)
    }

    /// Stores the tokens' keys, and with a pool their gates and the keys of
    /// the blocks they finish. `true` when a token scores more keys than
    /// it keeps, and slot `to` then holds its choice.
    pub(super) fn index(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        ix: &IndexerMetal<'_>,
        (store, to): (&IndexStore, usize),
        x: &Buffer,
        has_latent: bool,
    ) -> Result<bool, MetalError> {
        let (n, start, b) = (self.n, self.start, ix.blocks());
        let buf = |i: usize| self.buf(i);
        self.index_keys(enc, dev, ix, x)?;
        let keys = match (&ix.pool, &store.pool) {
            (None, None) => {
                let key = buf(self.as_scored(enc, dev, ix, slot::KEY, 1)?);
                store_rows(enc.span("mla_index_keys")?, dev, key, &store.keys, start, n)?;
                &store.keys
            }
            (Some(p), Some(held)) => {
                self.pool(enc, dev, ix, (p, held, &store.keys), x)?;
                &held.pooled
            }
            _ => return Err(MetalError::Unsupported("a state made for another model")),
        };
        let scored = b.scored(start + n);
        if scored <= b.kept {
            return Ok(false);
        }
        let encoder = enc.span("mla_index_keys")?;
        let (query, weights) = (buf(slot::QUERY), buf(slot::WEIGHTS));
        let from = match ix.q_norm {
            Some((w, bias)) => {
                let normed = buf(slot::INDEX_IN);
                let d = w.len();
                let (w, bias) = (
                    resident_f32_shared(dev, w)?,
                    resident_f32_shared(dev, bias)?,
                );
                let (w, bias) = (Some(&*w.buffer), Some(&*bias.buffer));
                let eps = ix.k_norm_eps;
                crate::vision::encode_layer_norm_rows(encoder, dev, x, normed, w, bias, d, n, eps)?;
                normed
            }
            None if has_latent => buf(slot::QR),
            None => x,
        };
        encode_gemm(encoder, dev, &ix.q_b, from, query, n)?;
        if let Some(gain) = ix.gain {
            self.gain(enc, dev, gain, slot::QUERY, b.dim)?;
        }
        let query = buf(self.as_scored(enc, dev, ix, slot::QUERY, b.heads)?);
        let encoder = enc.span("mla_index")?;
        encode_gemm(encoder, dev, &ix.proj, x, weights, n)?;
        let scale = 1.0 / ((b.heads * b.dim) as f32).sqrt();
        crate::elem::encode_scale(encoder, dev, weights, scale, (n * b.heads) as u32)?;
        encode_select_weighted(
            encoder,
            dev,
            At::of(query),
            BlockKeys::of(keys),
            At::of(buf(slot::SCORES)),
            At::of(buf(to)),
            score_stride(scored),
            n,
            start,
            (b, ix.pool.as_ref().map_or(Columns::Cells, |p| p.columns)),
            HeadWeights::PerToken(At::of(weights)),
        )?;
        let shape = crate::choice_trace::Shape {
            stride: score_stride(scored),
            n,
            start,
            blocks: b,
        };
        let made = [slot::SCORES, to].map(|i| At::of(buf(i)));
        crate::choice_trace::note(encoder, dev, made, shape)?;
        Ok(true)
    }
}

/// Raises the scratch to what `ix` takes for `n` tokens after `start`, its
/// choice in slot `kept`.
pub(super) fn raise_lens(
    lens: &mut [usize],
    ix: &IndexerMetal<'_>,
    kept: usize,
    n: usize,
    start: usize,
) {
    let b = ix.blocks();
    let scored = b.scored(start + n);
    raise(lens, slot::RAW_KEY, n * b.dim);
    raise(lens, slot::KEY, n * b.dim);
    if ix.rotated {
        let rows = if scored > b.kept { b.heads } else { 1 };
        raise(lens, slot::ROTATED, n * rows * b.dim);
    }
    if let Some(p) = &ix.pool {
        let blocks = n.div_ceil(b.block) * b.dim;
        raise(lens, slot::POOL_GATE, n * b.dim);
        raise(lens, slot::POOLED, blocks);
        if p.projected.is_some() {
            raise(lens, slot::POOL_VALUE, n * b.dim);
            raise(lens, slot::POOLED_KEY, blocks);
        }
    }
    if scored > b.kept {
        raise(lens, slot::QUERY, n * b.heads * b.dim);
        if let Some((w, _)) = ix.q_norm {
            raise(lens, slot::INDEX_IN, n * w.len());
        }
        raise(lens, slot::WEIGHTS, n * b.heads);
        raise(lens, slot::SCORES, n * score_stride(scored));
        raise(lens, kept, n * b.kept);
    }
}
