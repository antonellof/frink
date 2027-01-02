//! Multi-head latent attention with a lightning indexer, as GLM-5.3-Flash
//! and GLM-5.2 have it: the device's side of `frink_models::mla_dsa`.
//!
//! - [`LatentMetal`] describes one layer's, [`IndexerMetal`] its indexer.
//! - [`LatentStore`] is a layer's history: a row a position, f16, bound as
//!   K and as V, and the indexer's keys.
//! - [`LatentPass`] encodes the layers of one batch, and holds what the
//!   last indexer chose for the layers that have none.
//!
//! The matrix products are the crate's GEMMs, few-row and per-row kernels
//! by the batch's width (`crate::few_row`); those of a matrix a head
//! (`attn_k_b`, `attn_v_b`) are the routed experts' id kernels, every head
//! an expert every token takes ([`HeadsMetal`]). The attention is
//! `gqa_prefill`'s, the choice of positions `crate::block_index`'s, a
//! position being a block of one where the indexer pools nothing, and a
//! pooled block's key `crate::block_pool`'s.
//!
//! Where the last channels of a head rotate, or meet as they are, a row is
//! the latent and then those, and the attention kernel, which has one width
//! for K and V, reads the row as both. What it answers for them is dropped.

mod index;
mod store;

use std::ops::Range;
use std::sync::Arc;

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

use crate::attn::{
    encode_gqa_prefill, AttnMask, KeptBlocks, MoreRows, PrefillAttnKernel, RowsAt, Score,
};
use crate::bind::{At, Dev};
use crate::block_index::Blocks;
use crate::by_head::{encode_by_head, HeadSlots};
use crate::copy_cols::encode_copy_cols;
use crate::gdn_prefill::{cols_of, encode_gemm, raise, Enc};
use crate::gpu::{
    mm_id_tpe_words, resident_f32_shared, resident_weight_buffer, MetalError, MulMmSgLaunch,
};
use crate::head_gain::encode_head_gain;
use crate::head_gate::encode_head_gate;
use crate::rope::{encode_rope_batch, MetalRope};
use crate::rope_positions::EncodedPositions;
use crate::row_store::store_rows;
use crate::scratch_pool::Scratch;

pub use crate::by_head::HeadsMetal;
pub use crate::head_gain::GainMetal;
pub use crate::rope::{MetalRopeLayout, MetalYarn};
pub use index::{IndexerMetal, PoolMetal, ProjectedMetal, ScaleAndBias};
pub(crate) use store::LatentStore;

type Buffer = ProtocolObject<dyn MTLBuffer>;

/// A rotation of `n_rot` of a head's channels: the last ones of an
/// attention head, those from `turn_from` on of an indexer head.
#[derive(Clone, Copy, Debug)]
pub struct TurnMetal<'a> {
    pub n_rot: usize,
    pub freq_base: f32,
    pub layout: MetalRopeLayout,
    /// Divisors of the angles, one a pair, and what the turned channels are
    /// multiplied by.
    pub scaling: Option<(&'a Arc<[f32]>, f32)>,
    /// YaRN, which the divisors do not hold.
    pub yarn: Option<MetalYarn>,
}

impl TurnMetal<'_> {
    pub(crate) fn fits(&self) -> bool {
        self.scaling.is_none_or(|(f, _)| f.len() == self.n_rot / 2)
    }
}

/// Turns channels `from..` of `each` heads of `dim` in each of `rows` rows
/// of `x`, by the position that `at` gives the row.
pub(crate) fn encode_turn(
    enc: &mut Enc,
    dev: &Dev,
    t: TurnMetal<'_>,
    x: &Buffer,
    (each, dim, from): (usize, usize, usize),
    (at, rows): (EncodedPositions<'_>, usize),
) -> Result<(), MetalError> {
    let kernel = MetalRope {
        layout: t.layout,
        rot_dim: Some(t.n_rot),
        attn_factor: t.scaling.map_or(1.0, |(_, magnitude)| magnitude),
        yarn: t.yarn,
    };
    let factors = t.scaling.map(|(f, _)| resident_f32_shared(dev, f));
    let factors = factors.transpose()?;
    encode_rope_batch(
        enc.span("mla_rope")?,
        dev,
        kernel,
        RowsAt::after_f32(x, from),
        each as u32,
        dim as u32,
        t.freq_base,
        at,
        rows as u32,
        factors.as_ref().map(|f| &*f.buffer),
    )
}

/// `attn_q_a` and its norm: the query latent.
pub struct QueryLatentMetal<'a> {
    pub a: MulMmSgLaunch<'a>,
    pub norm: &'a Arc<[f32]>,
}

/// What makes a layer's rows.
pub struct RowMakerMetal<'a> {
    pub kv_a: MulMmSgLaunch<'a>,
    pub kv_a_norm: &'a Arc<[f32]>,
    /// `attn_k_norm`, of a row's rotated channels before they are.
    pub rope_norm: Option<&'a Arc<[f32]>>,
}

/// Latent attention: one row a position, K whole and V in its first
/// channels, the normed latent.
pub struct LatentMetal<'a> {
    pub n_head: usize,
    /// `attention.key_length_mla`, whose root the scores are divided by.
    pub k_head_dim: usize,
    /// What the scores are multiplied by besides: YaRN's magnitude squared.
    pub score_gain: f32,
    /// `None` makes the queries of the layer's input.
    pub q_a: Option<QueryLatentMetal<'a>>,
    /// `attn_q_b`, or `attn_q` without a query latent.
    pub q: MulMmSgLaunch<'a>,
    /// `attn_ssmax`, on the queries as they meet the rows.
    pub gain: Option<GainMetal<'a>>,
    /// The latent's width. A row has no blank channels where the host's has
    /// (`LatentShape::blank`): a zero adds nothing to a score.
    pub latent: usize,
    /// `None` where [`Self::rows_from`] names a layer.
    pub rows: Option<RowMakerMetal<'a>>,
    /// The earlier layer whose rows this one reads.
    pub rows_from: Option<usize>,
    pub k_b: HeadsMetal<'a>,
    pub v_b: HeadsMetal<'a>,
    pub wo: MulMmSgLaunch<'a>,
    /// `None` rotates nothing.
    pub turn: Option<TurnMetal<'a>>,
    /// The last channels of a head and of a row that meet as they are,
    /// cached beside the latent like the rotated ones.
    pub unturned: usize,
    /// `attn_gate`: a sigmoid a head on its answer, or one a channel.
    pub gate: Option<MulMmSgLaunch<'a>>,
    /// `attn_sinks`, a score a head.
    pub sinks: Option<&'a Arc<[f32]>>,
    /// The positions a token reads where no indexer chooses them.
    pub window: Option<usize>,
    /// `None` reads what the last layer with one kept, or all there is.
    pub indexer: Option<IndexerMetal<'a>>,
}

/// The widest row the attention kernel has threadgroup memory for.
const MAX_ROW: usize = 4096;

impl LatentMetal<'_> {
    /// The channels of a head, and of a row after the latent, that
    /// `attn_k_b` does not read.
    fn tail(&self) -> usize {
        self.unturned + self.turn.map_or(0, |t| t.n_rot)
    }

    /// A cached row's width.
    fn row(&self) -> usize {
        self.latent + self.tail()
    }

    /// Whether this layer may stand in a model with layers that run twice:
    /// the second pass reads rows of the layer's own, chosen one by one.
    pub(crate) fn fits_a_loop(&self) -> bool {
        self.rows.is_some()
            && self.window.is_none()
            && self.indexer.as_ref().is_none_or(|ix| ix.pool.is_none())
    }

    fn fits(&self, d: usize) -> bool {
        let (nh, latent) = (self.n_head, self.latent);
        let q_lora = self.q_a.as_ref().map_or(d, |q| q.norm.len());
        let rows_fit = |r: &RowMakerMetal<'_>| {
            r.kv_a.rows == self.row()
                && cols_of(&r.kv_a) == d
                && r.kv_a_norm.len() == latent
                && r.rope_norm.is_none_or(|w| w.len() == self.tail())
        };
        self.q_a
            .as_ref()
            .is_none_or(|q| q.a.rows == q_lora && cols_of(&q.a) == d)
            && self.q.rows == nh * self.k_head_dim
            && cols_of(&self.q) == q_lora
            && self.gain.is_none_or(|g| g.fits(nh))
            && self.rows.is_some() == self.rows_from.is_none()
            && self.rows.as_ref().is_none_or(rows_fit)
            && self.tail() < self.k_head_dim
            && self.turn.is_none_or(|t| t.fits() && self.unturned == 0)
            && self.window.is_none_or(|w| w > 0 && self.indexer.is_none())
            && self
                .gate
                .as_ref()
                .is_none_or(|g| [nh, nh * self.v_b.rows].contains(&g.rows) && cols_of(g) == d)
            && self.sinks.is_none_or(|s| s.len() == nh)
            && self.k_b.fits(nh, latent, self.k_head_dim - self.tail())
            && self.v_b.fits(nh, self.v_b.rows, latent)
            && self.wo.rows == d
            && cols_of(&self.wo) == nh * self.v_b.rows
            && self.indexer.as_ref().is_none_or(|ix| ix.fits(d, q_lora))
    }
}

/// Whether the latent layers of a model `d` wide, in order, are what
/// [`LatentPass`] serves.
pub(crate) fn check<'m, 'a: 'm>(
    layers: impl Iterator<Item = &'m LatentMetal<'a>>,
    d: usize,
) -> Result<(), MetalError> {
    let mut heads = HeadCounts::default();
    // Each layer's row, where it has some of its own.
    let mut rows = Vec::new();
    for a in layers {
        let no = |why| Err(MetalError::Unsupported(why));
        if a.row() > MAX_ROW {
            return no("attention.kv_lora_rank is above 4096, or with the rotated channels is");
        }
        if !a.fits(d) {
            return no("the latent attention's shape, or attn_k_b's or attn_v_b's kind");
        }
        if heads.add(a.n_head).is_none() {
            return no("latent attention layers of more than two head counts");
        }
        let read = a.rows_from.map(|from| rows.get(from).copied().flatten());
        if read.is_some_and(|width| width != Some(a.row())) {
            return no("a layer that reads the rows of one that has none, or others");
        }
        rows.push(a.rows.as_ref().map(|_| a.row()));
    }
    Ok(())
}

/// The head counts of a model's layers, each with slots of its own in the
/// scratch ([`slot::HEADS`]).
#[derive(Clone, Copy, Default)]
struct HeadCounts([usize; 2]);

impl HeadCounts {
    /// Where `heads` is, put there if it is new. `None` without room.
    fn add(&mut self, heads: usize) -> Option<usize> {
        let at = self.0.iter().position(|&h| h == heads || h == 0)?;
        self.0[at] = heads;
        Some(at)
    }
}

/// Which run of a layer that runs twice, `place` its place among them.
#[derive(Clone, Copy)]
pub(crate) enum Twice {
    First { place: usize },
    Again { place: usize, window: usize },
}

/// What one run of a layer is over.
#[derive(Clone, Copy)]
pub(crate) struct LayerRun<'s> {
    /// Takes the batch's rows.
    pub own: &'s LatentStore,
    /// The store of the layer that `rows_from` names, on a second run that
    /// of the first, and otherwise `own`.
    pub source: &'s LatentStore,
    /// `None` for a layer that runs once.
    pub twice: Option<Twice>,
}

/// What an indexer chose, and the slot it is in.
type Chosen = (Blocks, usize);

/// The scratch of a batch. After it comes a slot for each layer that runs
/// twice, for what its own indexer chose: the second run reads it when
/// later layers have chosen anew.
mod slot {
    /// Before a norm: the query latent, or a position's row.
    pub const LOW: usize = 0;
    /// The query latent, and the heads' queries before `attn_k_b`.
    pub const QR: usize = 1;
    pub const HEAD_Q: usize = 2;
    /// What `attn_k_b` reads of them and answers, where it does not read
    /// all of a head's channels.
    pub const STILL: usize = 3;
    pub const ABSORBED: usize = 4;
    /// The heads' queries in a row's space.
    pub const Q: usize = 5;
    /// The latent before its norm, and after, where a row holds more.
    pub const RAW: usize = 6;
    pub const LATENT: usize = 7;
    /// The rows to store.
    pub const ROW: usize = 8;
    /// The answer in a row's space, its latent channels, and those after
    /// `attn_v_b`.
    pub const ATTENDED: usize = 9;
    pub const READ: usize = 10;
    pub const HEAD_V: usize = 11;
    /// By head count: every token's slot of every head, the GEMM's tiles
    /// over them and its lists.
    pub const HEADS: [[usize; 3]; 2] = [[12, 13, 14], [23, 24, 25]];
    /// The indexer: a key before and after its norm, a pool gate, the keys
    /// of the blocks this batch finishes, the queries, the heads' weights,
    /// the scores and the keys kept.
    pub const RAW_KEY: usize = 15;
    pub const KEY: usize = 16;
    pub const POOL_GATE: usize = 17;
    pub const POOLED: usize = 18;
    pub const QUERY: usize = 19;
    pub const WEIGHTS: usize = 20;
    pub const SCORES: usize = 21;
    pub const KEPT: usize = 22;
    /// A row's rotated channels before and after their norm, and the heads'
    /// gates.
    pub const RAW_ROPE: usize = 26;
    pub const ROPE: usize = 27;
    pub const GATE: usize = 28;
    /// The layer's input as an indexer's queries read it, and the logarithm
    /// of each token's position plus one.
    pub const INDEX_IN: usize = 29;
    pub const LOG_POS: usize = 30;
    /// A key or the queries under the indexer's rotation.
    pub const ROTATED: usize = 31;
    /// What a projected pool sums, and its block's key once normed.
    pub const POOL_VALUE: usize = 32;
    pub const POOLED_KEY: usize = 33;
    pub const COUNT: usize = 34;
}

/// The latent layers of one batch: `n` tokens after `start`.
pub(crate) struct LatentPass {
    sc: Scratch,
    n: usize,
    start: usize,
    rms_eps: f32,
    heads: HeadCounts,
    /// What the last layer with an indexer chose, `None` while its tokens
    /// read every position.
    chosen: Option<Chosen>,
    /// What each layer that runs twice read the first time.
    first: Vec<Option<Chosen>>,
}

impl LatentPass {
    /// For `layers`, which have passed [`check`], those of `twice` running
    /// twice. Before the command buffer is committed: it writes to buffers.
    pub(crate) fn begin<'m, 'a: 'm>(
        device: &Dev,
        layers: impl Iterator<Item = &'m LatentMetal<'a>>,
        (n, start): (usize, usize),
        rms_eps: f32,
        twice: Range<usize>,
    ) -> Result<Self, MetalError> {
        let mut lens = vec![1; slot::COUNT + twice.len()];
        let mut heads = HeadCounts::default();
        let mut log_position = None;
        for (il, a) in layers.enumerate() {
            let index_gain = a.indexer.as_ref().and_then(|ix| ix.gain);
            log_position = log_position.or(a.gain.or(index_gain).map(|g| g.log_position));
            let at = heads.add(a.n_head).ok_or(MetalError::Unsupported(
                "layers that did not pass the check",
            ))?;
            let kept = match twice.contains(&il) {
                true => slot::COUNT + il - twice.start,
                false => slot::KEPT,
            };
            raise_lens(&mut lens, a, (slot::HEADS[at], kept), n, start);
        }
        if log_position.is_some() {
            raise(&mut lens, slot::LOG_POS, n);
        }
        let pass = Self {
            sc: Scratch::take(device, &lens).ok_or(MetalError::BufferAllocFailed)?,
            n,
            start,
            rms_eps,
            heads,
            chosen: None,
            first: vec![None; twice.len()],
        };
        for (at, &heads) in heads.0.iter().enumerate().filter(|(_, &h)| h > 0) {
            pass.head_slots(at).write(n, heads);
        }
        if let Some(log) = log_position {
            let logs: Vec<f32> = (start..start + n).map(log).collect();
            let written = pass.sc.write(slot::LOG_POS, &logs);
            written.ok_or(MetalError::CommandFailed)?;
        }
        Ok(pass)
    }

    fn buf(&self, i: usize) -> &Buffer {
        self.sc.buf(i)
    }

    /// Of the head count at `at` in [`HeadCounts`].
    fn head_slots(&self, at: usize) -> HeadSlots<'_> {
        let [ids, tiles, lists] = slot::HEADS[at].map(|i| self.buf(i));
        HeadSlots { ids, tiles, lists }
    }

    /// `n` rows of slot `x` normed by `gamma` into `out`.
    fn norm(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        [x, out]: [usize; 2],
        gamma: &Arc<[f32]>,
    ) -> Result<(), MetalError> {
        self.norm_rows(enc, dev, [x, out], gamma, self.n, self.rms_eps)
    }

    /// `rows` rows of slot `x` normed by `gamma` into `out`.
    fn norm_rows(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        [x, out]: [usize; 2],
        gamma: &Arc<[f32]>,
        rows: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        let weight = resident_f32_shared(dev, gamma)?;
        crate::norm::encode_rms_norm_batch(
            enc.span("mla_norm")?,
            dev,
            self.buf(x),
            &weight.buffer,
            self.buf(out),
            gamma.len() as u32,
            rows as u32,
            eps,
        )
    }

    /// Each head's rows of slot `x` through its own matrix into `out`.
    fn by_head(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        w: &HeadsMetal<'_>,
        slots: [usize; 2],
    ) -> Result<(), MetalError> {
        let bound = resident_weight_buffer(dev, w.weights)?;
        let encoder = enc.span("mla_by_head")?;
        let bufs = slots.map(|i| self.buf(i));
        let mut counts = self.heads;
        let at = counts.add(w.heads).ok_or(MetalError::Unsupported(
            "a head count the batch did not begin with",
        ))?;
        encode_by_head(encoder, dev, w, &bound, bufs, self.head_slots(at), self.n)
    }

    /// `each` heads a token of `dim` in slot `x`, turned from channel
    /// `from` on.
    fn turn(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        t: TurnMetal<'_>,
        x: usize,
        shape: (usize, usize, usize),
    ) -> Result<(), MetalError> {
        let at = EncodedPositions::Run(self.start as u32);
        self.turn_at(enc, dev, t, x, shape, (at, self.n))
    }

    /// [`Self::turn`] for `rows` rows, each at the position that `at` gives
    /// it.
    fn turn_at(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        t: TurnMetal<'_>,
        x: usize,
        shape: (usize, usize, usize),
        at: (EncodedPositions<'_>, usize),
    ) -> Result<(), MetalError> {
        encode_turn(enc, dev, t, self.buf(x), shape, at)
    }

    /// `cols` channels of `rows` rows, from slot, channel and row width to
    /// slot, channel and row width.
    fn copy(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        [from, to]: [(usize, usize, usize); 2],
        cols: usize,
        rows: usize,
    ) -> Result<(), MetalError> {
        let at = |(slot, channel, width): (usize, usize, usize)| {
            (At::row(self.buf(slot), channel, 1), width)
        };
        encode_copy_cols(enc.span("mla_copy")?, dev, at(from), at(to), cols, rows)
    }

    /// Slot `x`, `[n][heads][dim]`, by its heads' gains.
    fn gain(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        gain: GainMetal<'_>,
        x: usize,
        dim: usize,
    ) -> Result<(), MetalError> {
        let (x, logs) = (At::of(self.buf(x)), At::of(self.buf(slot::LOG_POS)));
        encode_head_gain(enc.span("mla_gain")?, dev, x, logs, gain, dim, self.n)
    }

    /// The heads' queries, made of `qr`, and the slot they are in.
    fn queries(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        a: &LatentMetal<'_>,
        qr: &Buffer,
    ) -> Result<usize, MetalError> {
        use slot::{ABSORBED, HEAD_Q, Q, STILL};
        let head_q = self.buf(HEAD_Q);
        encode_gemm(enc.span("mla_project")?, dev, &a.q, qr, head_q, self.n)?;
        let tail = a.tail();
        if tail == 0 {
            self.by_head(enc, dev, &a.k_b, [HEAD_Q, ABSORBED])?;
            return Ok(ABSORBED);
        }
        let (rows, head, latent) = (self.n * a.n_head, a.k_head_dim, a.latent);
        let still = head - tail;
        self.copy(
            enc,
            dev,
            [(HEAD_Q, 0, head), (STILL, 0, still)],
            still,
            rows,
        )?;
        self.by_head(enc, dev, &a.k_b, [STILL, ABSORBED])?;
        let w = a.row();
        self.copy(enc, dev, [(ABSORBED, 0, latent), (Q, 0, w)], latent, rows)?;
        let ends = [(HEAD_Q, still, head), (Q, latent, w)];
        self.copy(enc, dev, ends, tail, rows)?;
        if let Some(t) = a.turn {
            self.turn(enc, dev, t, Q, (a.n_head, w, latent))?;
        }
        Ok(Q)
    }

    /// The rows of the batch's positions, by `make`, and the slot they are
    /// in.
    fn rows(
        &self,
        enc: &mut Enc,
        dev: &Dev,
        a: &LatentMetal<'_>,
        make: &RowMakerMetal<'_>,
        x: &Buffer,
    ) -> Result<usize, MetalError> {
        use slot::{LATENT, LOW, RAW, RAW_ROPE, ROPE, ROW};
        let low = self.buf(LOW);
        encode_gemm(enc.span("mla_project")?, dev, &make.kv_a, x, low, self.n)?;
        let rot = a.tail();
        if rot == 0 {
            self.norm(enc, dev, [LOW, LATENT], make.kv_a_norm)?;
            return Ok(LATENT);
        }
        let (n, latent, w) = (self.n, a.latent, a.row());
        self.copy(enc, dev, [(LOW, 0, w), (RAW, 0, latent)], latent, n)?;
        self.norm(enc, dev, [RAW, LATENT], make.kv_a_norm)?;
        self.copy(enc, dev, [(LATENT, 0, latent), (ROW, 0, w)], latent, n)?;
        let tail = (ROW, latent, w);
        match make.rope_norm {
            None => self.copy(enc, dev, [(LOW, latent, w), tail], rot, n)?,
            Some(gamma) => {
                self.copy(enc, dev, [(LOW, latent, w), (RAW_ROPE, 0, rot)], rot, n)?;
                self.norm(enc, dev, [RAW_ROPE, ROPE], gamma)?;
                self.copy(enc, dev, [(ROPE, 0, rot), tail], rot, n)?;
            }
        }
        if let Some(t) = a.turn {
            self.turn(enc, dev, t, ROW, (1, w, latent))?;
        }
        Ok(ROW)
    }

    /// One run of a layer: `x`, `[n][n_embd]`, through `a` into `out`. A
    /// second one reads, under one softmax, its own rows through a window
    /// and those of the first by what the first chose.
    pub(crate) fn encode(
        &mut self,
        enc: &mut Enc,
        dev: &Dev,
        a: &LatentMetal<'_>,
        run: LayerRun<'_>,
        x: &Buffer,
        out: &Buffer,
    ) -> Result<(), MetalError> {
        let n = self.n;
        let other = MetalError::Unsupported("a state made for another model");
        let has_latent = a.q_a.is_some();
        if let Some(latent) = &a.q_a {
            let low = self.buf(slot::LOW);
            encode_gemm(enc.span("mla_project")?, dev, &latent.a, x, low, n)?;
            self.norm(enc, dev, [slot::LOW, slot::QR], latent.norm)?;
        }
        let q = {
            let qr = if has_latent { self.buf(slot::QR) } else { x };
            self.queries(enc, dev, a, qr)?
        };
        if let Some(gain) = a.gain {
            self.gain(enc, dev, gain, q, a.row())?;
        }
        if let Some(make) = &a.rows {
            let Some(held) = &run.own.rows else {
                return Err(other);
            };
            let rows = self.rows(enc, dev, a, make, x)?;
            let encoder = enc.span("mla_store")?;
            store_rows(encoder, dev, self.buf(rows), held, self.start, n)?;
        }
        // `own` has rows only where the layer makes some: one that reads an
        // earlier layer's has none.
        let Some(source) = &run.source.rows else {
            return Err(other);
        };
        let again = matches!(run.twice, Some(Twice::Again { .. }));
        if let Some(ix) = a.indexer.as_ref().filter(|_| !again) {
            let Some(keys) = &run.own.index else {
                return Err(other);
            };
            let to = match run.twice {
                Some(Twice::First { place }) => slot::COUNT + place,
                _ => slot::KEPT,
            };
            let chose = self.index(enc, dev, ix, (keys, to), x, has_latent)?;
            self.chosen = chose.then(|| (ix.blocks(), to));
        }
        if let Some(Twice::First { place }) = run.twice {
            self.first[place] = self.chosen;
        }

        let (w, latent) = (a.row(), a.latent);
        let sinks = a.sinks.map(|s| resident_f32_shared(dev, s)).transpose()?;
        let sinks = sinks.as_ref().map(|s| &*s.buffer);
        let encoder = enc.span("mla_attend")?;
        // The graph divides by the root of `key_length_mla`, not of a
        // row's width.
        let kq_scale = a.score_gain / (a.k_head_dim as f32).sqrt();
        let score = Score::scaled(kq_scale, None).with_values(latent as u32);
        let (held, mask) = match run.twice {
            Some(Twice::Again { place, window }) => {
                let Some(own) = &run.own.rows else {
                    return Err(other);
                };
                let kept = self.first[place].map(|(b, at)| (self.buf(at), b.kept as u32));
                let more = MoreRows {
                    rows: &source.buf,
                    kept,
                    ratio: 1,
                    start: self.start as u32,
                };
                let mask = AttnMask {
                    sinks,
                    window: window as u32,
                    more: Some(more),
                    ..AttnMask::default()
                };
                (own, mask)
            }
            _ => {
                let chosen = self.chosen.filter(|_| a.window.is_none());
                let mask = AttnMask {
                    sinks,
                    window: a.window.map_or(0, |w| w as u32),
                    blocks: chosen.map(|(b, at)| KeptBlocks {
                        ids: self.buf(at),
                        kept: b.kept as u32,
                        block: b.block as u32,
                        own: b.own,
                        by_kv_head: false,
                    }),
                    ..AttnMask::default()
                };
                (source, mask)
            }
        };
        encode_gqa_prefill(
            encoder,
            dev,
            self.buf(q),
            &held.buf,
            &held.buf,
            self.buf(slot::ATTENDED),
            a.n_head as u32,
            1,
            w as u32,
            n as u32,
            self.start as u32,
            score,
            mask,
            PrefillAttnKernel::Auto,
            crate::kv_wire::MetalKvDtype::F16,
        )?;
        let read = match a.tail() {
            0 => slot::ATTENDED,
            _ => {
                let bands = [(slot::ATTENDED, 0, w), (slot::READ, 0, latent)];
                self.copy(enc, dev, bands, latent, n * a.n_head)?;
                slot::READ
            }
        };
        self.by_head(enc, dev, &a.v_b, [read, slot::HEAD_V])?;
        let v = self.buf(slot::HEAD_V);
        if let Some(w) = &a.gate {
            let gates = self.buf(slot::GATE);
            encode_gemm(enc.span("mla_project")?, dev, w, x, gates, n)?;
            // The channels one gate spans: a head's, or one.
            let span = a.n_head * a.v_b.rows / w.rows;
            let (v, gates) = (At::of(v), At::of(gates));
            encode_head_gate(enc.span("mla_gate")?, dev, v, gates, span, n * w.rows)?;
        }
        encode_gemm(enc.span("mla_project")?, dev, &a.wo, v, out, n)
    }
}

/// Raises the scratch to what `a` takes for `n` tokens after `start`, its
/// indexer's choice in slot `kept`.
fn raise_lens(
    lens: &mut [usize],
    a: &LatentMetal<'_>,
    ([ids, tiles, lists], kept): ([usize; 3], usize),
    n: usize,
    start: usize,
) {
    let (heads, latent, w) = (a.n_head, a.latent, a.row());
    let q_lora = a.q_a.as_ref().map_or(0, |q| q.a.rows);
    let mut rows = |slots: &[usize], width: usize| {
        slots.iter().for_each(|&s| raise(lens, s, n * width));
    };
    rows(&[slot::LOW], w.max(q_lora));
    rows(&[slot::QR], q_lora);
    rows(&[slot::HEAD_Q], a.q.rows);
    rows(&[slot::LATENT], latent);
    rows(&[slot::ABSORBED], heads * latent);
    if a.tail() > 0 {
        rows(&[slot::RAW], latent);
        rows(&[slot::ROW], w);
        rows(&[slot::STILL], a.q.rows);
        rows(&[slot::Q], heads * w);
        rows(&[slot::READ], heads * latent);
    }
    rows(&[slot::HEAD_V], heads * a.v_b.rows);
    rows(&[ids, lists], heads);
    if a.rows.as_ref().is_some_and(|r| r.rope_norm.is_some()) {
        rows(&[slot::RAW_ROPE, slot::ROPE], a.tail());
    }
    if let Some(g) = &a.gate {
        rows(&[slot::GATE], g.rows);
    }
    raise(lens, tiles, mm_id_tpe_words(n * heads, heads));
    let answer = crate::attn::answer_len(heads, w, &[n]);
    raise(lens, slot::ATTENDED, answer);
    if let Some(ix) = &a.indexer {
        index::raise_lens(lens, ix, kept, n, start);
    }
}
