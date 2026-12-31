//! One DeepSeek-V4 batch: one command buffer where every expert is in
//! memory, and as few as [`super::routed`]'s caller asks for where not.
//!
//! The encoder is serial, so each dispatch reads what the one before it
//! wrote and the scratch is reused layer after layer. An encode error is
//! kept and the rest of the batch encodes nothing; [`Deepseek4Run::finish`]
//! then returns it, and the sequence is as long as it was.

use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder};

use super::{
    AttentionMetal, Compressed, CompressorMetal, Deepseek4Device, Deepseek4Metal, IndexerMetal,
    LayerDevice, RopeMetal,
};
use crate::attn::{encode_gqa_prefill, AttnMask, MoreRows, PrefillAttnKernel, RowsAt};
use crate::bind::{At, Dev};
use crate::block_index::{encode_select_weighted, score_stride, HeadWeights};
use crate::block_pool::{encode_pool, Pool};
use crate::by_head::{encode_by_head, HeadSlots};
use crate::gdn_prefill::{encode_gemm, raise, slot, stream_lens, Enc};
use crate::gpu::{
    mm_id_tpe_words, resident_f32_shared, resident_weight_buffer, shared_metal, MetalError,
    MulMmSgLaunch,
};
use crate::rope::{encode_rope_batch, EncodedPositions, MetalRope, MetalRopeLayout};
use crate::row_store::store_rows;
use crate::scratch_pool::Scratch;
use crate::streams::{
    encode_gates, encode_reduce, encode_site_read, encode_site_write, GateParams, HcForm,
    SiteMetal, StreamBufs, MIX, STREAMS,
};

/// The run's own scratch, beside the feed-forward's (`gdn_prefill::slot`).
pub(super) mod own {
    /// `crate::streams::StreamBufs`.
    pub const STREAMS: usize = 0;
    pub const NORMED: usize = 1;
    pub const MIXES: usize = 2;
    pub const GATES: usize = 3;
    pub const REDUCED: usize = 4;
    /// A projection before its norm.
    pub const LOW: usize = 5;
    /// The low-rank query, the heads' queries, the token's row, the heads'
    /// answers, and those through their group's `attn_output_a`.
    pub const QR: usize = 6;
    pub const Q: usize = 7;
    pub const KV: usize = 8;
    pub const ATTENDED: usize = 9;
    pub const OUT_LOW: usize = 10;
    /// Every token's slot of every head group, and the GEMM's tiles.
    pub const GROUP_IDS: usize = 11;
    pub const TILES: usize = 12;
    pub const LISTS: usize = 13;
    /// A compressor's two projections, and the blocks this batch finishes
    /// before and after their norm.
    pub const COMP_KV: usize = 14;
    pub const COMP_GATE: usize = 15;
    pub const POOLED: usize = 16;
    pub const BLOCKS: usize = 17;
    /// The indexer's queries, its heads' weights, the scores and the blocks
    /// kept.
    pub const QUERY: usize = 18;
    pub const WEIGHTS: usize = 19;
    pub const SCORES: usize = 20;
    pub const KEPT: usize = 21;
    pub const LOGITS: usize = 22;
    /// Every layer's choice of experts, `[n_layer][n * top_k]`, and their
    /// weights.
    pub const ROUTES: usize = 23;
    pub const ROUTE_WEIGHTS: usize = 24;
    /// The slots of one layer's choice, and its weights where some expert
    /// is not held (`crate::moe_slot_map::encode_ids_to_held_slots`).
    pub const SLOTS: usize = 25;
    pub const HELD_WEIGHTS: usize = 26;
    /// What a layer's experts are added to, a layer after the other
    /// (`super::super::routed`).
    pub const SAVED: usize = 27;
    pub const COUNT: usize = 28;
}

/// One batch in flight. See the module docs.
pub struct Deepseek4Run<'d, 'a> {
    dev: &'d mut Deepseek4Device,
    pub(super) model: &'d Deepseek4Metal<'a>,
    pub(super) device: Dev,
    pub(super) enc: Enc,
    pub(super) ended: bool,
    /// Whether [`Self::enc`] holds work.
    pub(super) encoded: bool,
    /// Committed and not waited for, in order.
    pub(super) in_flight: Vec<Retained<ProtocolObject<dyn MTLCommandBuffer>>>,
    /// The feed-forward's scratch, and the run's own.
    pub(super) sc: Scratch,
    pub(super) own: Scratch,
    pub(super) n: usize,
    want_logits: bool,
    /// Whether the logits are encoded after the last layer as it is.
    pub(super) headed: bool,
    pub(super) counts: Submissions,
    pub(super) err: Option<MetalError>,
}

/// What a batch cost in command buffers and waits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Submissions {
    pub submitted: u64,
    pub waits: u64,
}

impl<'d, 'a> Deepseek4Run<'d, 'a> {
    /// Starts a batch after what `dev` holds, from the tokens' embedding
    /// `[n][n_embd]`. `model` is the one `dev` was made for, its
    /// hash-routed layers with this batch's experts.
    pub fn begin(
        dev: &'d mut Deepseek4Device,
        model: &'d Deepseek4Metal<'a>,
        rows: &[f32],
        want_logits: bool,
    ) -> Result<Self, MetalError> {
        let d = model.n_embd;
        let n = rows.len() / d;
        if n == 0 || rows.len() != n * d {
            return Err(MetalError::Unsupported("a batch of another shape"));
        }
        dev.reserve(n)?;
        let shared = shared_metal()?;
        let device = shared.device.clone();
        let (lens, mut own_lens) = scratch_lens(dev, model, n);
        if want_logits {
            own_lens[own::LOGITS] = model.output.rows;
        }
        let take =
            |lens: &[usize]| Scratch::take(&device, lens).ok_or(MetalError::BufferAllocFailed);
        let (sc, own) = (take(&lens)?, take(&own_lens)?);
        let streams: Vec<f32> = rows
            .chunks_exact(d)
            .flat_map(|row| std::iter::repeat_n(row, STREAMS).flatten().copied())
            .collect();
        own.write(own::STREAMS, &streams)
            .ok_or(MetalError::CommandFailed)?;
        if let Some(l) = model.layers.first() {
            group_slots(&own).write(n, l.attn.o_a.heads);
        }
        let enc = super::routed::open(&device, model.layers.len())?;
        Ok(Self {
            dev,
            model,
            device,
            enc,
            ended: false,
            encoded: false,
            in_flight: Vec::new(),
            sc,
            own,
            n,
            want_logits,
            headed: false,
            counts: Submissions::default(),
            err: None,
        })
    }

    /// Runs `f` unless an earlier step failed, keeping its error.
    pub(super) fn guarded(&mut self, f: impl FnOnce(&mut Self) -> Result<(), MetalError>) {
        if self.err.is_none() && self.ended {
            // Not before there is something to encode: a queue has room for
            // 64 command buffers, and one never committed keeps its place.
            match super::routed::open(&self.device, self.model.layers.len()) {
                Ok(enc) => (self.enc, self.ended) = (enc, false),
                Err(e) => self.err = Some(e),
            }
        }
        if self.err.is_none() {
            self.encoded = true;
            self.err = f(self).err();
        }
    }

    /// The streams reduced in front of a sublayer and normed, into
    /// `slot::XN`; its gates stay for [`Self::write`].
    pub(super) fn read(&mut self, site: &SiteMetal<'_>) -> Result<(), MetalError> {
        let (bufs, out) = (stream_bufs(&self.own), self.sc.buf(slot::XN));
        let p = self.model.streams();
        encode_site_read(&mut self.enc, &self.device, p, site, bufs, out, self.n)
    }

    /// The sublayer's answer in `slot::OUT` given to the streams.
    pub(super) fn write(&mut self) -> Result<(), MetalError> {
        let (bufs, out) = (stream_bufs(&self.own), self.sc.buf(slot::OUT));
        let d = self.model.n_embd;
        encode_site_write(&mut self.enc, &self.device, bufs, out, self.n, d)
    }

    /// Layer `il`'s attention, inside its hyper-connection.
    pub fn mixer(&mut self, il: usize) {
        let layer = &self.model.layers[il];
        self.guarded(|run| {
            run.read(&layer.hc_attn)?;
            run.attend(&layer.attn, il)?;
            run.write()
        });
    }

    /// The layer's input through `m` into `own` slot `out`.
    fn project(&mut self, m: &MulMmSgLaunch<'_>, out: usize) -> Result<(), MetalError> {
        let encoder = self.enc.span("ds4_project")?;
        let x = self.sc.buf(slot::XN);
        encode_gemm(encoder, &self.device, m, x, self.own.buf(out), self.n)
    }

    /// `rows` rows of `own` slot `x` normed by `gamma` into slot `out`.
    fn norm(
        &mut self,
        x: usize,
        gamma: &Arc<[f32]>,
        out: usize,
        rows: usize,
    ) -> Result<(), MetalError> {
        let weight = resident_f32_shared(&self.device, gamma)?;
        let encoder = self.enc.span("ds4_norm")?;
        crate::norm::encode_rms_norm_batch(
            encoder,
            &self.device,
            self.own.buf(x),
            &weight.buffer,
            self.own.buf(out),
            gamma.len() as u32,
            rows as u32,
            self.model.rms_eps,
        )
    }

    /// `rows` rows of `heads` heads of `dim` in `own` slot `x` turned by
    /// `rope` with the band divisors `by`, row `r` as position `from + r`.
    fn turn(
        &mut self,
        rope: RopeMetal<'_>,
        by: &Arc<[f32]>,
        x: usize,
        (rows, heads, dim): (usize, usize, usize),
        from: usize,
    ) -> Result<(), MetalError> {
        let divisors = resident_f32_shared(&self.device, by)?;
        let encoder = self.enc.span("ds4_rope")?;
        let kernel = MetalRope {
            layout: MetalRopeLayout::Norm,
            rot_dim: Some(rope.n_rot),
            attn_factor: rope.mscale,
            yarn: None,
        };
        encode_rope_batch(
            encoder,
            &self.device,
            kernel,
            RowsAt::after_f32(self.own.buf(x), dim - rope.n_rot),
            heads as u32,
            dim as u32,
            rope.freq_base,
            EncodedPositions::Run(from as u32),
            rows as u32,
            Some(&divisors.buffer),
        )
    }

    /// `build_attention_impl` for layer `il`.
    fn attend(&mut self, a: &AttentionMetal<'_>, il: usize) -> Result<(), MetalError> {
        let (n, start) = (self.n, self.dev.n_past);
        let (nh, hd, rope) = (a.n_head, a.head_dim(), a.rope);
        self.project(&a.q_a, own::LOW)?;
        self.norm(own::LOW, a.q_a_norm, own::QR, n)?;
        let ones = resident_f32_shared(&self.device, a.ones)?;
        let encoder = self.enc.span("ds4_query")?;
        let (qr, q) = (self.own.buf(own::QR), self.own.buf(own::Q));
        encode_gemm(encoder, &self.device, &a.q_b, qr, q, n)?;
        crate::norm::encode_rms_norm_per_head_batch(
            encoder,
            &self.device,
            q,
            &ones.buffer,
            nh as u32,
            hd as u32,
            n as u32,
            self.model.rms_eps,
        )?;
        self.turn(rope, rope.divisors, own::Q, (n, nh, hd), start)?;
        self.project(&a.kv, own::LOW)?;
        self.norm(own::LOW, a.kv_norm, own::KV, n)?;
        self.turn(rope, rope.divisors, own::KV, (n, 1, hd), start)?;
        let encoder = self.enc.span("ds4_store")?;
        let raw = &self.dev.layers[il].raw;
        let at = start - raw.first;
        store_rows(
            encoder,
            &self.device,
            self.own.buf(own::KV),
            &raw.rows,
            at,
            n,
        )?;
        if let Some(c) = &a.compressor {
            self.compress(c, rope, il, None)?;
        }
        let chosen = match &a.indexer {
            Some(ix) => self.choose(ix, rope, il)?,
            None => false,
        };

        let sinks = resident_f32_shared(&self.device, a.sinks)?;
        let encoder = self.enc.span("ds4_attend")?;
        let LayerDevice {
            raw, compressed, ..
        } = &self.dev.layers[il];
        let kept = a.indexer.as_ref().filter(|_| chosen);
        let mask = AttnMask {
            sinks: Some(&sinks.buffer),
            window: a.window as u32,
            more: compressed.as_ref().map(|c| MoreRows {
                rows: &c.blocks.buf,
                kept: kept.map(|ix| (self.own.buf(own::KEPT), ix.kept as u32)),
                ratio: c.ratio as u32,
                start: start as u32,
            }),
            ..AttnMask::default()
        };
        encode_gqa_prefill(
            encoder,
            &self.device,
            self.own.buf(own::Q),
            &raw.rows.buf,
            &raw.rows.buf,
            self.own.buf(own::ATTENDED),
            nh as u32,
            1,
            hd as u32,
            n as u32,
            (start - raw.first) as u32,
            crate::attn::Score::per_head_width(None),
            mask,
            PrefillAttnKernel::Auto,
            false,
        )?;
        self.turn(rope, rope.back, own::ATTENDED, (n, nh, hd), start)?;
        let bound = resident_weight_buffer(&self.device, a.o_a.weights)?;
        let encoder = self.enc.span("ds4_output")?;
        let (slots, low) = (group_slots(&self.own), self.own.buf(own::OUT_LOW));
        let io = [self.own.buf(own::ATTENDED), low];
        encode_by_head(encoder, &self.device, &a.o_a, &bound, io, slots, n)?;
        encode_gemm(
            encoder,
            &self.device,
            &a.o_b,
            low,
            self.sc.buf(slot::OUT),
            n,
        )
    }

    /// Stores the batch's projected rows for `c` on layer `il`, and the
    /// blocks they finish: normed, turned, and folded where `c` is the
    /// indexer's.
    fn compress(
        &mut self,
        c: &CompressorMetal<'_>,
        rope: RopeMetal<'_>,
        il: usize,
        indexer: Option<&IndexerMetal<'_>>,
    ) -> Result<(), MetalError> {
        let (n, start, dim) = (self.n, self.dev.n_past, c.norm.len());
        self.project(&c.kv, own::COMP_KV)?;
        self.project(&c.gate, own::COMP_GATE)?;
        let ape = resident_f32_shared(&self.device, c.ape)?;
        let store = compressed(&self.dev.layers[il], indexer.is_some())?;
        let encoder = self.enc.span("ds4_compress")?;
        let (dev, buf) = (&self.device, |i: usize| self.own.buf(i));
        for (rows, window) in [(own::COMP_KV, &store.kv), (own::COMP_GATE, &store.gates)] {
            store_rows(
                encoder,
                dev,
                buf(rows),
                &window.rows,
                start - window.first,
                n,
            )?;
        }
        let (had, finished) = (start / c.ratio, (start + n) / c.ratio);
        let new = finished - had;
        if new == 0 {
            return Ok(());
        }
        let from = [&*store.kv.rows.buf, &*store.gates.rows.buf, &*ape.buffer].map(At::of);
        let pool = Pool {
            first: had,
            blocks: new,
            block: c.ratio,
            dim,
            overlap: c.overlap,
            base: store.kv.first,
            half: false,
        };
        encode_pool(encoder, dev, from, At::of(buf(own::POOLED)), pool)?;
        self.norm(own::POOLED, c.norm, own::BLOCKS, new)?;
        self.turn(rope, c.divisors, own::BLOCKS, (new, 1, dim), had)?;
        let encoder = self.enc.span("ds4_compress")?;
        let blocks = self.own.buf(own::BLOCKS);
        if let Some(ix) = indexer {
            let plan = ix.fold();
            crate::hadamard::encode_fold_rows(
                encoder,
                &self.device,
                blocks,
                dim,
                new,
                &plan,
                None,
            )?;
        }
        let store = compressed(&self.dev.layers[il], indexer.is_some())?;
        store_rows(encoder, &self.device, blocks, &store.blocks, had, new)
    }

    /// The indexer of layer `il`: stores the keys of the blocks the batch
    /// finishes. `true` when a token has more finished blocks than it
    /// keeps, and `KEPT` then holds its choice.
    fn choose(
        &mut self,
        ix: &IndexerMetal<'_>,
        rope: RopeMetal<'_>,
        il: usize,
    ) -> Result<bool, MetalError> {
        self.compress(&ix.keys, rope, il, Some(ix))?;
        let (n, start, b) = (self.n, self.dev.n_past, ix.blocks());
        let finished = (start + n) / b.block;
        if finished <= b.kept {
            return Ok(false);
        }
        let encoder = self.enc.span("ds4_index_query")?;
        let (qr, query) = (self.own.buf(own::QR), self.own.buf(own::QUERY));
        encode_gemm(encoder, &self.device, &ix.q_b, qr, query, n)?;
        self.turn(rope, rope.divisors, own::QUERY, (n, b.heads, b.dim), start)?;
        self.project(&ix.proj, own::WEIGHTS)?;
        let encoder = self.enc.span("ds4_index")?;
        let (dev, buf) = (&self.device, |i: usize| self.own.buf(i));
        let (query, weights) = (buf(own::QUERY), buf(own::WEIGHTS));
        let plan = ix.fold();
        crate::hadamard::encode_fold_rows(encoder, dev, query, b.dim, n * b.heads, &plan, None)?;
        let scale = 1.0 / ((b.heads * b.dim) as f32).sqrt();
        crate::elem::encode_scale(encoder, dev, weights, scale, (n * b.heads) as u32)?;
        let keys = &compressed(&self.dev.layers[il], true)?.blocks;
        encode_select_weighted(
            encoder,
            dev,
            At::of(query),
            At::of(&keys.buf),
            At::of(buf(own::SCORES)),
            At::of(buf(own::KEPT)),
            score_stride(finished),
            n,
            start,
            b,
            HeadWeights::PerToken(At::of(weights)),
        )?;
        Ok(true)
    }

    /// `build_hc_head` for the last token's streams, normed, through
    /// `output`.
    fn head(&mut self) -> Result<(), MetalError> {
        let (m, d) = (self.model, self.model.n_embd);
        let resident = |v| resident_f32_shared(&self.device, v);
        let (ones, base, norm) = (
            resident(m.ones)?,
            resident(m.hc_head.base)?,
            resident(m.output_norm)?,
        );
        let encoder = self.enc.span("ds4_output_head")?;
        let (dev, buf) = (&self.device, |i: usize| self.own.buf(i));
        let streams = At::row(buf(own::STREAMS), self.n - 1, m.width());
        let width = m.width() as u32;
        let normed = buf(own::NORMED);
        crate::norm::encode_rms_norm_at(
            encoder,
            dev,
            streams.buf,
            streams.off,
            &ones.buffer,
            normed,
            0,
            width,
            m.rms_eps,
        )?;
        encode_gemm(encoder, dev, &m.hc_head.fun, normed, buf(own::MIXES), 1)?;
        let params = GateParams {
            form: HcForm::DeepSeek,
            iters: 0,
            eps: m.hc_eps,
            scale: [m.hc_head.scale; 3],
        };
        let at = |i: usize| At::of(buf(i));
        let (mixes, gates) = (at(own::MIXES), at(own::GATES));
        encode_gates(
            encoder,
            dev,
            mixes,
            At::of(&base.buffer),
            gates,
            1,
            STREAMS,
            params,
        )?;
        encode_reduce(
            encoder,
            dev,
            streams,
            gates,
            at(own::REDUCED),
            1,
            (STREAMS, d),
            STREAMS,
        )?;
        let x = self.sc.buf(slot::XN);
        let reduced = buf(own::REDUCED);
        let weight = &norm.buffer;
        crate::norm::encode_rms_norm(encoder, dev, reduced, weight, x, d as u32, m.rms_eps)?;
        encode_gemm(encoder, dev, &m.output, x, buf(own::LOGITS), 1)
    }

    /// Encodes the logits after what is encoded, if they are wanted.
    /// [`Self::finish`] does where it was not done.
    pub fn output(&mut self) {
        if self.want_logits && !self.headed {
            self.guarded(Self::head);
            self.headed = true;
        }
    }

    /// Commits what is left of the batch and waits for it. The last token's
    /// logits, empty where not wanted.
    pub fn finish(mut self) -> Result<(Vec<f32>, Submissions), MetalError> {
        self.output();
        self.settle();
        if let Some(e) = self.err.take() {
            return Err(e);
        }
        self.dev.n_past += self.n;
        let logits = match self.want_logits {
            true => crate::host_copy::read(self.own.buf(own::LOGITS), self.model.output.rows),
            false => Vec::new(),
        };
        Ok((logits, self.counts))
    }
}

impl Drop for Deepseek4Run<'_, '_> {
    /// A run dropped early still ends its encoder: Metal asserts on one
    /// released open. What was committed is waited for, since the scratch
    /// goes back to its pool and the caller's pins go after this.
    fn drop(&mut self) {
        if !self.ended {
            self.enc.encoder.endEncoding();
        }
        self.wait_out();
    }
}

/// The layer's compressed history, or its indexer's.
fn compressed(layer: &LayerDevice, index: bool) -> Result<&Compressed, MetalError> {
    match index {
        true => layer.index.as_ref(),
        false => layer.compressed.as_ref(),
    }
    .ok_or(MetalError::Unsupported("a state made for another model"))
}

fn stream_bufs(own: &Scratch) -> StreamBufs<'_> {
    StreamBufs {
        streams: own.buf(own::STREAMS),
        normed: own.buf(own::NORMED),
        mixes: own.buf(own::MIXES),
        gates: own.buf(own::GATES),
        reduced: own.buf(own::REDUCED),
    }
}

fn group_slots(own: &Scratch) -> HeadSlots<'_> {
    HeadSlots {
        ids: own.buf(own::GROUP_IDS),
        tiles: own.buf(own::TILES),
        lists: own.buf(own::LISTS),
    }
}

/// The lengths of a batch's two scratches.
fn scratch_lens(
    dev: &Deepseek4Device,
    model: &Deepseek4Metal<'_>,
    n: usize,
) -> ([usize; slot::COUNT], [usize; own::COUNT]) {
    let d = model.n_embd;
    let mut lens = stream_lens(n, d);
    // The residual is the streams, in the run's own scratch.
    lens[slot::H] = 1;
    let mut own = [1; own::COUNT];
    for (s, width) in [
        (own::STREAMS, model.width()),
        (own::NORMED, model.width()),
        (own::MIXES, MIX),
        (own::GATES, MIX),
        (own::REDUCED, d),
    ] {
        own[s] = n * width;
    }
    let (layers, held) = (model.layers.len(), model.streams_experts());
    if held && n <= super::routed::GUESSED_ROWS {
        own[own::SAVED] = layers * super::routed::saved_len(n, d);
    }
    for l in &model.layers {
        l.ffn.raise_lens(&mut lens, n);
        let entries = n * l.ffn.routed.as_ref().map_or(0, |r| r.moe.top_k);
        for s in [own::ROUTES, own::ROUTE_WEIGHTS] {
            raise(&mut own, s, layers * entries);
        }
        for s in [own::SLOTS, own::HELD_WEIGHTS] {
            raise(&mut own, s, entries);
        }
        let a = &l.attn;
        let (heads, hd, groups) = (a.n_head, a.head_dim(), a.o_a.heads);
        let mut rows = |slots: &[usize], width: usize| {
            slots.iter().for_each(|&s| raise(&mut own, s, n * width));
        };
        rows(&[own::LOW], hd.max(a.q_a.rows));
        rows(&[own::QR], a.q_a.rows);
        rows(&[own::Q, own::ATTENDED], heads * hd);
        rows(&[own::KV], hd);
        rows(&[own::OUT_LOW], groups * a.o_a.rows);
        rows(&[own::GROUP_IDS, own::LISTS], groups);
        raise(&mut own, own::TILES, mm_id_tpe_words(n * groups, groups));
        let compressors = a
            .compressor
            .iter()
            .chain(a.indexer.iter().map(|ix| &ix.keys));
        for c in compressors {
            raise(&mut own, own::COMP_KV, n * c.width());
            raise(&mut own, own::COMP_GATE, n * c.width());
            let blocks = n.div_ceil(c.ratio) * c.norm.len();
            raise(&mut own, own::POOLED, blocks);
            raise(&mut own, own::BLOCKS, blocks);
        }
        let Some(ix) = &a.indexer else { continue };
        let b = ix.blocks();
        let finished = (dev.n_past + n) / b.block;
        if finished > b.kept {
            raise(&mut own, own::QUERY, n * b.heads * b.dim);
            raise(&mut own, own::WEIGHTS, n * b.heads);
            raise(&mut own, own::SCORES, n * score_stride(finished));
            raise(&mut own, own::KEPT, n * b.kept);
        }
    }
    (lens, own)
}
