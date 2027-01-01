//! One Qwen4 batch, encoded into one command buffer.
//!
//! The encoder is serial, so each dispatch reads what the one before it
//! wrote and the scratch is reused layer after layer. An encode error is
//! kept and the rest of the batch encodes nothing; [`Qwen4expRun::finish`]
//! then returns it without committing, and no state has moved.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLDevice,
};

use super::kernels::{self, Shape};
use super::{
    IndexerMetal, LayerDevice, MixerMetal, Qwen4expDevice, Qwen4expMetal, ReduceMetal, SiteMetal,
};
use crate::attn::{AttnMask, KeptBlocks, MetalKvBuffers};
use crate::bind::At;
use crate::block_index::{score_stride, Own};
use crate::gdn_prefill::{
    cols_of, encode_ffn_block, encode_gdn_block, encode_gemm, raise, slot, stream_lens, Enc,
};
use crate::gdn_prefill_attn::PrefillAttnBlock;
use crate::gpu::{resident_f32_shared, shared_metal, MetalError};
use crate::rope::EncodedPositions;
use crate::rope_positions::{ResidentPositions, RopePositions};
use crate::scratch_pool::Scratch;
use crate::streams::Steps;

/// The run's own scratch, beside the blocks' (`gdn_prefill::slot`).
mod own {
    /// `[n][streams][d]`: the residual streams.
    pub const STREAMS: usize = 0;
    pub const NORMED: usize = 1;
    /// The down projection, its low rank after `silu`, and the gates.
    pub const LOW: usize = 2;
    pub const MID: usize = 3;
    pub const GATE: usize = 4;
    /// `[n][streams]`: the write weights before their sigmoid.
    pub const INJECT: usize = 5;
    /// The n-gram embedding: the table's rows, their key and value, the
    /// gated value, and the convolution's input and output.
    pub const FOUND: usize = 6;
    pub const KEYS: usize = 7;
    pub const VALUES: usize = 8;
    pub const GATED: usize = 9;
    pub const CONV_IN: usize = 10;
    pub const CONV_OUT: usize = 11;
    /// The indexer: the raw keys, the keys of the blocks this batch
    /// finishes, the queries, their scores and the blocks kept.
    pub const RAW: usize = 12;
    pub const POOLED: usize = 13;
    pub const QUERY: usize = 14;
    pub const SCORES: usize = 15;
    pub const KEPT: usize = 16;
    pub const LOGITS: usize = 17;
    /// An MTP block's input, `[n * streams][2 * d]`.
    pub const PAIRS: usize = 18;
    /// The streams handed back.
    pub const TAPPED: usize = 19;
    pub const COUNT: usize = 20;
}

/// What a batch starts from.
#[derive(Clone, Copy)]
pub enum InputRows<'r> {
    /// `[n][d]`: the tokens' embedding, copied to every stream.
    Embedded(&'r [f32]),
    /// `[n * streams][2 * d]`: what [`Qwen4expMetal::pair`] projects.
    Pairs(&'r [f32]),
    /// `[n][streams][d]`: the streams themselves.
    Streams(&'r [f32]),
}

/// Where a batch's rows are for the rotations, `[t, y, x, z]` each, apart
/// from which rows of the sequence they are: the two part at an image.
#[derive(Clone, Copy, Default)]
pub struct Positions<'r> {
    pub rows: &'r [[usize; 4]],
    /// The key of each block of the indexer that the batch finishes.
    pub blocks: &'r [[usize; 4]],
    /// Which of the four turns each band.
    pub band_stream: &'r [u8],
}

impl Positions<'_> {
    fn upload(
        &self,
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        pos: &[[usize; 4]],
    ) -> Result<Option<ResidentPositions>, MetalError> {
        if pos.is_empty() {
            return Ok(None);
        }
        let band_stream = self.band_stream;
        let at = RopePositions::Streams { pos, band_stream };
        at.upload(device, pos.len(), band_stream.len()).map(Some)
    }
}

/// What a batch is to hand back.
#[derive(Clone, Copy)]
pub struct Wanted {
    /// Rows of logits: none, the last token's, or every token's.
    pub logit_rows: usize,
    /// Every token's streams after the last layer.
    pub streams: bool,
}

/// What it handed back, empty where not wanted.
#[derive(Default)]
pub struct Answer {
    pub logits: Vec<f32>,
    pub streams: Vec<f32>,
}

/// One batch in flight. See the module docs.
pub struct Qwen4expRun<'d, 'a> {
    dev: &'d mut Qwen4expDevice,
    model: &'d Qwen4expMetal<'a>,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    enc: Enc,
    ended: bool,
    /// The blocks' scratch, and the run's own.
    sc: Scratch,
    own: Scratch,
    /// The batch's tokens, and the rows still carried: one, once the last
    /// layer has read them all.
    tokens: usize,
    rows: usize,
    /// [`Positions`], one upload for every layer.
    rows_at: Option<ResidentPositions>,
    blocks_at: Option<ResidentPositions>,
    want: Wanted,
    err: Option<MetalError>,
}

impl<'d, 'a> Qwen4expRun<'d, 'a> {
    /// Starts a batch after what `dev` holds. `found` is what the n-gram
    /// table holds for its tokens, empty without one. `model` is the one
    /// `dev` was made for.
    pub fn begin(
        dev: &'d mut Qwen4expDevice,
        model: &'d Qwen4expMetal<'a>,
        input: InputRows<'_>,
        found: &[f32],
        at: Positions<'_>,
        want: Wanted,
    ) -> Result<Self, MetalError> {
        let (d, width) = (model.n_embd, model.width());
        let (rows, per_token) = match input {
            InputRows::Embedded(rows) => (rows, d),
            InputRows::Pairs(rows) => (rows, 2 * width),
            InputRows::Streams(rows) => (rows, width),
        };
        let n = rows.len() / per_token;
        let wanted = match input {
            InputRows::Embedded(_) if model.ple.is_some() => n * d,
            _ => 0,
        };
        let paired = matches!(input, InputRows::Pairs(_));
        // Streams have been through the layers.
        let mixes = !matches!(input, InputRows::Streams(_));
        if n == 0
            || rows.len() != n * per_token
            || found.len() != wanted
            || mixes && !model.placed(dev.n_past, n, &at)
            || paired && model.pair.is_none()
            || want.logit_rows > n
        {
            return Err(MetalError::Unsupported("a batch of another shape"));
        }
        dev.stores().try_for_each(|s| s.reserve(n))?;
        let shared = shared_metal()?;
        let device = shared.device.clone();
        let (lens, mut own_lens) = scratch_lens(dev, model, n);
        own_lens[own::LOGITS] = (want.logit_rows * model.output.rows).max(1);
        if paired {
            own_lens[own::PAIRS] = rows.len();
        }
        if want.streams {
            own_lens[own::TAPPED] = n * width;
        }
        let take =
            |lens: &[usize]| Scratch::take(&device, lens).ok_or(MetalError::BufferAllocFailed);
        let (sc, own) = (take(&lens)?, take(&own_lens)?);
        let copied: Vec<f32>;
        let (to, rows) = match input {
            InputRows::Embedded(rows) => {
                copied = rows
                    .chunks_exact(d)
                    .flat_map(|row| std::iter::repeat_n(row, model.streams).flatten().copied())
                    .collect();
                (own::STREAMS, &copied[..])
            }
            InputRows::Pairs(rows) => (own::PAIRS, rows),
            InputRows::Streams(rows) => (own::STREAMS, rows),
        };
        own.write(to, rows).ok_or(MetalError::CommandFailed)?;
        if !found.is_empty() {
            own.write(own::FOUND, found)
                .ok_or(MetalError::CommandFailed)?;
        }
        let (rows_at, blocks_at) = (at.upload(&device, at.rows)?, at.upload(&device, at.blocks)?);
        let cmd = shared
            .queue
            .commandBuffer()
            .ok_or(MetalError::CommandFailed)?;
        let enc = Enc {
            encoder: cmd
                .computeCommandEncoder()
                .ok_or(MetalError::CommandFailed)?,
            spans: crate::kernel_timing::SpanClock::begin(&device, 48 * (model.layers.len() + 1)),
            cmd,
            residual: Default::default(),
        };
        let mut run = Self {
            dev,
            model,
            device,
            enc,
            ended: false,
            sc,
            own,
            tokens: n,
            rows: n,
            rows_at,
            blocks_at,
            want,
            err: None,
        };
        if let (true, Some(proj)) = (paired, &model.pair) {
            run.guarded(|run| {
                let encoder = run.enc.span("q4x_mtp_input")?;
                let (from, to) = (run.own.buf(own::PAIRS), run.own.buf(own::STREAMS));
                encode_gemm(encoder, &run.device, proj, from, to, n * model.streams)
            });
        }
        Ok(run)
    }

    /// The logits after rows of streams, with no layer run.
    pub fn project(model: &Qwen4expMetal<'_>, streams: &[f32]) -> Result<Vec<f32>, MetalError> {
        let mut nothing = Qwen4expDevice {
            n_past: 0,
            layers: Vec::new(),
            history: None,
        };
        let want = Wanted {
            logit_rows: streams.len() / model.width(),
            streams: false,
        };
        let input = InputRows::Streams(streams);
        let run = Qwen4expRun::begin(&mut nothing, model, input, &[], Positions::default(), want)?;
        Ok(run.finish()?.logits)
    }

    fn shape(&self) -> Shape {
        Shape {
            n: self.rows,
            streams: self.model.streams,
            d: self.model.n_embd,
        }
    }

    /// Runs `f` unless an earlier step failed, keeping its error.
    fn guarded(&mut self, f: impl FnOnce(&mut Self) -> Result<(), MetalError>) {
        if self.err.is_none() {
            self.err = f(self).err();
        }
    }

    /// Every stream of `x` normed by its own gamma into `out`.
    fn norm_streams(
        &mut self,
        x: usize,
        gamma: &std::sync::Arc<[f32]>,
        out: usize,
    ) -> Result<(), MetalError> {
        let s = self.shape();
        let gamma = resident_f32_shared(&self.device, gamma)?;
        let encoder = self.enc.span("q4x_norm")?;
        crate::norm::encode_rms_norm_streams(
            encoder,
            &self.device,
            self.own.buf(x),
            &gamma.buffer,
            s.streams,
            self.own.buf(out),
            s.d,
            s.n * s.streams,
            self.model.eps,
        )
    }

    /// `build_hc_mix` into `slot::XN`: `rest` rows of the down projection
    /// past the low rank go to `INJECT`.
    fn reduce(&mut self, r: &ReduceMetal<'_>, rest: usize, steps: Steps) -> Result<(), MetalError> {
        let s = self.shape();
        self.norm_streams(own::STREAMS, r.norm, own::NORMED)?;
        let rank = cols_of(&r.up);
        let encoder = self.enc.span("q4x_hc_mix")?;
        let (dev, own) = (&self.device, &self.own);
        let at = |i: usize| At::of(own.buf(i));
        encode_gemm(
            encoder,
            dev,
            &r.down,
            own.buf(own::NORMED),
            own.buf(own::LOW),
            s.n,
        )?;
        kernels::encode_low(
            encoder,
            dev,
            at(own::LOW),
            at(own::MID),
            at(own::INJECT),
            s.n,
            (rank, rest),
            s.mean(),
        )?;
        encode_gemm(
            encoder,
            dev,
            &r.up,
            own.buf(own::MID),
            own.buf(own::GATE),
            s.n,
        )?;
        kernels::encode_reduce(
            encoder,
            dev,
            at(own::NORMED),
            at(own::GATE),
            At::of(self.sc.buf(slot::XN)),
            s,
            steps,
        )
    }

    fn read(&mut self, site: &SiteMetal<'_>) {
        self.guarded(|run| {
            let s = run.shape();
            let Some(inject) = &site.inject else {
                return run.reduce(&site.reduce, s.streams, Steps::Fused);
            };
            run.reduce(&site.reduce, 0, Steps::Fused)?;
            let encoder = run.enc.span("q4x_hc_inject")?;
            let out = run.own.buf(own::INJECT);
            encode_gemm(
                encoder,
                &run.device,
                inject,
                run.own.buf(own::NORMED),
                out,
                s.n,
            )?;
            crate::elem::encode_scale(
                encoder,
                &run.device,
                out,
                s.mean(),
                (s.n * s.streams) as u32,
            )
        });
    }

    /// The streams reduced in front of layer `il`'s mixer.
    pub fn read_mixer(&mut self, il: usize) {
        self.read(&self.model.layers[il].hc_attn);
    }

    /// The streams reduced in front of layer `il`'s feed-forward.
    pub fn read_ffn(&mut self, il: usize) {
        self.read(&self.model.layers[il].hc_ffn);
    }

    /// `build_hc_combine`: the sublayer's answer added to every stream.
    pub fn write(&mut self) {
        self.guarded(|run| {
            let s = run.shape();
            let encoder = run.enc.span("q4x_hc_combine")?;
            let at = |i: usize| At::of(run.own.buf(i));
            kernels::encode_write(
                encoder,
                &run.device,
                at(own::STREAMS),
                At::of(run.sc.buf(slot::OUT)),
                at(own::INJECT),
                s,
            )
        });
    }

    /// `build_ple`: what the n-gram table holds, added to the streams.
    pub fn n_gram(&mut self) {
        let model = self.model;
        self.guarded(|run| {
            let (Some(p), Some(history)) = (&model.ple, run.dev.history.clone()) else {
                return Err(MetalError::Unsupported("a model without an n-gram table"));
            };
            let s = run.shape();
            let width = s.streams * s.d;
            let encoder = run.enc.span("q4x_ple_kv")?;
            for (m, out) in [(&p.key, own::KEYS), (&p.value, own::VALUES)] {
                let found = run.own.buf(own::FOUND);
                encode_gemm(encoder, &run.device, m, found, run.own.buf(out), s.n)?;
            }
            // The convolution's input and output are not read yet: each
            // normed operand takes one.
            run.norm_streams(own::KEYS, p.key_norm, own::CONV_IN)?;
            run.norm_streams(own::STREAMS, p.query_norm, own::NORMED)?;
            let encoder = run.enc.span("q4x_ple_gate")?;
            kernels::encode_match(
                encoder,
                &run.device,
                [own::CONV_IN, own::NORMED, own::VALUES].map(|i| At::of(run.own.buf(i))),
                At::of(run.own.buf(own::GATED)),
                s,
            )?;
            run.norm_streams(own::GATED, p.conv_norm, own::CONV_IN)?;
            let taps = resident_f32_shared(&run.device, p.conv)?;
            let encoder = run.enc.span("q4x_ple_conv")?;
            crate::gdn_head::encode_conv_silu_strided(
                encoder,
                &run.device,
                crate::gdn_head::ConvRows {
                    width,
                    d_conv: p.kernel(),
                    dilation: p.dilation,
                    state: &history,
                    taps: &taps.buffer,
                    bias: None,
                    x: (run.own.buf(own::CONV_IN), 0),
                    x_stride: width,
                    out: run.own.buf(own::CONV_OUT),
                    rows: s.n,
                },
            )?;
            for add in [own::GATED, own::CONV_OUT] {
                crate::elem::encode_vec_add(
                    encoder,
                    &run.device,
                    run.own.buf(own::STREAMS),
                    run.own.buf(add),
                    s.len() as u32,
                )?;
            }
            Ok(())
        });
    }

    /// Layer `il`'s token mixer over the reduced streams.
    pub fn mixer(&mut self, il: usize) {
        let model = self.model;
        self.guarded(|run| {
            let start = run.dev.n_past;
            let rows_at = run.rows_at.as_ref();
            let rows_at = rows_at.ok_or(MetalError::Unsupported("rows without positions"))?;
            let rows_at = rows_at.encoded();
            match (&model.layers[il].mixer, &run.dev.layers[il]) {
                (MixerMetal::Linear(g), LayerDevice::Linear { ssm, conv }) => {
                    encode_gdn_block(&mut run.enc, &run.device, g, ssm, conv, &run.sc, run.rows)
                }
                (MixerMetal::Full { attn, indexer, .. }, LayerDevice::Full { kv, index }) => {
                    let mut mask = AttnMask::default();
                    if let (Some(ix), Some(keys)) = (indexer, index) {
                        let step = IndexStep {
                            enc: &mut run.enc,
                            device: &run.device,
                            x: run.sc.buf(slot::XN),
                            own: &run.own,
                            n: run.rows,
                            start,
                            rows_at,
                            blocks_at: run.blocks_at.as_ref(),
                            eps: model.eps,
                        };
                        if step.encode(ix, attn, keys)? {
                            mask.blocks = Some(KeptBlocks {
                                ids: run.own.buf(own::KEPT),
                                kept: ix.kept as u32,
                                block: ix.block as u32,
                                own: Own::Scored,
                                by_kv_head: false,
                            });
                        }
                    }
                    crate::gdn_prefill_attn::encode_attn_block(
                        &mut run.enc,
                        &run.device,
                        attn,
                        kv,
                        &run.sc,
                        run.rows,
                        rows_at,
                        mask,
                    )
                }
                _ => Err(MetalError::Unsupported("a state made for another model")),
            }
        });
    }

    /// The rows past the last layer's mixer that give no answer, dropped
    /// (`crop_before_nextn`, `crop_after_nextn`).
    pub fn crop(&mut self) {
        self.guarded(|run| {
            let s = run.shape();
            if s.n == 1 {
                return Ok(());
            }
            let encoder = run.enc.span("q4x_crop")?;
            for (buf, width) in [
                (run.own.buf(own::STREAMS), s.streams * s.d),
                (run.own.buf(own::INJECT), s.streams),
                (run.sc.buf(slot::OUT), s.d),
            ] {
                let last = At::row(buf, s.n - 1, width);
                kernels::encode_take(encoder, &run.device, last, At::of(buf), width)?;
            }
            run.rows = 1;
            Ok(())
        });
    }

    /// The streams copied to where they are read back from: a crop may
    /// follow.
    pub fn tap(&mut self) {
        self.guarded(|run| {
            let len = run.shape().len();
            let encoder = run.enc.span("q4x_tap")?;
            let at = |i: usize| At::of(run.own.buf(i));
            let (from, to) = (at(own::STREAMS), at(own::TAPPED));
            kernels::encode_take(encoder, &run.device, from, to, len)
        });
    }

    /// Layer `il`'s feed-forward over the reduced streams.
    pub fn ffn(&mut self, il: usize) {
        let ffn = &self.model.layers[il].ffn;
        self.guarded(|run| {
            let (n, d) = (run.rows, run.model.n_embd);
            encode_ffn_block(&mut run.enc, &run.device, ffn, &run.sc, n, d)?;
            if ffn.routed.is_none() {
                return Ok(());
            }
            let encoder = run.enc.span("q4x_moe_sum")?;
            crate::elem::encode_vec_add(
                encoder,
                &run.device,
                run.sc.buf(slot::OUT),
                run.sc.buf(slot::MOE_OUT),
                (n * d) as u32,
            )
        });
    }

    /// Commits the batch and waits for it, once, its output encoded first
    /// where logits are wanted: the walk has left the rows that give them.
    pub fn finish(mut self) -> Result<Answer, MetalError> {
        let (model, want) = (self.model, self.want);
        if want.logit_rows > 0 {
            self.guarded(|run| {
                if run.rows != want.logit_rows {
                    return Err(MetalError::Unsupported("other rows than those asked for"));
                }
                run.reduce(&model.head, 0, Steps::Apart)?;
                let encoder = run.enc.span("q4x_output")?;
                encode_gemm(
                    encoder,
                    &run.device,
                    &model.output,
                    run.sc.buf(slot::XN),
                    run.own.buf(own::LOGITS),
                    want.logit_rows,
                )
            });
        }
        self.enc.encoder.endEncoding();
        self.ended = true;
        if let Some(e) = self.err.take() {
            return Err(e);
        }
        let clock = crate::timing::SubmitClock::start();
        crate::timing::commit_wait_note(&self.enc.cmd, "qwen4exp", 16, clock);
        self.enc.spans.take().finish(&self.enc.cmd, "qwen4exp", 4);
        if self.enc.cmd.status() != MTLCommandBufferStatus::Completed {
            return Err(MetalError::CommandFailed);
        }
        let n = self.tokens;
        self.dev.stores().for_each(|s| s.seq_len += n);
        self.dev.n_past += n;
        let read = |i: usize, n: usize| match n {
            0 => Vec::new(),
            n => crate::host_copy::read(self.own.buf(i), n),
        };
        Ok(Answer {
            logits: read(own::LOGITS, want.logit_rows * model.output.rows),
            streams: read(own::TAPPED, usize::from(want.streams) * n * model.width()),
        })
    }
}

impl Drop for Qwen4expRun<'_, '_> {
    /// A run dropped before [`Qwen4expRun::finish`] still ends its
    /// encoder: Metal asserts on one released open. Nothing is committed.
    fn drop(&mut self) {
        if !self.ended {
            self.enc.encoder.endEncoding();
        }
    }
}

/// The lengths of a batch's two scratches.
fn scratch_lens(
    dev: &Qwen4expDevice,
    model: &Qwen4expMetal<'_>,
    n: usize,
) -> ([usize; slot::COUNT], [usize; own::COUNT]) {
    let (d, width) = (model.n_embd, model.streams * model.n_embd);
    let mut lens = stream_lens(n, d);
    // The residual is the streams, in the run's own scratch.
    lens[slot::H] = 1;
    let mut own = [1; own::COUNT];
    for s in [own::STREAMS, own::NORMED, own::GATE] {
        own[s] = n * width;
    }
    own[own::INJECT] = n * model.streams;
    let mut reduce = |r: &ReduceMetal<'_>| {
        raise(&mut own, own::LOW, n * r.down.rows);
        raise(&mut own, own::MID, n * cols_of(&r.up));
    };
    reduce(&model.head);
    for l in &model.layers {
        reduce(&l.hc_attn.reduce);
        reduce(&l.hc_ffn.reduce);
    }
    if model.ple.is_some() {
        for s in [own::KEYS, own::GATED, own::CONV_IN, own::CONV_OUT] {
            own[s] = n * width;
        }
        for s in [own::FOUND, own::VALUES] {
            own[s] = n * d;
        }
    }
    for (l, state) in model.layers.iter().zip(&dev.layers) {
        l.ffn.raise_lens(&mut lens, n);
        match (&l.mixer, state) {
            (MixerMetal::Linear(g), _) => g.raise_lens(&mut lens, n),
            (MixerMetal::Full { attn, indexer, .. }, LayerDevice::Full { kv, .. }) => {
                attn.raise_lens(kv, &mut lens, n);
                let Some(ix) = indexer else { continue };
                let b = ix.blocks();
                let finished = (dev.n_past + n) / b.block;
                raise(&mut own, own::RAW, n * b.dim);
                raise(&mut own, own::POOLED, n.div_ceil(b.block) * b.dim);
                if finished > b.kept {
                    raise(&mut own, own::QUERY, n * b.heads * b.dim);
                    raise(&mut own, own::SCORES, n * score_stride(finished));
                    raise(&mut own, own::KEPT, n * b.kept);
                }
            }
            _ => {}
        }
    }
    (lens, own)
}

/// `build_qsa_sel` for the `n` rows from row `start` on, `x` the layer's
/// input.
struct IndexStep<'r> {
    enc: &'r mut Enc,
    device: &'r Retained<ProtocolObject<dyn MTLDevice>>,
    x: &'r ProtocolObject<dyn MTLBuffer>,
    own: &'r Scratch,
    n: usize,
    start: usize,
    rows_at: EncodedPositions<'r>,
    /// Of the blocks the batch finishes, if any.
    blocks_at: Option<&'r ResidentPositions>,
    eps: f32,
}

impl IndexStep<'_> {
    /// Stores the tokens' raw keys and those of the blocks they finish.
    /// `true` when a token has more finished blocks than it keeps, and
    /// `KEPT` then holds its choice.
    fn encode(
        self,
        ix: &IndexerMetal<'_>,
        attn: &PrefillAttnBlock<'_>,
        keys: &MetalKvBuffers,
    ) -> Result<bool, MetalError> {
        let (dev, n, start) = (self.device, self.n, self.start);
        let b = ix.blocks();
        let buf = |i: usize| self.own.buf(i);
        let encoder = self.enc.span("q4x_index_keys")?;
        encode_gemm(encoder, dev, &ix.wk, self.x, buf(own::RAW), n)?;
        let count = (n * b.dim) as u32;
        crate::elem::encode_f32_to_f16_at(
            encoder,
            dev,
            buf(own::RAW),
            &keys.k,
            start * b.dim,
            count,
        )?;
        let rope = attn
            .layer_rope
            .ok_or(MetalError::Unsupported("no rotation"))?;
        let divisors = match rope.freq_factors {
            Some(f) => Some(resident_f32_shared(dev, f)?),
            None => None,
        };
        let turn = |rows: &ProtocolObject<dyn MTLBuffer>,
                    heads: usize,
                    at: EncodedPositions<'_>,
                    count: usize| {
            crate::rope::encode_rope_batch(
                encoder,
                dev,
                attn.rope.on(&rope),
                rows,
                heads as u32,
                b.dim as u32,
                rope.theta,
                at,
                count as u32,
                divisors.as_ref().map(|f| &*f.buffer),
            )
        };
        let (had, finished) = (start / b.block, (start + n) / b.block);
        if finished > had {
            let pooled = buf(own::POOLED);
            let new = finished - had;
            kernels::encode_pool(encoder, dev, At::of(&keys.k), At::of(pooled), new, had, b)?;
            let gamma = resident_f32_shared(dev, ix.k_norm)?;
            crate::norm::encode_rms_norm_per_head_batch(
                encoder,
                dev,
                pooled,
                &gamma.buffer,
                1,
                b.dim as u32,
                new as u32,
                self.eps,
            )?;
            let at = self
                .blocks_at
                .ok_or(MetalError::Unsupported("blocks without positions"))?;
            turn(pooled, 1, at.encoded(), new)?;
            crate::elem::encode_f32_to_f16_at(
                encoder,
                dev,
                pooled,
                &keys.v,
                had * b.dim,
                (new * b.dim) as u32,
            )?;
        }
        if finished <= b.kept {
            return Ok(false);
        }
        let query = buf(own::QUERY);
        encode_gemm(encoder, dev, &ix.wq, self.x, query, n)?;
        let gamma = resident_f32_shared(dev, ix.q_norm)?;
        crate::norm::encode_rms_norm_per_head_batch(
            encoder,
            dev,
            query,
            &gamma.buffer,
            b.heads as u32,
            b.dim as u32,
            n as u32,
            self.eps,
        )?;
        turn(query, b.heads, self.rows_at, n)?;
        kernels::encode_select(
            encoder,
            dev,
            At::of(query),
            At::of(&keys.v),
            At::of(buf(own::SCORES)),
            At::of(buf(own::KEPT)),
            score_stride(finished),
            n,
            start,
            b,
        )?;
        Ok(true)
    }
}
