//! One GLM-5.3-Flash batch, encoded into one command buffer.
//!
//! The encoder is serial, so each dispatch reads what the one before it
//! wrote and the scratch is reused layer after layer. An encode error is
//! kept and the rest of the batch encodes nothing; [`Glm5NextRun::finish`]
//! then returns it without committing, and no state has moved.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLDevice,
};

use super::kernels;
use super::{Buf, Glm5NextDevice, Glm5NextMetal, KdaMetal, LayerDevice, MixerMetal, SiteMetal};
use crate::bind::At;
use crate::gdn::GateAct;
use crate::gdn_chunk::{encode_delta_chunk, ChunkInputs, Decay};
use crate::gdn_head::{encode_conv_silu_strided, encode_l2_norm_heads_rows, ConvRows};
use crate::gdn_prefill::{encode_ffn_block, encode_gemm, raise, slot, stream_lens, Enc};
use crate::gpu::{resident_f32_shared, shared_metal, MetalError, MulMmSgLaunch};
use crate::latent_attn::{LatentPass, LayerRun};
use crate::scratch_pool::Scratch;
use crate::streams::{
    encode_reduce, encode_site_read, encode_site_write, StreamBufs, MIX, STREAMS,
};

/// `build_gdn_l2_norm`'s epsilon (`glm5-next.cpp:832`).
const L2_EPS: f32 = 1e-6;

/// The run's own scratch, beside the feed-forward's (`gdn_prefill::slot`).
mod own {
    /// `[n][4][d]`: the residual streams, and those normed.
    pub const STREAMS: usize = 0;
    pub const NORMED: usize = 1;
    /// `[n][24]`: a site's products, and the gates they give.
    pub const MIXES: usize = 2;
    pub const GATES: usize = 3;
    /// The streams reduced to one, before the sublayer's norm.
    pub const REDUCED: usize = 4;
    /// Four quarters: the gates of the output's mean.
    pub const QUARTERS: usize = 5;
    /// Between the two factors of a low-rank product.
    pub const LOW: usize = 6;
    /// The delta attention: a projection, Q, K and V out of their
    /// convolutions, the log decay, `beta`, the output gate, and the
    /// output before and after it.
    pub const PROJ: usize = 7;
    pub const Q: usize = 8;
    pub const K: usize = 9;
    pub const V: usize = 10;
    pub const DECAY: usize = 11;
    pub const BETA: usize = 12;
    pub const OUT_GATE: usize = 13;
    pub const O: usize = 14;
    pub const Y: usize = 15;
    pub const LOGITS: usize = 16;
    pub const COUNT: usize = 17;
}

/// One batch in flight. See the module docs.
pub struct Glm5NextRun<'d, 'a> {
    dev: &'d mut Glm5NextDevice,
    model: &'d Glm5NextMetal<'a>,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    enc: Enc,
    ended: bool,
    /// The feed-forward's scratch, and the run's own.
    sc: Scratch,
    own: Scratch,
    n: usize,
    latents: LatentPass,
    want_logits: bool,
    err: Option<MetalError>,
}

impl<'d, 'a> Glm5NextRun<'d, 'a> {
    /// Starts a batch after what `dev` holds, from the tokens' embedding
    /// `[n][n_embd]`. `model` is the one `dev` was made for.
    pub fn begin(
        dev: &'d mut Glm5NextDevice,
        model: &'d Glm5NextMetal<'a>,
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
        let (lens, mut own_lens) = scratch_lens(model, n);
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
        for (i, data) in [
            (own::STREAMS, &streams[..]),
            (own::QUARTERS, &[1.0 / STREAMS as f32; STREAMS]),
        ] {
            own.write(i, data).ok_or(MetalError::CommandFailed)?;
        }
        let batch = (n, dev.n_past);
        let layers = model.latent_layers();
        let latents = LatentPass::begin(&device, layers, batch, model.rms_eps, 0..0)?;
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
            residual_scale: None,
        };
        Ok(Self {
            dev,
            model,
            device,
            enc,
            ended: false,
            sc,
            own,
            n,
            latents,
            want_logits,
            err: None,
        })
    }

    /// Runs `f` unless an earlier step failed, keeping its error.
    fn guarded(&mut self, f: impl FnOnce(&mut Self) -> Result<(), MetalError>) {
        if self.err.is_none() {
            self.err = f(self).err();
        }
    }

    /// The streams reduced in front of a sublayer and normed, into
    /// `slot::XN`; its gates stay for [`Self::write`].
    fn read(&mut self, site: &SiteMetal<'_>) -> Result<(), MetalError> {
        let (bufs, out) = (stream_bufs(&self.own), self.sc.buf(slot::XN));
        let p = self.model.streams();
        encode_site_read(&mut self.enc, &self.device, p, site, bufs, out, self.n)
    }

    /// `n` rows of `own` slot `x` normed by `gamma` into `out`, `None` for
    /// `slot::XN`.
    fn norm(
        &mut self,
        x: usize,
        gamma: &std::sync::Arc<[f32]>,
        out: Option<usize>,
        n: usize,
    ) -> Result<(), MetalError> {
        let weight = resident_f32_shared(&self.device, gamma)?;
        let encoder = self.enc.span("g5n_norm")?;
        crate::norm::encode_rms_norm_batch(
            encoder,
            &self.device,
            self.own.buf(x),
            &weight.buffer,
            out.map_or(self.sc.buf(slot::XN), |o| self.own.buf(o)),
            gamma.len() as u32,
            n as u32,
            self.model.rms_eps,
        )
    }

    /// The sublayer's answer in `slot::OUT` given to the streams.
    fn write(&mut self) -> Result<(), MetalError> {
        let (bufs, out) = (stream_bufs(&self.own), self.sc.buf(slot::OUT));
        let d = self.model.n_embd;
        encode_site_write(&mut self.enc, &self.device, bufs, out, self.n, d)
    }

    /// Layer `il`'s token mixer, inside its hyper-connection.
    pub fn mixer(&mut self, il: usize) {
        let layer = &self.model.layers[il];
        self.guarded(|run| {
            run.read(&layer.hc_attn)?;
            // The stores' buffers, held apart from `run`.
            match (&layer.mixer, &run.dev.layers[il]) {
                (MixerMetal::Linear(k), LayerDevice::Linear { ssm, conv }) => {
                    let (ssm, conv) = (ssm.clone(), conv.clone());
                    run.delta(k, &ssm, &conv)?;
                }
                (MixerMetal::Latent(a), LayerDevice::Latent(store)) => {
                    let (x, out) = (run.sc.buf(slot::XN), run.sc.buf(slot::OUT));
                    let once = LayerRun {
                        own: store,
                        source: store,
                        twice: None,
                    };
                    run.latents
                        .encode(&mut run.enc, &run.device, a, once, x, out)?;
                }
                _ => return Err(MetalError::Unsupported("a state made for another model")),
            }
            run.write()
        });
    }

    /// Layer `il`'s feed-forward, inside its hyper-connection.
    pub fn ffn(&mut self, il: usize) {
        let layer = &self.model.layers[il];
        self.guarded(|run| {
            run.read(&layer.hc_ffn)?;
            let (n, d) = (run.n, run.model.n_embd);
            encode_ffn_block(&mut run.enc, &run.device, &layer.ffn, &run.sc, n, d)?;
            if layer.ffn.routed.is_some() {
                let encoder = run.enc.span("g5n_moe_sum")?;
                let (out, experts) = (run.sc.buf(slot::OUT), run.sc.buf(slot::MOE_OUT));
                crate::elem::encode_vec_add(encoder, &run.device, out, experts, (n * d) as u32)?;
            }
            run.write()
        });
    }

    /// The layer's input through `m` into `own` slot `out`.
    fn project(&mut self, m: &MulMmSgLaunch<'_>, out: usize) -> Result<(), MetalError> {
        let encoder = self.enc.span("g5n_project")?;
        let x = self.sc.buf(slot::XN);
        encode_gemm(encoder, &self.device, m, x, self.own.buf(out), self.n)
    }

    /// `b · (a · x)` into `own` slot `out`.
    fn low_rank(&mut self, [a, b]: &[MulMmSgLaunch<'_>; 2], out: usize) -> Result<(), MetalError> {
        self.project(a, own::LOW)?;
        let (low, out) = (self.own.buf(own::LOW), self.own.buf(out));
        encode_gemm(&self.enc.encoder, &self.device, b, low, out, self.n)
    }

    /// `build_kda_layer`.
    fn delta(&mut self, k: &KdaMetal<'_>, ssm: &Buf, conv: &[Buf; 3]) -> Result<(), MetalError> {
        let (n, heads, dim) = (self.n, k.n_head, k.head_dim);
        self.low_rank(&k.decay, own::DECAY)?;
        self.project(&k.beta, own::BETA)?;
        self.low_rank(&k.gate, own::OUT_GATE)?;
        for (i, out) in [own::Q, own::K, own::V].into_iter().enumerate() {
            self.project(&k.qkv[i], own::PROJ)?;
            let taps = resident_f32_shared(&self.device, k.taps[i])?;
            let encoder = self.enc.span("g5n_kda_conv")?;
            let rows = ConvRows {
                width: k.d_inner(),
                d_conv: k.d_conv,
                dilation: 1,
                state: &conv[i],
                taps: &taps.buffer,
                bias: None,
                x: (self.own.buf(own::PROJ), 0),
                x_stride: k.d_inner(),
                out: self.own.buf(out),
                rows: n,
            };
            encode_conv_silu_strided(encoder, &self.device, rows)?;
        }
        let (bias, a) = (
            resident_f32_shared(&self.device, k.decay_bias)?,
            resident_f32_shared(&self.device, k.a)?,
        );
        let norm = resident_f32_shared(&self.device, k.norm)?;
        let encoder = self.enc.span("g5n_kda")?;
        let (dev, buf) = (&self.device, |i: usize| self.own.buf(i));
        for x in [own::Q, own::K] {
            let width = k.d_inner();
            encode_l2_norm_heads_rows(encoder, dev, buf(x), 0, dim, heads, n, width, L2_EPS)?;
        }
        let (g, bias, a) = (
            At::of(buf(own::DECAY)),
            At::of(&bias.buffer),
            At::of(&a.buffer),
        );
        kernels::encode_decay(encoder, dev, g, bias, a, n, (heads, dim), k.lower_bound)?;
        kernels::encode_sigmoid(encoder, dev, At::of(buf(own::BETA)), n * heads)?;
        encode_delta_chunk(
            encoder,
            dev,
            k.shape(),
            n,
            ssm,
            ChunkInputs {
                q: (buf(own::Q), 0),
                k: (buf(own::K), 0),
                v: (buf(own::V), 0),
                row_stride: 0,
                decay: Decay::PerChannel,
            },
            buf(own::DECAY),
            buf(own::BETA),
            buf(own::O),
        )?;
        crate::gdn::encode_gated_norm(
            encoder,
            dev,
            n * heads,
            dim,
            self.model.rms_eps,
            GateAct::Sigmoid,
            buf(own::O),
            buf(own::OUT_GATE),
            &norm.buffer,
            buf(own::Y),
        )?;
        encode_gemm(encoder, dev, &k.wo, buf(own::Y), self.sc.buf(slot::OUT), n)
    }

    /// The mean of the last token's streams, normed, through `output`.
    fn head(&mut self) -> Result<(), MetalError> {
        let (m, d) = (self.model, self.model.n_embd);
        let encoder = self.enc.span("g5n_output")?;
        let streams = At::row(self.own.buf(own::STREAMS), self.n - 1, m.width());
        let at = |i: usize| At::of(self.own.buf(i));
        let (quarters, to) = (at(own::QUARTERS), at(own::REDUCED));
        encode_reduce(encoder, &self.device, streams, quarters, to, 1, d, 0)?;
        self.norm(own::REDUCED, m.output_norm, None, 1)?;
        let (x, logits) = (self.sc.buf(slot::XN), self.own.buf(own::LOGITS));
        encode_gemm(&self.enc.encoder, &self.device, &m.output, x, logits, 1)
    }

    /// Commits the batch and waits for it, once. The last token's logits,
    /// empty where not wanted.
    pub fn finish(mut self) -> Result<Vec<f32>, MetalError> {
        if self.want_logits {
            self.guarded(Self::head);
        }
        self.enc.encoder.endEncoding();
        self.ended = true;
        if let Some(e) = self.err.take() {
            return Err(e);
        }
        let clock = crate::timing::SubmitClock::start();
        crate::timing::commit_wait_note(&self.enc.cmd, "glm5-next", 16, clock);
        self.enc.spans.take().finish(&self.enc.cmd, "glm5-next", 4);
        if self.enc.cmd.status() != MTLCommandBufferStatus::Completed {
            return Err(MetalError::CommandFailed);
        }
        self.dev.n_past += self.n;
        Ok(match self.want_logits {
            true => crate::host_copy::read(self.own.buf(own::LOGITS), self.model.output.rows),
            false => Vec::new(),
        })
    }
}

impl Drop for Glm5NextRun<'_, '_> {
    /// A run dropped before [`Glm5NextRun::finish`] still ends its
    /// encoder: Metal asserts on one released open. Nothing is committed.
    fn drop(&mut self) {
        if !self.ended {
            self.enc.encoder.endEncoding();
        }
    }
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

/// The lengths of a batch's two scratches.
fn scratch_lens(
    model: &Glm5NextMetal<'_>,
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
    own[own::QUARTERS] = STREAMS;
    for l in &model.layers {
        l.ffn.raise_lens(&mut lens, n);
        let mut rows = |slots: &[usize], width: usize| {
            slots.iter().for_each(|&s| raise(&mut own, s, n * width));
        };
        if let MixerMetal::Linear(k) = &l.mixer {
            rows(&[own::LOW], k.decay[0].rows.max(k.gate[0].rows));
            rows(&[own::BETA], k.n_head);
            rows(&[own::PROJ, own::Q, own::K, own::V], k.d_inner());
            let rest = [own::DECAY, own::OUT_GATE, own::O, own::Y];
            rows(&rest, k.d_inner());
        }
    }
    (lens, own)
}
