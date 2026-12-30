//! One GLM-5.3-Flash batch, encoded into one command buffer.
//!
//! The encoder is serial, so each dispatch reads what the one before it
//! wrote and the scratch is reused layer after layer. An encode error is
//! kept and the rest of the batch encodes nothing; [`Glm5NextRun::finish`]
//! then returns it without committing, and no state has moved.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue,
    MTLDevice,
};

use super::kernels::{self, GateParams, MIX, STREAMS};
use super::{
    Buf, Glm5NextDevice, Glm5NextMetal, HeadsMetal, IndexStore, IndexerMetal, KdaMetal,
    LatentMetal, LayerDevice, MixerMetal, RowStore, SiteMetal,
};
use crate::attn::{encode_gqa_prefill, AttnMask, KeptBlocks, PrefillAttnKernel};
use crate::bind::At;
use crate::block_index::{encode_select_weighted, score_stride, Blocks, HeadWeights};
use crate::gdn::GateAct;
use crate::gdn_chunk::{encode_delta_chunk, ChunkInputs, Decay};
use crate::gdn_head::{encode_conv_silu_strided, encode_l2_norm_heads_rows, ConvRows};
use crate::gdn_prefill::{encode_ffn_block, encode_gemm, raise, slot, stream_lens, Enc};
use crate::gpu::{
    mm_id_tiles, mm_id_tpe_words, resident_f32_shared, resident_weight_buffer, shared_metal,
    MetalError, MulMmSgLaunch,
};
use crate::moe_matmul::{encode_id_product, Feed, IdPlane, IdSlots};
use crate::scratch_pool::Scratch;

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
    /// Between the two factors of a low-rank product, or of a norm.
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
    /// The latent attention: the query latent, the heads' queries before
    /// and after `attn_k_b`, the position's latent, and the answer before
    /// and after `attn_v_b`.
    pub const QR: usize = 16;
    pub const HEAD_Q: usize = 17;
    pub const ABSORBED: usize = 18;
    pub const LATENT: usize = 19;
    pub const ATTENDED: usize = 20;
    pub const HEAD_V: usize = 21;
    /// Every token's slot of every head, and the GEMM's tiles over them.
    pub const HEAD_IDS: usize = 22;
    pub const TILES: usize = 23;
    pub const LISTS: usize = 24;
    /// The indexer: a key before and after its norm, a pool gate, the keys
    /// of the blocks this batch finishes, the queries, the heads' weights,
    /// the scores and the blocks kept.
    pub const RAW_KEY: usize = 25;
    pub const KEY: usize = 26;
    pub const POOL_GATE: usize = 27;
    pub const POOLED: usize = 28;
    pub const QUERY: usize = 29;
    pub const WEIGHTS: usize = 30;
    pub const SCORES: usize = 31;
    pub const KEPT: usize = 32;
    pub const LOGITS: usize = 33;
    pub const COUNT: usize = 34;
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
    /// What the last layer with an indexer chose in `own::KEPT`, `None`
    /// while its tokens read every position.
    chosen: Option<Blocks>,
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
        for (i, data) in [
            (own::STREAMS, &streams[..]),
            (own::QUARTERS, &[1.0 / STREAMS as f32; STREAMS]),
        ] {
            own.write(i, data).ok_or(MetalError::CommandFailed)?;
        }
        if let Some(heads) = latent_layers(model).map(|a| a.n_head).next() {
            write_head_slots(&own, n, heads);
        }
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
            chosen: None,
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
        let (m, n, d) = (self.model, self.n, self.model.n_embd);
        let ones = resident_f32_shared(&self.device, m.ones)?;
        let base = resident_f32_shared(&self.device, site.base)?;
        let encoder = self.enc.span("g5n_hc_mix")?;
        let (dev, own) = (&self.device, &self.own);
        let at = |i: usize| At::of(own.buf(i));
        crate::norm::encode_rms_norm_batch(
            encoder,
            dev,
            own.buf(own::STREAMS),
            &ones.buffer,
            own.buf(own::NORMED),
            m.width() as u32,
            n as u32,
            m.rms_eps,
        )?;
        let (normed, mixes) = (own.buf(own::NORMED), own.buf(own::MIXES));
        encode_gemm(encoder, dev, &site.fun, normed, mixes, n)?;
        let params = GateParams {
            iters: m.sinkhorn_iters,
            eps: m.hc_eps,
            scale: site.scale,
        };
        let (base, gates) = (At::of(&base.buffer), at(own::GATES));
        kernels::encode_gates(encoder, dev, at(own::MIXES), base, gates, n, params)?;
        let (from, to) = (at(own::STREAMS), at(own::REDUCED));
        kernels::encode_reduce(encoder, dev, from, gates, to, n, d, MIX)?;
        self.norm(own::REDUCED, site.norm, None, n)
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
        let encoder = self.enc.span("g5n_hc_write")?;
        let at = |i: usize| At::of(self.own.buf(i));
        let out = At::of(self.sc.buf(slot::OUT));
        let (x, gates) = (at(own::STREAMS), at(own::GATES));
        kernels::encode_write(
            encoder,
            &self.device,
            x,
            out,
            gates,
            self.n,
            self.model.n_embd,
        )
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
                (MixerMetal::Latent(a), LayerDevice::Latent { .. }) => run.latent(a, il)?,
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

    /// Each head's rows of slot `x` through its own matrix into `out`.
    fn by_head(&mut self, w: &HeadsMetal<'_>, x: usize, out: usize) -> Result<(), MetalError> {
        let bound = resident_weight_buffer(&self.device, w.weights)?;
        let encoder = self.enc.span("g5n_by_head")?;
        let buf = |i: usize| self.own.buf(i);
        encode_by_head(
            encoder,
            &self.device,
            w,
            &bound,
            [x, out, own::HEAD_IDS, own::TILES, own::LISTS].map(buf),
            self.n,
        )
    }

    /// `build_dsa_layer` for layer `il`.
    fn latent(&mut self, a: &LatentMetal<'_>, il: usize) -> Result<(), MetalError> {
        let (n, start) = (self.n, self.dev.n_past);
        self.project(&a.q_a, own::LOW)?;
        self.norm(own::LOW, a.q_a_norm, Some(own::QR), n)?;
        let (qr, head_q) = (self.own.buf(own::QR), self.own.buf(own::HEAD_Q));
        encode_gemm(&self.enc.encoder, &self.device, &a.q_b, qr, head_q, n)?;
        self.by_head(&a.k_b, own::HEAD_Q, own::ABSORBED)?;
        self.project(&a.kv_a, own::LOW)?;
        self.norm(own::LOW, a.kv_a_norm, Some(own::LATENT), n)?;
        if let Some(ix) = &a.indexer {
            self.chosen = self.index(ix, il)?.then(|| ix.blocks());
        }

        let LayerDevice::Latent { latents, .. } = &self.dev.layers[il] else {
            return Err(MetalError::Unsupported("a state made for another model"));
        };
        let encoder = self.enc.span("g5n_attend")?;
        let (dev, buf) = (&self.device, |i: usize| self.own.buf(i));
        store_rows(encoder, dev, buf(own::LATENT), latents, start, n)?;
        let width = a.latent();
        // The kernel divides by the root of a row's width, the graph by
        // that of `key_length_mla`.
        let scale = (width as f32 / a.k_head_dim as f32).sqrt();
        let elems = (n * a.n_head * width) as u32;
        crate::elem::encode_scale(encoder, dev, buf(own::ABSORBED), scale, elems)?;
        let mask = AttnMask {
            blocks: self.chosen.map(|b| KeptBlocks {
                ids: buf(own::KEPT),
                kept: b.kept as u32,
                block: b.block as u32,
            }),
            ..AttnMask::default()
        };
        encode_gqa_prefill(
            encoder,
            dev,
            buf(own::ABSORBED),
            &latents.buf,
            &latents.buf,
            buf(own::ATTENDED),
            a.n_head as u32,
            1,
            width as u32,
            n as u32,
            start as u32,
            None,
            mask,
            PrefillAttnKernel::Auto,
            false,
        )?;
        self.by_head(&a.v_b, own::ATTENDED, own::HEAD_V)?;
        let (v, out) = (self.own.buf(own::HEAD_V), self.sc.buf(slot::OUT));
        encode_gemm(&self.enc.encoder, &self.device, &a.wo, v, out, n)
    }

    /// `build_kpool_select` for layer `il`: stores the tokens' keys and
    /// gates and the keys of the blocks they finish. `true` when a token
    /// has more finished blocks than it keeps, and `KEPT` then holds its
    /// choice.
    fn index(&mut self, ix: &IndexerMetal<'_>, il: usize) -> Result<bool, MetalError> {
        let (n, start, b) = (self.n, self.dev.n_past, ix.blocks());
        self.project(&ix.k, own::RAW_KEY)?;
        self.project(&ix.gate, own::POOL_GATE)?;
        let LayerDevice::Latent {
            index:
                Some(IndexStore {
                    keys,
                    gates,
                    pooled,
                    ..
                }),
            ..
        } = &self.dev.layers[il]
        else {
            return Err(MetalError::Unsupported("a state made for another model"));
        };
        let resident = |v| resident_f32_shared(&self.device, v);
        let (w, bias, ape) = (
            resident(ix.k_norm)?,
            resident(ix.k_norm_bias)?,
            resident(ix.ape)?,
        );
        let encoder = self.enc.span("g5n_index_keys")?;
        let (dev, buf) = (&self.device, |i: usize| self.own.buf(i));
        crate::vision::encode_layer_norm_rows(
            encoder,
            dev,
            buf(own::RAW_KEY),
            buf(own::KEY),
            Some(&*w.buffer),
            Some(&*bias.buffer),
            b.dim,
            n,
            ix.k_norm_eps,
        )?;
        store_rows(encoder, dev, buf(own::KEY), keys, start, n)?;
        store_rows(encoder, dev, buf(own::POOL_GATE), gates, start, n)?;
        let (had, finished) = (start / b.block, (start + n) / b.block);
        if finished > had {
            let from = [&*keys.buf, &*gates.buf, &*ape.buffer].map(At::of);
            let (to, new) = (buf(own::POOLED), finished - had);
            kernels::encode_pool(encoder, dev, from, At::of(to), new, had, b.block, b.dim)?;
            store_rows(encoder, dev, to, pooled, had, new)?;
        }
        if finished <= b.kept {
            return Ok(false);
        }
        encode_gemm(encoder, dev, &ix.q_b, buf(own::QR), buf(own::QUERY), n)?;
        let (x, weights) = (self.sc.buf(slot::XN), buf(own::WEIGHTS));
        encode_gemm(encoder, dev, &ix.proj, x, weights, n)?;
        let scale = 1.0 / ((b.heads * b.dim) as f32).sqrt();
        crate::elem::encode_scale(encoder, dev, weights, scale, (n * b.heads) as u32)?;
        encode_select_weighted(
            encoder,
            dev,
            At::of(buf(own::QUERY)),
            At::of(&pooled.buf),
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

    /// The mean of the last token's streams, normed, through `output`.
    fn head(&mut self) -> Result<(), MetalError> {
        let (m, d) = (self.model, self.model.n_embd);
        let encoder = self.enc.span("g5n_output")?;
        let streams = At::row(self.own.buf(own::STREAMS), self.n - 1, m.width());
        let at = |i: usize| At::of(self.own.buf(i));
        let (quarters, to) = (at(own::QUARTERS), at(own::REDUCED));
        kernels::encode_reduce(encoder, &self.device, streams, quarters, to, 1, d, 0)?;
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

/// `n` f32 rows of `rows` into `store` as half, from row `at` on.
fn store_rows(
    encoder: &crate::bind::Enc,
    dev: &crate::bind::Dev,
    rows: &ProtocolObject<dyn MTLBuffer>,
    store: &RowStore,
    at: usize,
    n: usize,
) -> Result<(), MetalError> {
    let (at, elems) = (at * store.width, (n * store.width) as u32);
    crate::elem::encode_f32_to_f16_at(encoder, dev, rows, &store.buf, at, elems)
}

/// `out[t][h] = w[h] · x[t][h]` for `n` tokens, over the slots
/// [`write_head_slots`] wrote.
pub(super) fn encode_by_head(
    encoder: &crate::bind::Enc,
    dev: &crate::bind::Dev,
    w: &HeadsMetal<'_>,
    bound: &crate::gpu::ResidentWeightBuffer,
    [x, out, ids, tiles, lists]: [&ProtocolObject<dyn MTLBuffer>; 5],
    n: usize,
) -> Result<(), MetalError> {
    let plane = IdPlane {
        kind: w.kind,
        w: bound,
        stride: w.stride(),
        row_bytes: w.row_bytes(),
        rows: w.rows,
        n: w.heads,
        scales: w.scales,
        x_per_slot: true,
    };
    let feed = match crate::few_row::plane_takes_gemm(w.kind, w.cols(), n) {
        true => Feed::GemmF32(x),
        false => Feed::PerSlot(x),
    };
    let slots = IdSlots {
        n_tokens: n,
        top_k: w.heads,
        ids,
        tiles,
        lists,
    };
    encode_id_product(encoder, dev, &plane, feed, out, &slots)
}

/// The slots of a product by head: token `t`'s slot `h` is head `h`, and
/// the GEMM lists each head's slots as `moe_mm_id_map0` does an expert's.
fn write_head_slots(own: &Scratch, n: usize, heads: usize) {
    let (ids, tiles, lists) = head_slots(n, heads);
    crate::host_copy::write(own.buf(own::HEAD_IDS), &ids);
    crate::host_copy::write(own.buf(own::TILES), &tiles);
    crate::host_copy::write(own.buf(own::LISTS), &lists);
}

/// Each slot's head, the GEMM's tiles, and each head's slots.
pub(super) fn head_slots(n: usize, heads: usize) -> (Vec<i32>, Vec<u32>, Vec<i32>) {
    let ids = (0..n).flat_map(|_| 0..heads as i32).collect();
    let tiles = mm_id_tiles(&vec![n as u32; heads]);
    let lists = (0..heads)
        .flat_map(|h| (0..n).map(move |t| (t * heads + h) as i32))
        .collect();
    (ids, tiles, lists)
}

fn latent_layers<'m, 'a>(
    model: &'m Glm5NextMetal<'a>,
) -> impl Iterator<Item = &'m LatentMetal<'a>> {
    model.layers.iter().filter_map(|l| match &l.mixer {
        MixerMetal::Latent(a) => Some(a),
        MixerMetal::Linear(_) => None,
    })
}

/// The lengths of a batch's two scratches.
fn scratch_lens(
    dev: &Glm5NextDevice,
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
        let a = match &l.mixer {
            MixerMetal::Linear(k) => {
                rows(&[own::LOW], k.decay[0].rows.max(k.gate[0].rows));
                rows(&[own::BETA], k.n_head);
                rows(&[own::PROJ, own::Q, own::K, own::V], k.d_inner());
                let rest = [own::DECAY, own::OUT_GATE, own::O, own::Y];
                rows(&rest, k.d_inner());
                continue;
            }
            MixerMetal::Latent(a) => a,
        };
        let (heads, latent) = (a.n_head, a.latent());
        rows(&[own::LOW], latent.max(a.q_a.rows));
        rows(&[own::QR], a.q_a.rows);
        rows(&[own::LATENT], latent);
        rows(&[own::HEAD_Q], a.q_b.rows);
        rows(&[own::ABSORBED, own::ATTENDED], heads * latent);
        rows(&[own::HEAD_V], heads * a.v_b.rows);
        rows(&[own::HEAD_IDS, own::LISTS], heads);
        raise(&mut own, own::TILES, mm_id_tpe_words(n * heads, heads));
        let Some(ix) = &a.indexer else { continue };
        let b = ix.blocks();
        let finished = (dev.n_past + n) / b.block;
        for s in [own::RAW_KEY, own::KEY, own::POOL_GATE] {
            raise(&mut own, s, n * b.dim);
        }
        raise(&mut own, own::POOLED, n.div_ceil(b.block) * b.dim);
        if finished > b.kept {
            raise(&mut own, own::QUERY, n * b.heads * b.dim);
            raise(&mut own, own::WEIGHTS, n * b.heads);
            raise(&mut own, own::SCORES, n * score_stride(finished));
            raise(&mut own, own::KEPT, n * b.kept);
        }
    }
    (lens, own)
}
