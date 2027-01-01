//! One Metis 1.6 batch, encoded into one command buffer.
//!
//! The encoder is serial, so each dispatch reads what the one before it
//! wrote and the scratch is reused layer after layer. An encode error
//! commits nothing, and after any error the sequence is as it was.

use std::sync::Arc;

use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

use super::kernels::{self, Act, Bank, Choice};
use super::{
    AffineMetal, AttentionMetal, FeatureMoeMetal, JoinedMetal, LayerDevice, Metis16Device,
    Metis16Metal, MixerMetal, SiteMetal,
};
use crate::bind::{At, Dev};
use crate::block_index::encode_take;
use crate::copy_cols::encode_copy_cols;
use crate::few_row::IdOp;
use crate::gdn_prefill::{encode_gemm, raise, slot, stream_lens, Enc};
use crate::glu::{encode_glu_act, GluMetal};
use crate::gpu::{
    encode_routed_products, encode_routed_sum, moe_packed_resident, resident_f32_shared,
    routed_scratch, shared_metal, MetalError, MulMmSgLaunch, Pass, PlaneSlots, Products,
};
use crate::mem_ranges::MemRanges;
use crate::moe_ids::IdsBinding;
use crate::rope::EncodedPositions;
use crate::scratch_pool::Scratch;
use crate::ssm_decode::{encode_mamba2_on, Mamba2Bufs, Mamba2Weights};
use crate::streams::{encode_reduce, encode_write};

/// The run's own scratch, beside the blocks' (`gdn_prefill::slot`).
mod own {
    /// `[n][streams][n_embd]`: the residual streams.
    pub const X: usize = 0;
    /// `[n][n_embd]`: the streams as a sublayer reads them, before its norm;
    /// their mean, that of the end of the pass before, and the difference;
    /// and the mean of what the streams found in the memory.
    pub const READ: usize = 1;
    pub const MEAN: usize = 2;
    pub const BEFORE: usize = 3;
    pub const DIFF: usize = 4;
    pub const RETRIEVED: usize = 5;
    /// Each stream's query and what it finds, and that as the streams are
    /// wide.
    pub const QUERY: usize = 6;
    pub const FOUND: usize = 7;
    pub const BLENDED: usize = 8;
    /// `[n][entries][n_mem]`.
    pub const KEYS: usize = 9;
    pub const VALUES: usize = 10;
    pub const ENTRY: usize = 11;
    /// The terms of a sum of products.
    pub const PARTS: [usize; 4] = [12, 13, 14, 15];
    /// `[n][features]`: the end of a pass', and the routing history.
    pub const FEATURES: usize = 16;
    pub const HISTORY: usize = 17;
    /// `[n][latent + features]`: what the router sees.
    pub const SEEN: usize = 18;
    pub const CLASSES: usize = 19;
    pub const IDS: usize = 20;
    pub const WEIGHTS: usize = 21;
    /// `[n][features + 3]`: the summary, the entropy, the confidence and the
    /// continuation.
    pub const META: usize = 22;
    /// `[n]`: the continuation and its logit.
    pub const CONT: usize = 23;
    pub const CONT_LOGIT: usize = 24;
    /// The fused projection, and its low-rank term's two products.
    pub const QKV: usize = 25;
    pub const LORA: usize = 26;
    pub const LOW: usize = 27;
    /// `[n][latent]`: the experts' input, that in halves, and their sum.
    pub const LATENT: usize = 28;
    pub const LATENT16: usize = 29;
    pub const SUM: usize = 30;
    /// The shared expert's.
    pub const GATE: usize = 31;
    pub const UP: usize = 32;
    pub const SHARED: usize = 33;
    pub const LOGITS: usize = 34;
    pub const COUNT: usize = 35;
}

/// What a batch's layers share.
struct Batch<'d> {
    device: Dev,
    enc: Enc,
    sc: Scratch,
    own: Scratch,
    n: usize,
    /// Tokens before the batch.
    start: usize,
    side: usize,
    layers: &'d [LayerDevice],
    model: &'d Metis16Metal<'d>,
    /// Entries a token's memory has so far.
    held: usize,
    /// Whether a layer has routed.
    routed: bool,
}

/// Runs the tokens whose embedding is `rows`, `[n][n_embd]`, after what
/// `dev` holds. The last one's logits, empty where not wanted. `model` is the
/// one `dev` was made for.
pub fn run_batch(
    dev: &mut Metis16Device,
    model: &Metis16Metal<'_>,
    rows: &[f32],
    want_logits: bool,
) -> Result<Vec<f32>, MetalError> {
    let d = model.n_embd;
    let n = rows.len() / d;
    let slots = model.layers.len() * model.passes;
    if n == 0 || rows.len() != n * d || dev.layers.len() != slots {
        return Err(MetalError::Unsupported("a batch of another shape"));
    }
    for l in &mut dev.layers {
        if let LayerDevice::Attention(kv) = l {
            kv.reserve(n)?;
        }
    }
    let shared = shared_metal()?;
    let device = shared.device.clone();
    let (lens, own_lens) = scratch_lens(model, &dev.layers, n);
    let take = |lens: &[usize]| Scratch::take(&device, lens).ok_or(MetalError::BufferAllocFailed);
    let (sc, own) = (take(&lens)?, take(&own_lens)?);
    sc.write(slot::H, rows).ok_or(MetalError::CommandFailed)?;
    // No continuation before the first pass has ended.
    own.write(own::CONT, &vec![0.0; n])
        .ok_or(MetalError::CommandFailed)?;
    let cmd = shared
        .queue
        .commandBuffer()
        .ok_or(MetalError::CommandFailed)?;
    let enc = Enc {
        encoder: cmd
            .computeCommandEncoder()
            .ok_or(MetalError::CommandFailed)?,
        spans: crate::kernel_timing::SpanClock::begin(&device, 48 * (slots + 1)),
        cmd,
        residual: Default::default(),
    };
    let mut batch = Batch {
        device,
        enc,
        sc,
        own,
        n,
        start: dev.n_past,
        side: dev.side,
        layers: &dev.layers,
        model,
        held: 0,
        routed: false,
    };
    let encoded = batch.encode(want_logits);
    // Metal asserts on an encoder released open.
    batch.enc.encoder.endEncoding();
    encoded?;
    let Batch { mut enc, own, .. } = batch;
    let clock = crate::timing::SubmitClock::start();
    crate::timing::commit_wait_note(&enc.cmd, "metis16", 16, clock);
    enc.spans.take().finish(&enc.cmd, "metis16", 4);
    if !crate::timing::completed(&enc.cmd) {
        return Err(MetalError::CommandFailed);
    }
    dev.n_past += n;
    dev.side ^= 1;
    for l in &mut dev.layers {
        if let LayerDevice::Attention(kv) = l {
            kv.seq_len += n;
        }
    }
    Ok(match want_logits {
        true => crate::host_copy::read(own.buf(own::LOGITS), model.output.rows),
        false => Vec::new(),
    })
}

impl<'d> Batch<'d> {
    /// The pass walk of `graph::graph` (`metis16.cpp:261-403`).
    fn encode(&mut self, want_logits: bool) -> Result<(), MetalError> {
        let (model, n, d) = (self.model, self.n, self.model.n_embd);
        let shape = (model.streams(), d);
        let starts = resident_f32_shared(&self.device, model.starts)?;
        let encoder = self.enc.span("metis16_start")?;
        let bufs = [
            At::of(self.sc.buf(slot::H)),
            At::of(&starts.buffer),
            At::of(self.own.buf(own::X)),
        ];
        kernels::encode_start(encoder, &self.device, bufs, n, shape)?;
        self.mean(own::X, own::BEFORE)?;
        for pass in 0..model.passes {
            for il in 0..model.layers.len() {
                self.layer(pass, il)?;
            }
            if pass + 1 < model.passes {
                self.end_of_pass()?;
            }
        }
        if !want_logits {
            return Ok(());
        }
        // What follows the last read reaches nothing but the memory.
        self.read_memory()?;
        self.mean(own::X, own::MEAN)?;
        let norm = resident_f32_shared(&self.device, model.output_norm)?;
        let encoder = self.enc.span("metis16_output")?;
        let (dev, x) = (&self.device, self.sc.buf(slot::XN));
        // `inp_out_ids`.
        let read = self.own.buf(own::READ);
        let last = At::row(self.own.buf(own::MEAN), n - 1, d);
        encode_take(encoder, dev, last, At::of(read), d)?;
        crate::norm::encode_rms_norm_batch(
            encoder,
            dev,
            read,
            &norm.buffer,
            x,
            d as u32,
            1,
            model.rms_eps,
        )?;
        encode_gemm(encoder, dev, &model.output, x, self.own.buf(own::LOGITS), 1)
    }

    /// Stored layer `il` in pass `pass`.
    fn layer(&mut self, pass: usize, il: usize) -> Result<(), MetalError> {
        let model = self.model;
        let l = &model.layers[il];
        // The features are of the streams after the read, and the router of
        // this layer takes them, after the mixer has written.
        let found = self.read_memory()?;
        self.mean(own::X, own::MEAN)?;
        let latent = l.moe.latent();
        let seen = latent + model.memory.widths().1;
        let inputs = [
            Some(own::MEAN),
            found.then_some(own::RETRIEVED),
            None,
            self.routed.then_some(own::HISTORY),
        ];
        let route = &model.memory.route;
        self.joined(route, inputs, (own::SEEN, latent, seen), Act::Tanh)?;

        self.read_site(&l.mixer_site, pass)?;
        let layers = self.layers;
        match (&l.mixer, &layers[pass * model.layers.len() + il]) {
            (MixerMetal::Attention(a), LayerDevice::Attention(kv)) => {
                self.attention(a, kv, a.gates[pass])?
            }
            (MixerMetal::Mamba2(w), LayerDevice::Mamba2(states)) => self.mamba2(w, states)?,
            _ => return Err(MetalError::Unsupported("a state of another model")),
        }
        self.write_site(&l.mixer_site, pass)?;

        self.read_site(&l.ffn_site, pass)?;
        self.experts(&l.moe, seen)?;
        self.write_site(&l.ffn_site, pass)?;
        if matches!(l.mixer, MixerMetal::Attention(_)) {
            self.mean(own::X, own::MEAN)?;
            self.write_memory()?;
        }
        Ok(())
    }

    /// The mean over the streams of slot `from` into slot `to`.
    fn mean(&mut self, from: usize, to: usize) -> Result<(), MetalError> {
        let (dev, shape) = (&self.device, (self.model.streams(), self.model.n_embd));
        let even = resident_f32_shared(dev, self.model.even)?;
        let encoder = self.enc.span("metis16_mean")?;
        let [from, to] = [from, to].map(|i| At::of(self.own.buf(i)));
        encode_reduce(
            encoder,
            dev,
            from,
            At::of(&even.buffer),
            to,
            self.n,
            shape,
            0,
        )
    }

    /// `hc_read` (`:184-198`): the streams as a sublayer takes them, in
    /// `slot::XN`.
    fn read_site(&mut self, site: &SiteMetal<'_>, pass: usize) -> Result<(), MetalError> {
        let (dev, d) = (&self.device, self.model.n_embd);
        let table = resident_f32_shared(dev, &site.tables[pass])?;
        let norm = resident_f32_shared(dev, site.norm)?;
        let encoder = self.enc.span("metis16_read")?;
        let [x, read] = [own::X, own::READ].map(|i| At::of(self.own.buf(i)));
        let shape = (self.model.streams(), d);
        encode_reduce(
            encoder,
            dev,
            x,
            At::of(&table.buffer),
            read,
            self.n,
            shape,
            0,
        )?;
        crate::norm::encode_rms_norm_batch(
            encoder,
            dev,
            read.buf,
            &norm.buffer,
            self.sc.buf(slot::XN),
            d as u32,
            self.n as u32,
            self.model.rms_eps,
        )
    }

    /// `hc_write` (`:200-206`) of `slot::OUT`.
    fn write_site(&mut self, site: &SiteMetal<'_>, pass: usize) -> Result<(), MetalError> {
        let dev = &self.device;
        let table = resident_f32_shared(dev, &site.tables[pass])?;
        let encoder = self.enc.span("metis16_write")?;
        let (x, out) = (At::of(self.own.buf(own::X)), At::of(self.sc.buf(slot::OUT)));
        let shape = (self.model.streams(), self.model.n_embd);
        encode_write(
            encoder,
            dev,
            x,
            out,
            At::of(&table.buffer),
            self.n,
            shape,
            0,
        )
    }

    /// `slot::XN` through the attention into `slot::OUT` (`:302-314`).
    fn attention(
        &mut self,
        w: &AttentionMetal<'_>,
        kv: &crate::attn::MetalKvBuffers,
        gate: f32,
    ) -> Result<(), MetalError> {
        let (dev, n, sc) = (&self.device, self.n, &self.sc);
        let b = |i: usize| self.own.buf(i);
        let encoder = self.enc.span("metis16_qkv")?;
        encode_gemm(encoder, dev, &w.qkv, sc.buf(slot::XN), b(own::QKV), n)?;
        encode_gemm(
            encoder,
            dev,
            &w.lora_down,
            sc.buf(slot::XN),
            b(own::LORA),
            n,
        )?;
        encode_gemm(encoder, dev, &w.lora_up, b(own::LORA), b(own::LOW), n)?;
        let from = [b(own::QKV), b(own::LOW)].map(At::of);
        let to = [slot::AQR, slot::AK, slot::AV].map(|s| At::of(sc.buf(s)));
        kernels::encode_qkv(encoder, dev, from, to, n, w.widths(), gate)?;
        crate::gdn_prefill_attn::encode_attend(
            &mut self.enc,
            dev,
            &w.attn,
            kv,
            sc,
            n,
            EncodedPositions::Run(self.start as u32),
            Default::default(),
        )
    }

    /// `slot::XN` through Mamba-2 into `slot::OUT`, its states advanced in
    /// the copies that the next batch reads.
    fn mamba2(
        &mut self,
        w: &Mamba2Weights<'_, MulMmSgLaunch<'_>>,
        states: &[[super::Buffer; 2]; 2],
    ) -> Result<(), MetalError> {
        let (dev, sc) = (&self.device, &self.sc);
        let encoder = self.enc.span("metis16_mamba2")?;
        let next = self.side ^ 1;
        for (pair, floats) in states.iter().zip(w.state_floats()) {
            let (from, to) = (At::of(&pair[self.side]), At::of(&pair[next]));
            encode_take(encoder, dev, from, to, floats)?;
        }
        let [conv, ssm] = states;
        encode_mamba2_on(
            encoder,
            // The encoder is serial, so the tracker has nothing to add.
            &mut MemRanges::new(),
            dev,
            w,
            [&conv[next], &ssm[next]],
            &Mamba2Bufs {
                x: sc.buf(slot::XN),
                zxbcdt: sc.buf(slot::SSM_IN),
                xbc: sc.buf(slot::SSM_CONV),
                y: sc.buf(slot::SSM_Y),
                out: sc.buf(slot::OUT),
            },
            self.n,
        )
    }

    /// The experts of `slot::XN` into `slot::OUT` (`:321-356`), and what they
    /// leave for the history and the memory. The features are in
    /// [`own::SEEN`] already, whose rows are `seen` wide.
    fn experts(&mut self, m: &FeatureMoeMetal<'_>, seen: usize) -> Result<(), MetalError> {
        let (n, sc) = (self.n, &self.sc);
        let b = |i: usize| self.own.buf(i);
        let (dev, z) = (&self.device, m.latent());
        let route = seen - z;
        let x = b(own::LATENT);
        let encoder = self.enc.span("metis16_router")?;
        encode_gemm(encoder, dev, &m.down, sc.buf(slot::XN), x, n)?;
        let rows = (At::of(b(own::SEEN)), seen);
        encode_copy_cols(encoder, dev, (At::of(x), z), rows, z, n)?;
        // Biased in a dispatch of its own: what the selection adds to is rounded.
        let (logits, experts) = (b(own::PARTS[0]), m.experts.n_experts);
        let router_b = resident_f32_shared(dev, m.router.b)?;
        encode_gemm(encoder, dev, &m.router.w, b(own::SEEN), logits, n)?;
        let terms = [Some(At::of(logits)), None, None, None];
        let (bias, to) = (At::of(&router_b.buffer), (At::of(b(own::CLASSES)), experts));
        kernels::encode_join(encoder, dev, terms, bias, to, n, experts, Act::None)?;

        let bias = resident_f32_shared(dev, m.selection_bias)?;
        let identity = resident_f32_shared(dev, m.identity)?;
        let reported = match &m.report {
            Some(slot) => Some(slot.buffer(dev, n * m.used)?),
            None => None,
        };
        let ids = reported.as_deref().unwrap_or(b(own::IDS));
        let by = Choice {
            selection_bias: At::of(&bias.buffer),
            identity: At::of(&identity.buffer),
            experts,
            used: m.used,
            route,
        };
        let to = [ids, b(own::WEIGHTS), b(own::META)].map(At::of);
        let encoder = self.enc.span("metis16_pick")?;
        kernels::encode_pick(encoder, dev, At::of(b(own::CLASSES)), by, to, n)?;
        kernels::encode_history(
            encoder,
            dev,
            At::of(b(own::HISTORY)),
            (At::of(b(own::META)), route + 3),
            n,
            route,
            !self.routed,
        )?;
        self.routed = true;

        let of = Products {
            packed: &m.experts,
            top_k: m.used,
            act: GluMetal::Swiglu,
            op: IdOp {
                tokens: n,
                experts: m.experts.n_experts,
            },
        };
        let bound = moe_packed_resident(dev, &m.experts)?;
        let scratch = routed_scratch(dev, &of)?;
        let mut mrs = MemRanges::new();
        let mut pass = Pass {
            encoder: &mut self.enc.encoder,
            spans: &mut self.enc.spans,
            cmd_buf: &self.enc.cmd,
            mrs: &mut mrs,
            device: dev,
        };
        let ids = IdsBinding::whole(ids);
        let plane = PlaneSlots {
            ids,
            experts: ids,
            listed: false,
        };
        let half = b(own::LATENT16);
        encode_routed_products(&mut pass, &of, &bound, None, x, half, &scratch, plane, n)?;
        let weights = At::of(b(own::WEIGHTS));
        encode_routed_sum(&mut pass, &of, &scratch, weights, b(own::SUM))?;

        let encoder = self.enc.span("metis16_shared")?;
        let [gate, up, down] = &m.shared;
        let (g, u) = (b(own::GATE), b(own::UP));
        encode_gemm(encoder, dev, gate, x, g, n)?;
        encode_gemm(encoder, dev, up, x, u, n)?;
        // In place: elementwise, each element read before it is written.
        let len = (n * gate.rows) as u32;
        encode_glu_act(encoder, dev, g, u, g, len, GluMetal::Swiglu, false)?;
        encode_gemm(encoder, dev, down, g, b(own::SHARED), n)?;
        let len = (n * z) as u32;
        crate::elem::encode_vec_add(encoder, dev, b(own::SUM), b(own::SHARED), len)?;
        encode_gemm(encoder, dev, &m.up, b(own::SUM), sc.buf(slot::OUT), n)
    }

    /// `n` rows through a matrix and its bias, into rows of slot `to` that
    /// start `first` floats in and are `stride` apart.
    fn affine(
        &mut self,
        m: &AffineMetal<'_>,
        from: usize,
        (to, first, stride): (usize, usize, usize),
    ) -> Result<(), MetalError> {
        let (dev, n) = (&self.device, self.n);
        let b = |i: usize| self.own.buf(i);
        let bias = resident_f32_shared(dev, m.b)?;
        let part = b(own::PARTS[0]);
        let encoder = self.enc.span("metis16_affine")?;
        encode_gemm(encoder, dev, &m.w, b(from), part, n)?;
        let terms = [Some(At::of(part)), None, None, None];
        let to = (At::row(b(to), first, 1), stride);
        let bias = At::of(&bias.buffer);
        kernels::encode_join(encoder, dev, terms, bias, to, n, m.b.len(), Act::None)
    }

    /// The products of the slots there are, summed, into rows of slot `to`
    /// as [`Self::affine`]'s.
    fn joined(
        &mut self,
        j: &JoinedMetal<'_>,
        inputs: [Option<usize>; 4],
        (to, first, stride): (usize, usize, usize),
        act: Act,
    ) -> Result<(), MetalError> {
        let (dev, n) = (&self.device, self.n);
        let own = &self.own;
        let bias = resident_f32_shared(dev, j.b)?;
        let encoder = self.enc.span("metis16_joined")?;
        let mut terms = [None; 4];
        for (i, from) in inputs.into_iter().enumerate() {
            if let Some(from) = from {
                let part = own.buf(own::PARTS[i]);
                encode_gemm(encoder, dev, &j.parts[i], own.buf(from), part, n)?;
                terms[i] = Some(At::of(part));
            }
        }
        let to = (At::row(own.buf(to), first, 1), stride);
        let bias = At::of(&bias.buffer);
        kernels::encode_join(encoder, dev, terms, bias, to, n, j.b.len(), act)
    }

    /// `mem_read` (`:208-237`): what each stream finds in the memory given to
    /// it, and the mean of that in [`own::RETRIEVED`]. Whether there was
    /// anything to read.
    fn read_memory(&mut self) -> Result<bool, MetalError> {
        if self.held == 0 {
            return Ok(false);
        }
        let (model, n, dev) = (self.model, self.n, &self.device);
        let (w, s, d) = (&model.memory, model.streams(), model.n_embd);
        let b = |i: usize| self.own.buf(i);
        let [query_b, out_b, gate, gate_b]: [&Arc<[f32]>; 4] =
            [w.query.b, w.out.b, w.gate, w.gate_b];
        let query_b = resident_f32_shared(dev, query_b)?;
        let out_b = resident_f32_shared(dev, out_b)?;
        let gate = resident_f32_shared(dev, gate)?;
        let gate_b = resident_f32_shared(dev, gate_b)?;
        let encoder = self.enc.span("metis16_recall")?;
        encode_gemm(encoder, dev, &w.query.w, b(own::X), b(own::QUERY), n * s)?;
        let bank = Bank {
            keys: At::of(b(own::KEYS)),
            values: At::of(b(own::VALUES)),
            width: w.widths().0,
            room: model.entries(),
            held: self.held,
        };
        let bufs = [b(own::QUERY), &*query_b.buffer, b(own::FOUND)].map(At::of);
        kernels::encode_find(encoder, dev, bufs, bank, n, s)?;
        encode_gemm(
            encoder,
            dev,
            &w.out.w,
            b(own::FOUND),
            b(own::BLENDED),
            n * s,
        )?;
        let rows = [b(own::X), b(own::BLENDED)].map(At::of);
        let by = [&*out_b.buffer, &*gate.buffer, &*gate_b.buffer].map(At::of);
        kernels::encode_blend(encoder, dev, rows, by, n, (s, d))?;
        self.mean(own::BLENDED, own::RETRIEVED)?;
        Ok(true)
    }

    /// `mem_write` (`:239-259`): one more entry, from the mean in
    /// [`own::MEAN`] and what the last experts left.
    fn write_memory(&mut self) -> Result<(), MetalError> {
        let (model, n, dev) = (self.model, self.n, &self.device);
        let w = &model.memory;
        let (m, route) = w.widths();
        let b = |i: usize| self.own.buf(i);
        let bias = resident_f32_shared(dev, w.entry_bias)?;
        let encoder = self.enc.span("metis16_entry")?;
        let meta = route + 3;
        let cont = (At::row(b(own::META), route + 2, 1), meta);
        encode_copy_cols(encoder, dev, (At::of(b(own::CONT)), 1), cont, 1, n)?;
        let [state, left, ..] = own::PARTS;
        encode_gemm(encoder, dev, &w.state_write, b(own::MEAN), b(state), n)?;
        encode_gemm(encoder, dev, &w.meta_write, b(own::META), b(left), n)?;
        let terms = [Some(At::of(b(state))), Some(At::of(b(left))), None, None];
        let bias = At::row(&bias.buffer, self.held, m);
        let to = (At::of(b(own::ENTRY)), m);
        kernels::encode_join(encoder, dev, terms, bias, to, n, m, Act::None)?;
        let (first, stride) = (self.held * m, model.entries() * m);
        self.affine(&w.key, own::ENTRY, (own::KEYS, first, stride))?;
        self.affine(&w.value, own::ENTRY, (own::VALUES, first, stride))?;
        self.held += 1;
        Ok(())
    }

    /// The end of a pass that another one follows (`:364-387`).
    fn end_of_pass(&mut self) -> Result<(), MetalError> {
        let (model, n, d) = (self.model, self.n, self.model.n_embd);
        let route = model.memory.widths().1;
        self.read_memory()?;
        self.mean(own::X, own::MEAN)?;
        let encoder = self.enc.span("metis16_diff")?;
        let bufs = [own::MEAN, own::BEFORE, own::DIFF].map(|i| At::of(self.own.buf(i)));
        kernels::encode_diff(encoder, &self.device, bufs, n * d)?;
        let inputs = |last: usize| [own::MEAN, own::RETRIEVED, own::DIFF, last].map(Some);
        let to = (own::FEATURES, 0, route);
        self.joined(&model.memory.route, inputs(own::HISTORY), to, Act::Tanh)?;

        let c = &model.continuation;
        // The features are read before the slot is written: their product is
        // a term of the sum.
        self.joined(&c.hidden, inputs(own::FEATURES), to, Act::Silu)?;
        let bias = resident_f32_shared(&self.device, c.output.b)?;
        let encoder = self.enc.span("metis16_cont")?;
        let dev = &self.device;
        let b = |i: usize| self.own.buf(i);
        let logit = b(own::CONT_LOGIT);
        encode_gemm(encoder, dev, &c.output.w, b(own::FEATURES), logit, n)?;
        let bufs = [
            logit,
            &*bias.buffer,
            b(own::MEAN),
            b(own::DIFF),
            b(own::CONT),
        ];
        let bufs = bufs.map(At::of);
        kernels::encode_cont(encoder, dev, bufs, n, d, c.limit)?;
        self.write_memory()?;
        let encoder = self.enc.span("metis16_before")?;
        let [mean, before] = [own::MEAN, own::BEFORE].map(|i| At::of(self.own.buf(i)));
        encode_take(encoder, &self.device, mean, before, n * d)
    }
}

/// The lengths of a batch's two scratches.
fn scratch_lens(
    model: &Metis16Metal<'_>,
    layers: &[LayerDevice],
    n: usize,
) -> ([usize; slot::COUNT], [usize; own::COUNT]) {
    let (d, s) = (model.n_embd, model.streams());
    let (m, route) = model.memory.widths();
    let mut lens = stream_lens(n, d);
    let mut own = [1; own::COUNT];
    let bank = model.entries() * m;
    for (slots, width) in [
        (&[own::X, own::BLENDED][..], s * d),
        (
            &[own::READ, own::MEAN, own::BEFORE, own::DIFF, own::RETRIEVED],
            d,
        ),
        (&[own::QUERY, own::FOUND], s * m),
        (&[own::KEYS, own::VALUES], bank),
        (&own::PARTS, m.max(route)),
        (&[own::ENTRY], m),
        (&[own::FEATURES, own::HISTORY], route),
        (&[own::META], route + 3),
        (&[own::CONT, own::CONT_LOGIT], 1),
    ] {
        slots.iter().for_each(|&s| own[s] = n * width);
    }
    own[own::LOGITS] = model.output.rows;
    for (l, held) in model.layers.iter().zip(layers) {
        match (&l.mixer, held) {
            (MixerMetal::Attention(a), LayerDevice::Attention(kv)) => {
                a.attn.raise_lens(kv, &mut lens, n);
                raise(&mut own, own::QKV, n * a.qkv.rows);
                raise(&mut own, own::LOW, n * a.qkv.rows);
                raise(&mut own, own::LORA, n * a.lora_down.rows);
            }
            (MixerMetal::Mamba2(w), _) => {
                let need = w.widths();
                raise(&mut lens, slot::SSM_IN, n * need.q);
                raise(&mut lens, slot::SSM_CONV, n * need.attn);
                raise(&mut lens, slot::SSM_Y, n * need.gate);
            }
            // The run refuses it.
            _ => {}
        }
        let (moe, z) = (&l.moe, l.moe.latent());
        for (slots, width) in [
            (&[own::SEEN][..], z + route),
            (&[own::CLASSES, own::PARTS[0]], moe.experts.n_experts),
            (&[own::IDS, own::WEIGHTS], moe.used),
            (&[own::LATENT, own::LATENT16, own::SUM, own::SHARED], z),
            (&[own::GATE, own::UP], moe.shared[0].rows),
        ] {
            slots.iter().for_each(|&s| raise(&mut own, s, n * width));
        }
    }
    (lens, own)
}
