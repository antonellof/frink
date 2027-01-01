//! One ZAYA1 batch, encoded into one command buffer.
//!
//! The encoder is serial, so each dispatch reads what the one before it
//! wrote and the scratch is reused layer after layer. An encode error
//! commits nothing, and after any error the sequence is as it was.

use std::sync::Arc;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

use super::kernels::{self, Joined, Picked, Raw};
use super::{AffineMetal, JoinMetal, LayerDevice, LayerMetal, Zaya1Device, Zaya1Metal, N_KV};
use crate::bind::{At, Dev};
use crate::block_index::encode_take;
use crate::by_head::{encode_by_head, HeadSlots};
use crate::few_row::IdOp;
use crate::gdn_prefill::{encode_gemm, raise, slot, stream_lens, Enc};
use crate::gpu::{
    encode_routed_products, encode_routed_sum, mm_id_tpe_words, moe_packed_resident,
    resident_f32_shared, resident_weight_buffer, routed_scratch, shared_metal, MetalError, Pass,
    PlaneSlots, Products,
};
use crate::mem_ranges::MemRanges;
use crate::moe_ids::IdsBinding;
use crate::rope::EncodedPositions;
use crate::scratch_pool::Scratch;

type Buf = ProtocolObject<dyn MTLBuffer>;

/// The run's own scratch, beside the blocks' (`gdn_prefill::slot`).
mod own {
    /// The products of a layer's norm with `wq`, `wk` and `wv`.
    pub const Q: usize = 0;
    pub const K: usize = 1;
    pub const V: usize = 2;
    /// `[n][n_qk]`: after the depthwise convolution, each token's row
    /// before and its own; then the grouped convolution's product of both.
    pub const BEFORE: usize = 3;
    pub const NOW: usize = 4;
    pub const TAP_BEFORE: usize = 5;
    pub const TAP_NOW: usize = 6;
    /// Every token's slot of every head, and the GEMM's tiles.
    pub const HEADS: usize = 7;
    pub const LISTS: usize = 8;
    pub const TILES: usize = 9;
    /// `[n][n_router]`: the router's state of two layers in turn, and what
    /// goes through its network.
    pub const STATES: [usize; 2] = [10, 11];
    pub const HIDDEN: [usize; 2] = [12, 13];
    /// `[n][experts + 1]`.
    pub const CLASSES: usize = 14;
    /// A token's expert, its weight, and whether it ran.
    pub const PICKED: usize = 15;
    pub const WEIGHTS: usize = 16;
    pub const RAN: usize = 17;
    pub const LOGITS: usize = 18;
    pub const COUNT: usize = 19;
}

/// What a batch's layers share.
struct Batch<'d> {
    device: Dev,
    enc: Enc,
    sc: Scratch,
    own: Scratch,
    /// Rows from here on: one past the last layer's attention.
    n: usize,
    d: usize,
    eps: f32,
    /// Tokens before the batch.
    start: usize,
    side: usize,
    layers: &'d [LayerDevice],
}

/// Runs the tokens whose embedding is `rows`, `[n][n_embd]`, after what
/// `dev` holds. The last one's logits, empty where not wanted. `model` is the
/// one `dev` was made for.
pub fn run_batch(
    dev: &mut Zaya1Device,
    model: &Zaya1Metal<'_>,
    rows: &[f32],
    want_logits: bool,
) -> Result<Vec<f32>, MetalError> {
    let d = model.n_embd;
    let n = rows.len() / d;
    if n == 0 || rows.len() != n * d || dev.layers.len() != model.layers.len() {
        return Err(MetalError::Unsupported("a batch of another shape"));
    }
    for l in &mut dev.layers {
        l.kv.reserve(n)?;
    }
    let shared = shared_metal()?;
    let device = shared.device.clone();
    let (lens, own_lens) = scratch_lens(model, &dev.layers, n);
    let take = |lens: &[usize]| Scratch::take(&device, lens).ok_or(MetalError::BufferAllocFailed);
    let (sc, own) = (take(&lens)?, take(&own_lens)?);
    sc.write(slot::H, rows).ok_or(MetalError::CommandFailed)?;
    head_slots(&own).write(n, model.layers[0].cca.groups());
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
    let mut batch = Batch {
        device,
        enc,
        sc,
        own,
        n,
        d,
        eps: model.rms_eps,
        start: dev.n_past,
        side: dev.side,
        layers: &dev.layers,
    };
    let encoded = batch.encode(model, want_logits);
    // Metal asserts on an encoder released open.
    batch.enc.encoder.endEncoding();
    encoded?;
    let Batch { mut enc, own, .. } = batch;
    let clock = crate::timing::SubmitClock::start();
    crate::timing::commit_wait_note(&enc.cmd, "zaya1", 16, clock);
    enc.spans.take().finish(&enc.cmd, "zaya1", 4);
    if !crate::timing::completed(&enc.cmd) {
        return Err(MetalError::CommandFailed);
    }
    dev.n_past += n;
    dev.side ^= 1;
    for l in &mut dev.layers {
        l.kv.seq_len += n;
    }
    Ok(match want_logits {
        true => crate::host_copy::read(own.buf(own::LOGITS), model.output.rows),
        false => Vec::new(),
    })
}

/// `n` rows of `x` normed by `gamma` into `out`.
fn norm(
    enc: &mut Enc,
    device: &Dev,
    gamma: &Arc<[f32]>,
    [x, out]: [&Buf; 2],
    n: usize,
    eps: f32,
) -> Result<(), MetalError> {
    let weight = resident_f32_shared(device, gamma)?;
    let encoder = enc.span("zaya1_norm")?;
    let width = gamma.len() as u32;
    crate::norm::encode_rms_norm_batch(
        encoder,
        device,
        x,
        &weight.buffer,
        out,
        width,
        n as u32,
        eps,
    )
}

impl Batch<'_> {
    /// The layer walk of `graph::graph` (`zaya1.cpp:285-345`).
    fn encode(&mut self, model: &Zaya1Metal<'_>, want_logits: bool) -> Result<(), MetalError> {
        let last = model.layers.len() - 1;
        for (il, l) in model.layers.iter().enumerate() {
            self.norm_stream(l.attn_norm)?;
            self.attention(l, il)?;
            if il == last {
                // `inp_out_ids`: only the row that is asked for goes on.
                if !want_logits {
                    return Ok(());
                }
                self.crop(il, l.router.width())?;
            }
            self.join(&l.attn_join, slot::OUT)?;
            self.norm_stream(l.ffn_norm)?;
            self.route(l, il)?;
            self.experts(l)?;
            self.join(&l.ffn_join, slot::MOE_OUT)?;
        }
        self.norm_stream(model.output_norm)?;
        let (x, logits) = (self.sc.buf(slot::XN), self.own.buf(own::LOGITS));
        let encoder = self.enc.span("zaya1_output")?;
        encode_gemm(encoder, &self.device, &model.output, x, logits, 1)
    }

    /// The stream normed into `slot::XN`.
    fn norm_stream(&mut self, gamma: &Arc<[f32]>) -> Result<(), MetalError> {
        let bufs = [self.sc.buf(slot::H), self.sc.buf(slot::XN)];
        norm(&mut self.enc, &self.device, gamma, bufs, self.n, self.eps)
    }

    /// `build_cca_block` (`:145-238`) of `slot::XN` into `slot::OUT`, and
    /// what the next batch reads of this one.
    fn attention(&mut self, l: &LayerMetal<'_>, il: usize) -> Result<(), MetalError> {
        let (dev, n, w) = (&self.device, self.n, &l.cca);
        let (held, hd) = (&self.layers[il], w.head_dim);
        let (sc, own) = (&self.sc, &self.own);
        let at = |i: usize| At::of(own.buf(i));
        let encoder = self.enc.span("zaya1_qkv")?;
        for (m, out) in [
            (&w.attn.q, own::Q),
            (&w.attn.k, own::K),
            (&w.attn.v, own::V),
        ] {
            encode_gemm(encoder, dev, m, sc.buf(slot::XN), own.buf(out), n)?;
        }

        let raw = Raw {
            history: At::of(&held.raw[self.side]),
            q: at(own::Q),
            k: at(own::K),
            n,
            widths: (w.attn.n_heads * hd, N_KV * hd),
        };
        let depthwise = resident_f32_shared(dev, w.depthwise)?;
        let depthwise_b = resident_f32_shared(dev, w.depthwise_b)?;
        let encoder = self.enc.span("zaya1_conv")?;
        let taps = [&depthwise.buffer, &depthwise_b.buffer].map(|b| At::of(b));
        let rows = [at(own::BEFORE), at(own::NOW)];
        kernels::encode_conv(encoder, dev, raw, taps, rows)?;
        let encoder = self.enc.span("zaya1_grouped")?;
        let products = [(own::BEFORE, own::TAP_BEFORE), (own::NOW, own::TAP_NOW)];
        for (tap, (x, out)) in w.taps().iter().zip(products) {
            let bound = resident_weight_buffer(dev, tap.weights)?;
            let bufs = [own.buf(x), own.buf(out)];
            encode_by_head(encoder, dev, tap, &bound, bufs, head_slots(own), n)?;
        }
        let bias = resident_f32_shared(dev, w.grouped_b)?;
        let temperature = resident_f32_shared(dev, w.temperature)?;
        let joined = Joined {
            taps: [at(own::TAP_BEFORE), at(own::TAP_NOW)],
            bias: At::of(&bias.buffer),
            temperature: At::of(&temperature.buffer),
        };
        let encoder = self.enc.span("zaya1_qk")?;
        let qk = [sc.buf(slot::AQR), sc.buf(slot::AK)].map(At::of);
        kernels::encode_qk(encoder, dev, joined, raw, qk)?;
        let value = At::of(&held.value[self.side]);
        let values = [at(own::V), value, At::of(sc.buf(slot::AV))];
        kernels::encode_values(encoder, dev, values, n, hd)?;

        // What the next batch reads, beside what this one did.
        let encoder = self.enc.span("zaya1_keep")?;
        let next = self.side ^ 1;
        kernels::encode_history(encoder, dev, raw, At::of(&held.raw[next]))?;
        let newest = At::row(own.buf(own::V), N_KV * n - 1, hd);
        encode_take(encoder, dev, newest, At::of(&held.value[next]), hd)?;

        crate::gdn_prefill_attn::encode_attend(
            &mut self.enc,
            dev,
            &w.attn,
            &held.kv,
            sc,
            n,
            EncodedPositions::Run(self.start as u32),
            Default::default(),
        )
    }

    /// The last row of all that goes past layer `il`'s attention, to where
    /// the first is.
    fn crop(&mut self, il: usize, router: usize) -> Result<(), MetalError> {
        let n = std::mem::replace(&mut self.n, 1);
        if n == 1 {
            return Ok(());
        }
        let encoder = self.enc.span("zaya1_crop")?;
        let state = self.own.buf(own::STATES[(il + 1) % 2]);
        for (buf, width) in [
            (self.sc.buf(slot::H), self.d),
            (self.sc.buf(slot::OUT), self.d),
            // Of no use in a model of one layer, and read by none there.
            (state, router),
        ] {
            let last = At::row(buf, n - 1, width);
            encode_take(encoder, &self.device, last, At::of(buf), width)?;
        }
        Ok(())
    }

    /// The sublayer's answer in slot `hs` joined to the stream.
    fn join(&mut self, j: &JoinMetal<'_>, hs: usize) -> Result<(), MetalError> {
        let dev = &self.device;
        let s_hs = resident_f32_shared(dev, j.s_hs)?;
        let s_x = resident_f32_shared(dev, j.s_x)?;
        let bias = resident_f32_shared(dev, j.bias)?;
        let encoder = self.enc.span("zaya1_join")?;
        let rows = [self.sc.buf(hs), self.sc.buf(slot::H)].map(At::of);
        let scales = [&s_hs.buffer, &s_x.buffer, &bias.buffer].map(|b| At::of(b));
        kernels::encode_join(encoder, dev, rows, scales, self.n * self.d, self.d)
    }

    /// `build_router_moe` (`:240-265`) up to the choice: every token's
    /// expert and its weight, and the state for the layer after.
    fn route(&mut self, l: &LayerMetal<'_>, il: usize) -> Result<(), MetalError> {
        let (r, n, own) = (&l.router, self.n, &self.own);
        let (dev, h) = (&self.device, r.width());
        let (state, before) = (own::STATES[il % 2], own::STATES[(il + 1) % 2]);
        let at = |i: usize| At::of(own.buf(i));

        let bias = resident_f32_shared(dev, r.down.b)?;
        let eda = r.eda.map(|e| resident_f32_shared(dev, e)).transpose()?;
        let handed = eda.as_ref().map(|e| [at(before), At::of(&e.buffer)]);
        let encoder = self.enc.span("zaya1_router_in")?;
        let x = self.sc.buf(slot::XN);
        encode_gemm(encoder, dev, &r.down.w, x, own.buf(state), n)?;
        kernels::encode_shift(
            encoder,
            dev,
            [at(state), At::of(&bias.buffer)],
            handed,
            n * h,
            h,
        )?;
        let [first, second] = own::HIDDEN;
        let bufs = [own.buf(state), own.buf(first)];
        norm(&mut self.enc, dev, r.norm, bufs, n, self.eps)?;

        let encoder = self.enc.span("zaya1_router")?;
        for (AffineMetal { w, b }, from, to) in [(&r.fc1, first, second), (&r.fc2, second, first)] {
            encode_gemm(encoder, dev, w, own.buf(from), own.buf(to), n)?;
            let bias = resident_f32_shared(dev, b)?;
            kernels::encode_gelu(encoder, dev, [at(to), At::of(&bias.buffer)], n * h, h)?;
        }
        encode_gemm(
            encoder,
            dev,
            &r.out,
            own.buf(first),
            own.buf(own::CLASSES),
            n,
        )?;

        let experts = l.experts.n_experts;
        let bias = resident_f32_shared(dev, r.selection_bias)?;
        let ran = match &l.report {
            Some(slot) => Some(slot.buffer(dev, n)?),
            None => None,
        };
        let to = Picked {
            ids: at(own::PICKED),
            weights: at(own::WEIGHTS),
            ran: ran.as_deref().map_or(at(own::RAN), At::of),
        };
        let encoder = self.enc.span("zaya1_pick")?;
        let classes = [at(own::CLASSES), At::of(&bias.buffer)];
        kernels::encode_pick(encoder, dev, classes, to, n, experts)
    }

    /// Every token's expert of `slot::XN` by its weight into
    /// `slot::MOE_OUT`. One that is skipped is computed and counts 0, as
    /// upstream has it.
    fn experts(&mut self, l: &LayerMetal<'_>) -> Result<(), MetalError> {
        let (sc, own, n) = (&self.sc, &self.own, self.n);
        let of = Products {
            packed: &l.experts,
            top_k: 1,
            act: crate::glu::GluMetal::Swiglu,
            op: IdOp {
                tokens: n,
                experts: l.experts.n_experts,
            },
        };
        let bound = moe_packed_resident(&self.device, &l.experts)?;
        let scratch = routed_scratch(&self.device, &of)?;
        // The encoder is serial, so the tracker has nothing to add.
        let mut mrs = MemRanges::new();
        let mut pass = Pass {
            encoder: &mut self.enc.encoder,
            spans: &mut self.enc.spans,
            cmd_buf: &self.enc.cmd,
            mrs: &mut mrs,
            device: &self.device,
        };
        let ids = IdsBinding::whole(own.buf(own::PICKED));
        let plane = PlaneSlots {
            ids,
            experts: ids,
            listed: false,
        };
        let (x, half) = (sc.buf(slot::XN), sc.buf(slot::XN16));
        encode_routed_products(&mut pass, &of, &bound, None, x, half, &scratch, plane, n)?;
        let weights = At::of(own.buf(own::WEIGHTS));
        encode_routed_sum(&mut pass, &of, &scratch, weights, sc.buf(slot::MOE_OUT))
    }
}

fn head_slots(own: &Scratch) -> HeadSlots<'_> {
    HeadSlots {
        ids: own.buf(own::HEADS),
        tiles: own.buf(own::TILES),
        lists: own.buf(own::LISTS),
    }
}

/// The lengths of a batch's two scratches.
fn scratch_lens(
    model: &Zaya1Metal<'_>,
    layers: &[LayerDevice],
    n: usize,
) -> ([usize; slot::COUNT], [usize; own::COUNT]) {
    let d = model.n_embd;
    let mut lens = stream_lens(n, d);
    lens[slot::XN16] = n * d;
    lens[slot::MOE_OUT] = n * d;
    let mut own = [1; own::COUNT];
    own[own::LOGITS] = model.output.rows;
    for s in [own::PICKED, own::WEIGHTS, own::RAN] {
        own[s] = n;
    }
    for (l, held) in model.layers.iter().zip(layers) {
        let (w, h) = (&l.cca, l.router.width());
        w.attn.raise_lens(&held.kv, &mut lens, n);
        let (kv, groups) = (N_KV * w.head_dim, w.groups());
        for (slots, width) in [
            (&[own::Q][..], w.attn.n_heads * w.head_dim),
            (&[own::K, own::V], kv),
            (
                &[own::BEFORE, own::NOW, own::TAP_BEFORE, own::TAP_NOW],
                w.n_qk(),
            ),
            (&[own::HEADS, own::LISTS], groups),
            (&own::STATES, h),
            (&own::HIDDEN, h),
            (&[own::CLASSES], l.router.out.rows),
        ] {
            slots.iter().for_each(|&s| raise(&mut own, s, n * width));
        }
        raise(&mut own, own::TILES, mm_id_tpe_words(n * groups, groups));
    }
    (lens, own)
}
