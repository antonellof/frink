//! One RWKV batch, encoded into one command buffer. RWKV-6's time mix is in
//! [`six`].
//!
//! The encoder is serial, so each dispatch reads what the one before it
//! wrote and the scratch is reused layer after layer. An encode error
//! commits nothing, and after any error the sequence is as it was.

mod six;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

use super::kernels::{self, Act, Join, Keys};
use super::{
    FfnMetal, LayerDevice, LayerMetal, LowRankMetal, NormMetal, RwkvDevice, RwkvMetal, TimeMetal,
    TimeMixMetal, GROUP_EPS, HEAD_SIZE,
};
use crate::bind::{At, Dev};
use crate::block_index::encode_take;
use crate::elem::encode_vec_add_at;
use crate::gdn_prefill::{encode_gemm, raise, Enc};
use crate::gpu::{resident_f32_shared, shared_metal, MetalError};
use crate::scratch_pool::Scratch;

type Buf = ProtocolObject<dyn MTLBuffer>;

/// The run's scratch, each `[n][n_embd]` where nothing else is said.
mod slot {
    /// The residual stream, and it normed.
    pub const H: usize = 0;
    pub const XN: usize = 1;
    /// A row mixed with the one before, for the reader at hand.
    pub const MIXED: usize = 2;
    pub const R: usize = 3;
    pub const W: usize = 4;
    pub const K: usize = 5;
    pub const V: usize = 6;
    pub const A: usize = 7;
    pub const GATE: usize = 8;
    /// The first layer's value.
    pub const FIRST: usize = 9;
    pub const SHARE: usize = 10;
    pub const MINUS: usize = 11;
    pub const BY_A: usize = 12;
    /// What the recurrence gives, and what it becomes.
    pub const Y: usize = 13;
    /// A sublayer's answer.
    pub const OUT: usize = 14;
    /// `[n][rank]`, the widest.
    pub const LOW: usize = 15;
    /// `[n][heads]`.
    pub const OWN: usize = 16;
    /// `[n][n_ff]`.
    pub const UP: usize = 17;
    pub const FFN_GATE: usize = 18;
    pub const LOGITS: usize = 19;
    /// `[n][5][rank]`: the low-rank half of RWKV-6's five mixes.
    pub const TERMS: usize = 20;
    pub const COUNT: usize = 21;
    /// RWKV-6's keys and values by the heads they have, before each head has
    /// its own in `K` and `V`.
    pub const KV_KEY: usize = MINUS;
    pub const KV_VALUE: usize = BY_A;
}

/// What a batch's layers share.
struct Batch<'d> {
    device: Dev,
    enc: Enc,
    sc: Scratch,
    /// Rows from here on: one past the last layer's time mix.
    n: usize,
    d: usize,
    eps: f32,
    side: usize,
    layers: &'d [LayerDevice],
}

/// Runs the tokens whose embedding is `rows`, `[n][n_embd]`, after what
/// `dev` holds. The last one's logits, empty where not wanted. `model` is the
/// one `dev` was made for.
pub fn run_batch(
    dev: &mut RwkvDevice,
    model: &RwkvMetal<'_>,
    rows: &[f32],
    want_logits: bool,
) -> Result<Vec<f32>, MetalError> {
    let d = model.n_embd;
    let n = rows.len() / d;
    if n == 0 || rows.len() != n * d || dev.layers.len() != model.layers.len() {
        return Err(MetalError::Unsupported("a batch of another shape"));
    }
    let shared = shared_metal()?;
    let device = shared.device.clone();
    let sc =
        Scratch::take(&device, &scratch_lens(model, n)).ok_or(MetalError::BufferAllocFailed)?;
    // The embedding's norm writes the stream from another buffer.
    let first = match model.tok_norm {
        Some(_) => slot::XN,
        None => slot::H,
    };
    sc.write(first, rows).ok_or(MetalError::CommandFailed)?;
    let cmd = shared
        .queue
        .commandBuffer()
        .ok_or(MetalError::CommandFailed)?;
    let enc = Enc {
        encoder: cmd
            .computeCommandEncoder()
            .ok_or(MetalError::CommandFailed)?,
        spans: crate::kernel_timing::SpanClock::begin(&device, 32 * (model.layers.len() + 1)),
        cmd,
        residual: Default::default(),
    };
    let mut batch = Batch {
        device,
        enc,
        sc,
        n,
        d,
        eps: model.eps,
        side: dev.side,
        layers: &dev.layers,
    };
    let encoded = batch.encode(model, want_logits);
    // Metal asserts on an encoder released open.
    batch.enc.encoder.endEncoding();
    encoded?;
    let Batch { mut enc, sc, .. } = batch;
    let clock = crate::timing::SubmitClock::start();
    crate::timing::commit_wait_note(&enc.cmd, "rwkv", 16, clock);
    enc.spans.take().finish(&enc.cmd, "rwkv", 4);
    if !crate::timing::completed(&enc.cmd) {
        return Err(MetalError::CommandFailed);
    }
    dev.side ^= 1;
    Ok(match want_logits {
        true => crate::host_copy::read(sc.buf(slot::LOGITS), model.output.rows),
        false => Vec::new(),
    })
}

impl Batch<'_> {
    /// The layer walk of `rwkv7.cpp:120-213`, `arwkv7.cpp:117-206`,
    /// `rwkv6.cpp:99-194` and `rwkv6qwen2.cpp:91-172`.
    fn encode(&mut self, model: &RwkvMetal<'_>, want_logits: bool) -> Result<(), MetalError> {
        if let Some(norm) = model.tok_norm {
            self.norm(norm, [slot::XN, slot::H])?;
        }
        let last = model.layers.len() - 1;
        for (il, l) in model.layers.iter().enumerate() {
            self.norm(l.time_norm, [slot::H, slot::XN])?;
            match &l.time {
                TimeMetal::Rwkv6(w) => self.time_mix6(w, il)?,
                TimeMetal::Rwkv7(w) => self.time_mix(w, il)?,
            }
            self.residual()?;
            // `inp_out_ids`: only the row that is asked for goes on. What a
            // layer keeps is of every token.
            let goes_on = match (il == last, want_logits) {
                (false, _) => self.n,
                (true, true) => 1,
                (true, false) => 0,
            };
            self.feed_forward(l, il, goes_on)?;
            let every = model.rescale_every;
            if goes_on > 0 && every > 0 && (il + 1).is_multiple_of(every) {
                self.act(slot::H, Act::Half, (goes_on * self.d, self.d))?;
            }
        }
        if !want_logits {
            return Ok(());
        }
        self.norm(model.output_norm, [slot::H, slot::XN])?;
        let (x, logits) = (self.sc.buf(slot::XN), self.sc.buf(slot::LOGITS));
        let encoder = self.enc.span("rwkv_output")?;
        encode_gemm(encoder, &self.device, &model.output, x, logits, 1)
    }

    /// The rows of one slot normed into another.
    fn norm(&mut self, w: NormMetal<'_>, [x, out]: [usize; 2]) -> Result<(), MetalError> {
        let (dev, n, d) = (&self.device, self.n, self.d);
        let (x, out) = (self.sc.buf(x), self.sc.buf(out));
        let weight = resident_f32_shared(dev, w.weight)?;
        let encoder = self.enc.span("rwkv_norm")?;
        let Some(bias) = w.bias else {
            let (w, d, n) = (&weight.buffer, d as u32, n as u32);
            return crate::norm::encode_rms_norm_batch(encoder, dev, x, w, out, d, n, self.eps);
        };
        let bias = resident_f32_shared(dev, bias)?;
        let params = [&weight.buffer, &bias.buffer].map(|b| At::of(b));
        let how = (self.eps, w.centred);
        kernels::encode_norm(encoder, dev, [x, out].map(At::of), params, (n, d), how)
    }

    /// `act` on the `len` values of a slot, in rows of `d`.
    fn act(&mut self, x: usize, act: Act<'_>, len: (usize, usize)) -> Result<(), MetalError> {
        let x = At::of(self.sc.buf(x));
        let encoder = self.enc.span("rwkv_act")?;
        kernels::encode_act(encoder, &self.device, x, act, len)
    }

    /// `slot::OUT` added to the stream.
    fn residual(&mut self) -> Result<(), MetalError> {
        let (h, out) = (self.sc.buf(slot::H), self.sc.buf(slot::OUT));
        let encoder = self.enc.span("rwkv_residual")?;
        encode_vec_add_at(encoder, &self.device, h, 0, out, (self.n * self.d) as u32)
    }

    /// The rows of `slot::XN` from `skip` on, `n` of them, each mixed with the
    /// one before by row `mix` of `lerp`, into `slot::MIXED`. `row` is where
    /// the layer keeps the row before the batch.
    fn mixed(
        &mut self,
        il: usize,
        lerp: (&std::sync::Arc<[f32]>, usize),
        row: usize,
        (skip, n): (usize, usize),
    ) -> Result<(), MetalError> {
        let d = self.d;
        let weights = resident_f32_shared(&self.device, lerp.0)?;
        let bufs = [
            At::of(self.sc.buf(slot::XN)),
            At::row(&self.layers[il].kept[self.side], row, d),
            At::row(&weights.buffer, lerp.1, d),
            At::of(self.sc.buf(slot::MIXED)),
        ];
        let encoder = self.enc.span("rwkv_mix")?;
        kernels::encode_mix(encoder, &self.device, bufs, (skip, n, d))
    }

    /// The last row of `slot::XN`, for the next batch.
    fn keep(&mut self, il: usize, row: usize) -> Result<(), MetalError> {
        let d = self.d;
        let last = At::row(self.sc.buf(slot::XN), self.n - 1, d);
        let to = At::row(&self.layers[il].kept[self.side ^ 1], row, d);
        let encoder = self.enc.span("rwkv_keep")?;
        encode_take(encoder, &self.device, last, to, d)
    }

    /// `up @ act(down @ mixed)` into slot `out`.
    fn low_rank(
        &mut self,
        l: &LowRankMetal<'_>,
        act: Option<Act<'_>>,
        out: usize,
    ) -> Result<(), MetalError> {
        let (dev, sc, n) = (&self.device, &self.sc, self.n);
        let (x, low) = (sc.buf(slot::MIXED), sc.buf(slot::LOW));
        let encoder = self.enc.span("rwkv_low_rank")?;
        encode_gemm(encoder, dev, &l.down, x, low, n)?;
        if let Some(act) = act {
            let rank = l.down.rows;
            kernels::encode_act(encoder, dev, At::of(low), act, (n * rank, rank))?;
        }
        encode_gemm(encoder, dev, &l.up, low, sc.buf(out), n)
    }

    /// `x @ m` of `slot::MIXED` into slot `out`.
    fn product(&mut self, m: &crate::gpu::MulMmSgLaunch<'_>, out: usize) -> Result<(), MetalError> {
        let encoder = self.enc.span("rwkv_product")?;
        let (x, out) = (self.sc.buf(slot::MIXED), self.sc.buf(out));
        encode_gemm(encoder, &self.device, m, x, out, self.n)
    }

    /// `build_rwkv7_time_mix` of `slot::XN` into `slot::OUT`, and what the next
    /// batch reads of this one.
    fn time_mix(&mut self, w: &TimeMixMetal<'_>, il: usize) -> Result<(), MetalError> {
        let (n, d) = (self.n, self.d);
        let (len, heads, all) = (n * d, d / HEAD_SIZE, (0, n));
        let dev = self.device.clone();
        let bias = |l: &LowRankMetal<'_>| match l.bias {
            Some(b) => resident_f32_shared(&dev, b),
            None => Err(MetalError::Unsupported("a low-rank term without its bias")),
        };

        self.mixed(il, (w.lerp, 0), 0, all)?;
        self.product(&w.receptance, slot::R)?;

        self.mixed(il, (w.lerp, 1), 0, all)?;
        self.low_rank(&w.decay, Some(Act::Tanh), slot::W)?;
        let decay = bias(&w.decay)?;
        let (x, act) = (self.sc.buf(slot::W), Act::Decay(At::of(&decay.buffer)));
        let encoder = self.enc.span("rwkv_act")?;
        kernels::encode_act(encoder, &dev, At::of(x), act, (len, d))?;

        self.mixed(il, (w.lerp, 2), 0, all)?;
        self.product(&w.key, slot::K)?;

        self.mixed(il, (w.lerp, 3), 0, all)?;
        let value = match &w.first_value {
            None => slot::FIRST,
            Some(_) => slot::V,
        };
        self.product(&w.value, value)?;
        if let Some(mix) = &w.first_value {
            self.low_rank(mix, None, slot::SHARE)?;
            let bias = bias(mix)?;
            let [v, first, share] =
                [slot::V, slot::FIRST, slot::SHARE].map(|s| At::of(self.sc.buf(s)));
            let encoder = self.enc.span("rwkv_value")?;
            kernels::encode_value(
                encoder,
                &dev,
                [v, first, share, At::of(&bias.buffer)],
                (n, d),
            )?;
        }

        self.mixed(il, (w.lerp, 4), 0, all)?;
        self.low_rank(&w.learning_rate, None, slot::A)?;
        let rate = bias(&w.learning_rate)?;
        let (x, act) = (self.sc.buf(slot::A), Act::SigmoidOf(At::of(&rate.buffer)));
        let encoder = self.enc.span("rwkv_act")?;
        kernels::encode_act(encoder, &dev, At::of(x), act, (len, d))?;

        if let Some(gate) = &w.gate {
            self.mixed(il, (w.lerp, 5), 0, all)?;
            self.low_rank(gate, Some(Act::Sigmoid), slot::GATE)?;
        }
        self.keep(il, 0)?;

        let (sc, held) = (&self.sc, &self.layers[il]);
        let at = |s: usize| At::of(sc.buf(s));
        let k_k = resident_f32_shared(&dev, w.k_k)?;
        let k_a = resident_f32_shared(&dev, w.k_a)?;
        let r_k = resident_f32_shared(&dev, w.r_k)?;
        let encoder = self.enc.span("rwkv_keys")?;
        let keys = Keys {
            k: at(slot::K),
            a: at(slot::A),
            r: at(slot::R),
            scales: [&k_k.buffer, &k_a.buffer, &r_k.buffer].map(|b| At::of(b)),
            minus: at(slot::MINUS),
            by_a: at(slot::BY_A),
            own: at(slot::OWN),
        };
        kernels::encode_keys(encoder, &dev, keys, (n, heads))?;

        let rows = [slot::R, slot::W, slot::K, value, slot::MINUS, slot::BY_A].map(at);
        let state = [self.side, self.side ^ 1].map(|s| At::of(&held.matrices[s]));
        let encoder = self.enc.span("rwkv_wkv")?;
        kernels::encode_wkv(encoder, &dev, rows, state, at(slot::Y), (n, heads))?;

        let norm = match w.group_norm {
            Some([w, b]) => Some([resident_f32_shared(&dev, w)?, resident_f32_shared(&dev, b)?]),
            None => None,
        };
        let norm = norm.as_ref();
        let join = Join {
            x: at(slot::Y),
            own: Some([at(value), at(slot::OWN)]),
            norm: norm.map(|[w, b]| ([&w.buffer, &b.buffer].map(|b| At::of(b)), GROUP_EPS)),
            gate: w.gate.as_ref().map(|_| at(slot::GATE)),
        };
        let encoder = self.enc.span("rwkv_join")?;
        kernels::encode_join(encoder, &dev, join, (n, heads))?;
        let encoder = self.enc.span("rwkv_product")?;
        encode_gemm(
            encoder,
            &dev,
            &w.output,
            sc.buf(slot::Y),
            sc.buf(slot::OUT),
            n,
        )
    }

    /// The feed-forward over the last `goes_on` rows, and its residual. The
    /// stream is those rows alone from here on.
    fn feed_forward(
        &mut self,
        l: &LayerMetal<'_>,
        il: usize,
        goes_on: usize,
    ) -> Result<(), MetalError> {
        let skip = self.n - goes_on;
        match &l.ffn {
            FfnMetal::ChannelMix {
                lerp,
                key,
                value,
                receptance,
            } => {
                self.norm(l.ffn_norm, [slot::H, slot::XN])?;
                if goes_on > 0 {
                    self.mixed(il, (lerp, 0), 1, (skip, goes_on))?;
                }
                self.keep(il, 1)?;
                if goes_on == 0 {
                    return Ok(());
                }
                self.crop(goes_on)?;
                self.product(key, slot::UP)?;
                let (len, width) = (goes_on * key.rows, key.rows);
                let (dev, up) = (&self.device, self.sc.buf(slot::UP));
                let out = self.sc.buf(slot::OUT);
                let encoder = self.enc.span("rwkv_ffn")?;
                kernels::encode_act(encoder, dev, At::of(up), Act::ReluSquared, (len, width))?;
                encode_gemm(encoder, dev, value, up, out, goes_on)?;
                if let Some((lerp, receptance)) = receptance {
                    self.mixed(il, (lerp, 0), 1, (skip, goes_on))?;
                    self.product(receptance, slot::R)?;
                    let len = goes_on * self.d;
                    self.act(slot::R, Act::Sigmoid, (len, len))?;
                    let sc = &self.sc;
                    let [out, r] = [slot::OUT, slot::R].map(|s| At::of(sc.buf(s)));
                    let encoder = self.enc.span("rwkv_act")?;
                    kernels::encode_act(encoder, &self.device, out, Act::Times(r), (len, len))?;
                }
            }
            FfnMetal::Gated { gate, up, down } => {
                if goes_on == 0 {
                    return Ok(());
                }
                self.crop(goes_on)?;
                self.norm(l.ffn_norm, [slot::H, slot::XN])?;
                let (dev, sc) = (&self.device, &self.sc);
                let (x, wide) = (sc.buf(slot::XN), sc.buf(slot::UP));
                let open = sc.buf(slot::FFN_GATE);
                let encoder = self.enc.span("rwkv_ffn")?;
                encode_gemm(encoder, dev, up, x, wide, goes_on)?;
                encode_gemm(encoder, dev, gate, x, open, goes_on)?;
                let bufs: [&Buf; 2] = [wide, open];
                kernels::encode_silu(encoder, dev, bufs.map(At::of), goes_on * up.rows)?;
                encode_gemm(encoder, dev, down, wide, sc.buf(slot::OUT), goes_on)?;
            }
        }
        self.residual()
    }

    /// The stream's last `n` rows, which are all of them or one, to its start.
    fn crop(&mut self, n: usize) -> Result<(), MetalError> {
        let before = std::mem::replace(&mut self.n, n);
        if before == n {
            return Ok(());
        }
        let h = self.sc.buf(slot::H);
        let last = At::row(h, before - 1, self.d);
        let encoder = self.enc.span("rwkv_crop")?;
        encode_take(encoder, &self.device, last, At::of(h), self.d)
    }
}

/// The lengths of a batch's scratch.
fn scratch_lens(model: &RwkvMetal<'_>, n: usize) -> [usize; slot::COUNT] {
    let mut lens = [n * model.n_embd; slot::COUNT];
    for s in [slot::LOW, slot::TERMS, slot::UP, slot::FFN_GATE] {
        lens[s] = 1;
    }
    lens[slot::OWN] = n * model.heads();
    lens[slot::LOGITS] = model.output.rows;
    for l in &model.layers {
        let terms = match &l.time {
            TimeMetal::Rwkv6(t) => {
                raise(&mut lens, slot::TERMS, n * t.mix_down.rows);
                [Some(&t.decay), None, None, None]
            }
            TimeMetal::Rwkv7(t) => [
                Some(&t.decay),
                Some(&t.learning_rate),
                t.first_value.as_ref(),
                t.gate.as_ref(),
            ],
        };
        for term in terms.into_iter().flatten() {
            raise(&mut lens, slot::LOW, n * term.down.rows);
        }
        match &l.ffn {
            FfnMetal::ChannelMix { key, .. } => raise(&mut lens, slot::UP, n * key.rows),
            FfnMetal::Gated { up, .. } => {
                raise(&mut lens, slot::UP, n * up.rows);
                raise(&mut lens, slot::FFN_GATE, n * up.rows);
            }
        }
    }
    lens
}
