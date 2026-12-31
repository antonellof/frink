//! One batch, encoded into one command buffer.
//!
//! The encoder is serial, so each dispatch reads what the one before it
//! wrote and the scratch is reused layer after layer. An encode error is
//! kept and the rest of the batch encodes nothing; [`MlaDsaRun::finish`]
//! then returns it without committing, and no state has moved.

use std::sync::Arc;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLCommandBuffer, MTLCommandBufferStatus, MTLCommandEncoder, MTLCommandQueue, MTLDevice,
};

use super::looped::{self, encode_loop_gate};
use super::residual::{encode_mix, States};
use super::{LayerDevice, MixerMetal, MlaDsaDevice, MlaDsaMetal};
use crate::bind::At;
use crate::copy_cols::encode_copy_cols;
use crate::delta_attn::KdaPass;
use crate::elem::{encode_softcap, encode_vec_add};
use crate::gdn_prefill::{encode_ffn_block, encode_gemm, slot, stream_lens, Enc};
use crate::gpu::{resident_f32_shared, shared_metal, MetalError};
use crate::latent_attn::{LatentPass, LayerRun, Twice};
use crate::scratch_pool::Scratch;

const OTHER: MetalError = MetalError::Unsupported("a state made for another model");

/// One batch in flight. See the module docs.
pub struct MlaDsaRun<'d, 'a> {
    dev: &'d mut MlaDsaDevice,
    model: &'d MlaDsaMetal<'a>,
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    enc: Enc,
    ended: bool,
    /// The feed-forward's scratch, whose `slot::H` is the residual.
    sc: Scratch,
    /// The logits.
    out: Scratch,
    /// A pass over the layers that run twice, by `looped::slot`.
    pass: Option<Scratch>,
    /// The residual's stored states of this batch, `[n][n_embd]` each, and
    /// how many there are.
    stored: Option<Scratch>,
    held: usize,
    /// Whether the residual starts again from the next answer.
    fresh: bool,
    n: usize,
    latents: LatentPass,
    deltas: KdaPass,
    want_logits: bool,
    err: Option<MetalError>,
}

impl<'d, 'a> MlaDsaRun<'d, 'a> {
    /// Starts a batch after what `dev` holds, from the tokens' embedding
    /// `[n][n_embd]`. `model` is the one `dev` was made for.
    pub fn begin(
        dev: &'d mut MlaDsaDevice,
        model: &'d MlaDsaMetal<'a>,
        rows: &[f32],
        want_logits: bool,
    ) -> Result<Self, MetalError> {
        let d = model.n_embd;
        let n = rows.len() / d;
        if n == 0
            || rows.len() != n * d
            || dev.layers.len() != model.layers.len() + model.second_pass().len()
        {
            return Err(MetalError::Unsupported("a batch of another shape"));
        }
        dev.reserve(n)?;
        let shared = shared_metal()?;
        let device = shared.device.clone();
        let mut lens = stream_lens(n, d);
        for l in &model.layers {
            l.ffn.raise_lens(&mut lens, n);
        }
        let take =
            |lens: &[usize]| Scratch::take(&device, lens).ok_or(MetalError::BufferAllocFailed);
        let sc = take(&lens)?;
        let out = take(&[if want_logits { model.output.rows } else { 1 }])?;
        sc.write(slot::H, rows).ok_or(MetalError::CommandFailed)?;
        let pass = model.looped.as_ref().map(|_| take(&[n, n * d]));
        let pass = pass.transpose()?;
        let states = model.residual.as_ref();
        let states = states.map(|r| take(&[r.states(model.layers.len()) * n * d]));
        let stored = states.transpose()?;
        let (batch, twice) = ((n, dev.n_past), model.second_pass());
        let layers = model.latent_layers();
        let latents = LatentPass::begin(&device, layers, batch, model.rms_eps, twice)?;
        let deltas = KdaPass::begin(&device, model.delta_layers(), n)?;
        let cmd = shared
            .queue
            .commandBuffer()
            .ok_or(MetalError::CommandFailed)?;
        let enc = Enc {
            encoder: cmd
                .computeCommandEncoder()
                .ok_or(MetalError::CommandFailed)?,
            spans: crate::kernel_timing::SpanClock::begin(&device, 48 * (dev.layers.len() + 1)),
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
            out,
            pass,
            stored,
            held: 0,
            fresh: false,
            n,
            latents,
            deltas,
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

    /// What a block reads of `rows` rows of the residual from row `first`
    /// on, them or the mix that `score` makes of the stored states and them,
    /// normed by `gamma` into `slot::XN`.
    fn read(
        &mut self,
        score: Option<&Arc<[f32]>>,
        gamma: &Arc<[f32]>,
        first: usize,
        rows: usize,
    ) -> Result<(), MetalError> {
        let gamma = (gamma, self.model.rms_eps);
        let (Some(score), Some(stored), 1..) = (score, &self.stored, self.held) else {
            return self.norm_by(gamma, first, rows);
        };
        let weight = resident_f32_shared(&self.device, score)?;
        let score = (At::of(&weight.buffer), self.model.n_embd);
        let states = States {
            stored: At::of(stored.buf(0)),
            held: self.held,
            now: At::of(self.sc.buf(slot::H)),
            n: self.n,
        };
        let encoder = self.enc.span("mla_residual_mix")?;
        let (dev, out) = (&self.device, At::of(self.sc.buf(slot::OUT)));
        encode_mix(encoder, dev, states, score, out, (first, rows), gamma.1)?;
        self.norm_from(slot::OUT, gamma, rows)
    }

    /// Stores the residual, which starts again from the next answer.
    fn store(&mut self) -> Result<(), MetalError> {
        let Some(stored) = &self.stored else {
            return Ok(());
        };
        let (n, d) = (self.n, self.model.n_embd);
        let from = (At::of(self.sc.buf(slot::H)), d);
        let to = (At::row(stored.buf(0), self.held * n, d), d);
        let encoder = self.enc.span("mla_residual_store")?;
        encode_copy_cols(encoder, &self.device, from, to, d, n)?;
        self.held += 1;
        self.fresh = true;
        Ok(())
    }

    fn norm_by(
        &mut self,
        gamma: (&Arc<[f32]>, f32),
        first: usize,
        rows: usize,
    ) -> Result<(), MetalError> {
        let d = self.model.n_embd;
        // The kernel reads from a buffer's start, so another row goes to
        // the output's slot first.
        if first == 0 {
            return self.norm_from(slot::H, gamma, rows);
        }
        let encoder = self.enc.span("mla_norm")?;
        let (h, out) = (self.sc.buf(slot::H), self.sc.buf(slot::OUT));
        let bands = ((At::row(h, first, d), d), (At::of(out), d));
        encode_copy_cols(encoder, &self.device, bands.0, bands.1, d, rows)?;
        self.norm_from(slot::OUT, gamma, rows)
    }

    /// The first `rows` rows of slot `from`, normed into `slot::XN`.
    fn norm_from(
        &mut self,
        from: usize,
        (gamma, eps): (&Arc<[f32]>, f32),
        rows: usize,
    ) -> Result<(), MetalError> {
        let weight = resident_f32_shared(&self.device, gamma)?;
        let encoder = self.enc.span("mla_norm")?;
        let (from, xn) = (self.sc.buf(from), self.sc.buf(slot::XN));
        let (d, rows) = (self.model.n_embd as u32, rows as u32);
        let dev = &self.device;
        crate::norm::encode_rms_norm_batch(encoder, dev, from, &weight.buffer, xn, d, rows, eps)
    }

    /// `slot::OUT` added to the residual, or the residual's new start.
    fn add(&mut self) -> Result<(), MetalError> {
        let encoder = self.enc.span("mla_add")?;
        let (h, out) = (self.sc.buf(slot::H), self.sc.buf(slot::OUT));
        let (n, d) = (self.n, self.model.n_embd);
        if std::mem::take(&mut self.fresh) {
            let (from, to) = ((At::of(out), d), (At::of(h), d));
            return encode_copy_cols(encoder, &self.device, from, to, d, n);
        }
        encode_vec_add(encoder, &self.device, h, out, (n * d) as u32)
    }

    /// The start of pass `i` over the layers that run twice: its gate, and
    /// what it begins with.
    pub fn begin_pass(&mut self, i: usize) {
        self.guarded(|run| {
            let (model, n, d) = (run.model, run.n, run.model.n_embd);
            let Some(l) = &model.looped else {
                return Ok(());
            };
            run.norm_by((l.ones, l.eps), 0, n)?;
            let Some(pass) = &run.pass else {
                return Ok(());
            };
            let encoder = run.enc.span("mla_loop_begin")?;
            let (xn, gate) = (run.sc.buf(slot::XN), pass.buf(looped::slot::GATE));
            encode_gemm(encoder, &run.device, &l.gates[i].w, xn, gate, n)?;
            let from = (At::of(run.sc.buf(slot::H)), d);
            let to = (At::of(pass.buf(looped::slot::BEGAN)), d);
            encode_copy_cols(encoder, &run.device, from, to, d, n)
        });
    }

    /// The end of pass `i`.
    pub fn end_pass(&mut self, i: usize) {
        self.guarded(|run| {
            let (Some(l), Some(pass)) = (&run.model.looped, &run.pass) else {
                return Ok(());
            };
            let bufs = [
                run.sc.buf(slot::H),
                pass.buf(looped::slot::BEGAN),
                pass.buf(looped::slot::GATE),
            ];
            let shape = (run.n, run.model.n_embd);
            let encoder = run.enc.span("mla_loop_end")?;
            encode_loop_gate(
                encoder,
                &run.device,
                bufs.map(At::of),
                l.gates[i].bias,
                shape,
            )
        });
    }

    /// Layer `il`'s attention of either kind, `again` its place among the layers that run
    /// twice when this is its second.
    pub fn mixer(&mut self, il: usize, again: Option<usize>) {
        let layer = &self.model.layers[il];
        self.guarded(|run| {
            let residual = run.model.residual.as_ref();
            run.read(residual.map(|r| r.scores[il][0]), layer.attn_norm, 0, run.n)?;
            if residual.is_some_and(|r| il.is_multiple_of(r.block)) {
                run.store()?;
            }
            let (range, count) = (run.model.second_pass(), run.model.layers.len());
            let window = run.model.looped.as_ref().map_or(0, |l| l.window);
            let (x, out) = (run.sc.buf(slot::XN), run.sc.buf(slot::OUT));
            let (enc, dev) = (&mut run.enc, &run.device);
            let own = again.map_or(il, |place| count + place);
            let attn = match (&layer.mixer, &run.dev.layers[own]) {
                (MixerMetal::Latent(a), _) => a,
                (MixerMetal::Delta(k), LayerDevice::Delta(state)) => {
                    run.deltas.encode(enc, dev, k, state, x, out)?;
                    return run.add();
                }
                _ => return Err(OTHER),
            };
            let from = attn.rows_from.unwrap_or(il);
            let stores = [own, from].map(|i| &run.dev.layers[i]);
            let [LayerDevice::Latent(own), LayerDevice::Latent(source)] = stores else {
                return Err(OTHER);
            };
            let runs = LayerRun {
                own,
                source,
                twice: match again {
                    Some(place) => Some(Twice::Again { place, window }),
                    None => range.contains(&il).then(|| Twice::First {
                        place: il - range.start,
                    }),
                },
            };
            run.latents.encode(enc, dev, attn, runs, x, out)?;
            run.add()
        });
    }

    /// Layer `il`'s feed-forward.
    pub fn ffn(&mut self, il: usize) {
        let layer = &self.model.layers[il];
        self.guarded(|run| {
            let score = run.model.residual.as_ref().map(|r| r.scores[il][1]);
            run.read(score, layer.ffn_norm, 0, run.n)?;
            let (n, d) = (run.n, run.model.n_embd);
            encode_ffn_block(&mut run.enc, &run.device, &layer.ffn, &run.sc, n, d)?;
            if layer.ffn.routed.is_some() {
                let encoder = run.enc.span("mla_moe_sum")?;
                let (out, experts) = (run.sc.buf(slot::OUT), run.sc.buf(slot::MOE_OUT));
                encode_vec_add(encoder, &run.device, out, experts, (n * d) as u32)?;
            }
            run.add()
        });
    }

    /// The last token's residual, normed, through `output`.
    fn head(&mut self) -> Result<(), MetalError> {
        let score = self.model.residual.as_ref().map(|r| r.output);
        self.read(score, self.model.output_norm, self.n - 1, 1)?;
        let encoder = self.enc.span("mla_output")?;
        let (x, logits) = (self.sc.buf(slot::XN), self.out.buf(0));
        encode_gemm(encoder, &self.device, &self.model.output, x, logits, 1)?;
        let (vocab, cap) = (self.model.output.rows as u32, self.model.logit_cap);
        encode_softcap(encoder, &self.device, logits, vocab, cap.unwrap_or(0.0))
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
        crate::timing::commit_wait_note(&self.enc.cmd, "mla-dsa", 16, clock);
        self.enc.spans.take().finish(&self.enc.cmd, "mla-dsa", 4);
        if self.enc.cmd.status() != MTLCommandBufferStatus::Completed {
            return Err(MetalError::CommandFailed);
        }
        self.dev.n_past += self.n;
        Ok(match self.want_logits {
            true => crate::host_copy::read(self.out.buf(0), self.model.output.rows),
            false => Vec::new(),
        })
    }
}

impl Drop for MlaDsaRun<'_, '_> {
    /// A run dropped before [`MlaDsaRun::finish`] still ends its encoder:
    /// Metal asserts on one released open. Nothing is committed.
    fn drop(&mut self) {
        if !self.ended {
            self.enc.encoder.endEncoding();
        }
    }
}
