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

use super::{MlaDsaDevice, MlaDsaMetal};
use crate::bind::At;
use crate::copy_cols::encode_copy_cols;
use crate::elem::{encode_softcap, encode_vec_add};
use crate::gdn_prefill::{encode_ffn_block, encode_gemm, slot, stream_lens, Enc};
use crate::gpu::{resident_f32_shared, shared_metal, MetalError};
use crate::latent_attn::LatentPass;
use crate::scratch_pool::Scratch;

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
    n: usize,
    latents: LatentPass,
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
        if n == 0 || rows.len() != n * d || dev.layers.len() != model.layers.len() {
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
        let batch = (n, dev.n_past);
        let latents = LatentPass::begin(&device, model.latent_layers(), batch, model.rms_eps)?;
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
            out,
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

    /// `rows` rows of the residual from row `first` on, normed by `gamma`
    /// into `slot::XN`.
    fn norm(&mut self, gamma: &Arc<[f32]>, first: usize, rows: usize) -> Result<(), MetalError> {
        let weight = resident_f32_shared(&self.device, gamma)?;
        let d = self.model.n_embd;
        let encoder = self.enc.span("mla_norm")?;
        let (h, xn) = (self.sc.buf(slot::H), self.sc.buf(slot::XN));
        // The kernel reads from a buffer's start, so another row goes to
        // the output's slot first.
        let from = match first {
            0 => h,
            _ => {
                let out = self.sc.buf(slot::OUT);
                let bands = ((At::row(h, first, d), d), (At::of(out), d));
                encode_copy_cols(encoder, &self.device, bands.0, bands.1, d, rows)?;
                out
            }
        };
        let (d, rows) = (d as u32, rows as u32);
        let eps = self.model.rms_eps;
        let dev = &self.device;
        crate::norm::encode_rms_norm_batch(encoder, dev, from, &weight.buffer, xn, d, rows, eps)
    }

    /// `slot::OUT` added to the residual.
    fn add(&mut self) -> Result<(), MetalError> {
        let encoder = self.enc.span("mla_add")?;
        let (h, out) = (self.sc.buf(slot::H), self.sc.buf(slot::OUT));
        let elems = (self.n * self.model.n_embd) as u32;
        encode_vec_add(encoder, &self.device, h, out, elems)
    }

    /// Layer `il`'s attention.
    pub fn mixer(&mut self, il: usize) {
        let layer = &self.model.layers[il];
        self.guarded(|run| {
            run.norm(layer.attn_norm, 0, run.n)?;
            let from = layer.attn.rows_from.unwrap_or(il);
            let stores = [il, from].map(|il| &run.dev.layers[il]);
            let (x, out) = (run.sc.buf(slot::XN), run.sc.buf(slot::OUT));
            let (enc, dev) = (&mut run.enc, &run.device);
            run.latents.encode(enc, dev, &layer.attn, stores, x, out)?;
            run.add()
        });
    }

    /// Layer `il`'s feed-forward.
    pub fn ffn(&mut self, il: usize) {
        let layer = &self.model.layers[il];
        self.guarded(|run| {
            run.norm(layer.ffn_norm, 0, run.n)?;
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
        self.norm(self.model.output_norm, self.n - 1, 1)?;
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
