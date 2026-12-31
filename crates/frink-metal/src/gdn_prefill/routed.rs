//! A routed layer's experts beside its shared one, in the model's width or
//! in a latent of their own.

use std::sync::Arc;

use super::{cols_of, encode_gemm, raise, slot, Enc};
use crate::bind::Dev;
use crate::gpu::{resident_f32_shared, MetalError, MulMmSgLaunch};
use crate::scratch_pool::Scratch;

/// The routed half of a prefill FFN: the experts through the id
/// kernels as the dense prefill stack runs them
/// (`crate::gpu::encode_moe_prefill_ffn`), and the shared expert's
/// sigmoid gate.
pub struct PrefillRouted<'a> {
    pub moe: crate::gpu::PrefillMoeMetal<'a>,
    /// `blk.N.ffn_gate_inp_shexp.weight`, `[hidden]`.
    pub shared_gate: Option<&'a Arc<[f32]>>,
    pub latent: Option<ExpertLatent<'a>>,
}

/// The matrices between the model's width and one of the experts' own, and
/// the norm of the experts' sum in it, with its epsilon.
pub struct ExpertLatent<'a> {
    pub down: MulMmSgLaunch<'a>,
    pub norm: Option<(&'a Arc<[f32]>, f32)>,
    pub up: MulMmSgLaunch<'a>,
}

impl ExpertLatent<'_> {
    fn fits(&self, hidden: usize, width: usize) -> bool {
        self.down.rows == width
            && cols_of(&self.down) == hidden
            && self.norm.is_none_or(|(w, _)| w.len() == width)
            && self.up.rows == hidden
            && cols_of(&self.up) == width
    }
}

impl PrefillRouted<'_> {
    pub(crate) fn fits(&self, hidden: usize) -> bool {
        let width = self.moe.packed.hidden_rows;
        self.moe.oai.is_none()
            && self.moe.is_supported()
            && self.moe.router.cols() == hidden
            && match &self.latent {
                None => width == hidden,
                Some(l) => l.fits(hidden, width),
            }
            && self.shared_gate.is_none_or(|g| g.len() == hidden)
    }

    pub(crate) fn raise_lens(&self, lens: &mut [usize], rows: usize, hidden: usize) {
        let width = self.moe.packed.hidden_rows;
        // Half the floats would hold the f16 copy; a whole width keeps the
        // pool's sizes few.
        raise(lens, slot::XN16, rows * width);
        raise(lens, slot::MOE_OUT, rows * hidden);
        if self.latent.is_some() {
            raise(lens, slot::LATENT, rows * width);
            raise(lens, slot::LATENT_SUM, rows * width);
        }
    }
}

/// The experts over `rows` rows of `slot::XN`, into `slot::MOE_OUT`.
pub(crate) fn encode(
    enc: &mut Enc,
    device: &Dev,
    r: &PrefillRouted<'_>,
    sc: &Scratch,
    rows: usize,
) -> Result<(), MetalError> {
    let b = |i: usize| sc.buf(i);
    let (x, sum) = match &r.latent {
        None => (b(slot::XN), b(slot::MOE_OUT)),
        Some(l) => {
            let encoder = enc.span("pf_latent_down")?;
            encode_gemm(encoder, device, &l.down, b(slot::XN), b(slot::LATENT), rows)?;
            (b(slot::LATENT), b(slot::LATENT_SUM))
        }
    };
    let bound = crate::gpu::moe_packed_resident(device, &r.moe.packed)?;
    let router_w = crate::gpu::resident_weight_buffer(device, r.moe.router.weights)?;
    // Opens its own spans, one per part (`moe_router`, ...); the run's
    // encoder is serial, so the hazard tracker only adds barriers it
    // would not need.
    crate::gpu::encode_moe_prefill_ffn(
        &mut enc.encoder,
        &mut enc.spans,
        &enc.cmd,
        &mut crate::mem_ranges::MemRanges::new(),
        device,
        &r.moe,
        &bound,
        &router_w,
        None,
        b(slot::XN),
        x,
        b(slot::XN16),
        sum,
        rows,
    )?;
    let Some(l) = &r.latent else {
        return Ok(());
    };
    let encoder = enc.span("pf_latent_up")?;
    let normed = match l.norm {
        None => sum,
        Some((weight, eps)) => {
            let weight = resident_f32_shared(device, weight)?;
            // The experts' input has been read.
            let (out, width) = (b(slot::LATENT), l.down.rows as u32);
            let n = rows as u32;
            crate::norm::encode_rms_norm_batch(
                encoder,
                device,
                sum,
                &weight.buffer,
                out,
                width,
                n,
                eps,
            )?;
            out
        }
    };
    encode_gemm(encoder, device, &l.up, normed, b(slot::MOE_OUT), rows)
}
