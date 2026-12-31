//! The activations a fused prefill hands from one step to the next
//! matmul, in the width the kernels of that batch read.
//!
//! The GEMM rounds its activations to `half` in the tile, so a batch
//! only it serves is staged as `half` by the step that makes it (llama's
//! `kernel_mul_mm_*_f16`) and converted once instead of once a matmul.
//! A batch that can meet a few-row kernel or a matvec stays f32, which
//! is what both read, and so does one a GEMM with bfloat tiles reads. On a
//! GPU with tensor units every batch does: the GEMM there reads the
//! activations in place and cuts them itself ([`crate::few_row::stages_half`]).

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLDevice};

use crate::gpu::{MetalError, MulMmSgLaunch, ResidentWeightBuffer};
use crate::mem_ranges::MemRanges;

type Buf = ProtocolObject<dyn MTLBuffer>;
type Enc = ProtocolObject<dyn MTLComputeCommandEncoder>;
type Device = Retained<ProtocolObject<dyn MTLDevice>>;

/// What a batch's activations are stored as between two products. The plane's
/// bytes ([`Self::bytes`]), the steps that write it and the kernel that reads
/// it ([`ActPlane::matmul`]) all come from this one value: a size worked out
/// apart from it is a plane the kernels write past.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ActElem {
    F32,
    Half,
}

impl ActElem {
    /// What a batch of `rows` is staged as. `twins` is whether every GEMM
    /// that reads it has a half-activation entry
    /// ([`crate::gpu::mul_mm_sg_f16_fn`]).
    pub(crate) fn of_batch(rows: usize, twins: bool) -> Self {
        Self::of_gemm(twins && crate::few_row::stages_half(rows))
    }

    /// What a product that is the GEMM at any batch reads: half where the
    /// GEMM rounds to it anyway and has an entry for it (`twin`).
    pub(crate) fn of_gemm(twin: bool) -> Self {
        if twin && crate::few_row::gemm_rounds_activations() {
            Self::Half
        } else {
            Self::F32
        }
    }

    /// The bytes of `n` activations.
    pub(crate) fn bytes(self, n: usize) -> usize {
        n * match self {
            Self::F32 => 4,
            Self::Half => 2,
        }
    }
}

/// `rows` rows of activations in one scratch buffer.
#[derive(Clone, Copy)]
pub(crate) struct ActPlane<'a> {
    pub(crate) buf: &'a Buf,
    rows: usize,
    elem: ActElem,
}

impl<'a> ActPlane<'a> {
    pub(crate) fn new(buf: &'a Buf, rows: usize, elem: ActElem) -> Self {
        Self { buf, rows, elem }
    }

    pub(crate) fn is_half(&self) -> bool {
        self.elem == ActElem::Half
    }

    /// Panics where `n` activations do not fit in the buffer, ahead of the
    /// kernel that would write past it.
    pub(crate) fn assert_holds(&self, n: usize) {
        let (need, has) = (self.elem.bytes(n), self.buf.length());
        assert!(need <= has, "{n} activations need {need} bytes of {has}");
    }

    /// `self = rms_norm(x)`, per row.
    pub(crate) fn rms_norm(
        &self,
        enc: &Enc,
        device: &Device,
        x: &Buf,
        weight: &Buf,
        width: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        let encode = if self.is_half() {
            crate::norm::encode_rms_norm_f32_to_f16_batch
        } else {
            crate::norm::encode_rms_norm_batch
        };
        self.assert_holds(self.rows * width);
        let (n, rows) = (width as u32, self.rows as u32);
        encode(enc, device, x, weight, self.buf, n, rows, eps)
    }

    /// `h += add; self = rms_norm(h)`, per row.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn add_rms_norm(
        &self,
        enc: &Enc,
        device: &Device,
        h: &Buf,
        add: &Buf,
        weight: &Buf,
        width: usize,
        eps: f32,
    ) -> Result<(), MetalError> {
        let encode = if self.is_half() {
            crate::norm::encode_add_rms_norm_f32_to_f16_batch
        } else {
            crate::norm::encode_add_rms_norm_batch
        };
        self.assert_holds(self.rows * width);
        let (n, rows) = (width as u32, self.rows as u32);
        encode(enc, device, h, add, weight, self.buf, n, rows, eps)
    }

    /// `self = act(gate) * up` over `n` elements.
    pub(crate) fn glu(
        &self,
        enc: &Enc,
        device: &Device,
        gate: &Buf,
        up: &Buf,
        n: u32,
        gelu: bool,
    ) -> Result<(), MetalError> {
        self.assert_holds(n as usize);
        if self.is_half() {
            crate::elem::encode_act_mul_f32_to_f16(enc, device, gate, up, self.buf, n, gelu)
        } else if gelu {
            crate::elem::encode_gelu_mul(enc, device, gate, up, self.buf, n)
        } else {
            crate::glu::encode_silu_mul(enc, device, gate, up, self.buf, n)
        }
    }

    /// `src` as the next matmul reads it: converted into this plane for
    /// a half batch, `src` itself for an f32 one.
    pub(crate) fn stage(
        &self,
        enc: &Enc,
        mrs: &mut MemRanges,
        device: &Device,
        src: &'a Buf,
        width: usize,
    ) -> Result<&'a Buf, MetalError> {
        if !self.is_half() {
            return Ok(src);
        }
        mrs.begin_op(enc, &[src], &[self.buf]);
        self.assert_holds(self.rows * width);
        let n = (self.rows * width) as u32;
        crate::elem::encode_f32_to_f16(enc, device, src, self.buf, n)?;
        mrs.end_op(&[src], &[self.buf]);
        Ok(self.buf)
    }

    /// `out = x · Wᵀ`, where `x` is this plane or what [`Self::stage`]
    /// returned.
    pub(crate) fn matmul(
        &self,
        enc: &Enc,
        device: &Device,
        l: &MulMmSgLaunch<'_>,
        w: &ResidentWeightBuffer,
        x: &Buf,
        out: &Buf,
    ) -> Result<(), MetalError> {
        if self.is_half() {
            crate::gpu::encode_mul_mm_sg_f16(enc, device, l, w, x, out, self.rows)
        } else {
            crate::gpu::encode_mul_mm_sg(enc, device, l, w, x, out, self.rows)
        }
    }
}

#[cfg(test)]
mod tests;
