//! A vision tower's products with its weights, each by the kernel
//! ggml-metal multiplies it with.
//!
//! [`crate::few_row`] has the rule: the GEMM from nine rows over a matrix at
//! least 32 wide, before it the few-row kernels to 16 rows where the width is
//! whole steps, and the decode matvec a row at a time for the rest. Only the
//! GEMM rounds. A patch embedding is not such a product
//! ([`VisionSession::conv`]).

use super::{VisionBuf, VisionSession, K_BLOCK, VISION_KERNEL_SRC};
use crate::act_plane::ActElem;
use crate::attn::upload_f32;
use crate::dispatch::dispatch_counted;
use crate::elem::encode_vec_add_rows;
use crate::few_row::{encode_unless_gemm, path_for, MatPath};
use crate::gpu::{
    encode_gemm_tiles, encode_mul_mm_sg_f16, ensure_pipeline, resident_packed_weight_buffer,
    resident_weight_buffer, MetalError, MulMmSgLaunch,
};
use half::f16;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLDevice, MTLResourceOptions, MTLSize};
use std::ptr::NonNull;

/// A weight matrix as the host holds it, `rows x cols` row-major.
#[derive(Clone, Copy)]
pub enum VisionWeight<'a> {
    F32(&'a [f32]),
    F16(&'a [f16]),
    /// BF16, each value held as the f32 it widens to (its low sixteen
    /// bits zero), as `frink_models::mmproj` keeps it for the CPU.
    Bf16(&'a [f32]),
    /// Q8_0 blocks as the file stores them, `cols / 32` a row.
    Q8_0(&'a [u8]),
    /// Q4_1 blocks as the file stores them, `cols / 32` a row.
    Q4_1(&'a [u8]),
}

impl VisionWeight<'_> {
    /// Values, not bytes.
    fn len(&self) -> usize {
        match self {
            Self::F32(w) | Self::Bf16(w) => w.len(),
            Self::F16(w) => w.len(),
            Self::Q8_0(b) => b.len() / frink_quant::Q8_0_BLOCK_BYTES * K_BLOCK,
            Self::Q4_1(b) => b.len() / frink_quant::Q4_1_BLOCK_BYTES * K_BLOCK,
        }
    }

    /// The host bytes: the cache's key and fingerprint.
    fn bytes(&self) -> &[u8] {
        match self {
            // SAFETY: an initialised `[f32]` or `[f16]` is
            // `size_of_val` initialised bytes, and `u8` has no alignment
            // requirement; the view borrows the slice.
            Self::F32(w) | Self::Bf16(w) => crate::host_copy::bytes_of(w),
            Self::F16(w) => crate::host_copy::bytes_of(w),
            Self::Q8_0(b) | Self::Q4_1(b) => b,
        }
    }

    /// The name [`crate::few_row`]'s rule knows the kind by.
    fn kind(&self) -> &'static str {
        match self {
            Self::F32(_) => "F32",
            Self::F16(_) => "F16",
            Self::Bf16(_) => "BF16",
            Self::Q8_0(_) => "Q8_0",
            Self::Q4_1(_) => "Q4_1",
        }
    }

    /// The matrix where the host holds it, for the kernels that multiply in
    /// f32: the entry, and the bytes and values of a block. A BF16 matrix is
    /// held widened, which is what its kernels would widen it to.
    fn in_place(&self) -> (&'static str, usize, usize) {
        match self {
            Self::F32(_) => ("f32_mul_mm_sg", 4, 1),
            Self::F16(_) => ("f16_mul_mm_sg", 2, 1),
            Self::Bf16(_) => ("f32_bf16_mul_mm_sg", 4, 1),
            Self::Q8_0(_) => ("q8_0_mul_mm_sg", frink_quant::Q8_0_BLOCK_BYTES, K_BLOCK),
            Self::Q4_1(_) => ("q4_1_mul_mm_sg", frink_quant::Q4_1_BLOCK_BYTES, K_BLOCK),
        }
    }

    /// The GEMM entry and the bytes of one element of a packed row (a
    /// Q8_0 or Q4_1 row is never packed: it is whole 32-value blocks).
    fn gemm(&self) -> (&'static str, usize) {
        match self {
            Self::F32(_) => ("f32_mul_mm_sg", 4),
            Self::F16(_) => ("f16_mul_mm_sg", 2),
            Self::Bf16(_) => ("bf16_mul_mm_sg", 2),
            Self::Q8_0(_) => ("q8_0_mul_mm_sg", 0),
            Self::Q4_1(_) => ("q4_1_mul_mm_sg", 0),
        }
    }

    /// Rows of `cols` as the GEMM reads them, rows of `padded` with a
    /// zero tail: f32 with the bits of `keep`, half, or bf16 bits.
    fn packed(&self, cols: usize, padded: usize, keep: u32) -> Vec<u8> {
        let rows = self.len() / cols;
        let row = |r: usize| r * cols..(r + 1) * cols;
        let mut out = Vec::with_capacity(rows * padded * self.gemm().1);
        let pad = |out: &mut Vec<u8>, width: usize| {
            out.resize(out.len() + (padded - cols) * width, 0);
        };
        for r in 0..rows {
            match self {
                Self::F32(w) => {
                    let kept = |v: &f32| (v.to_bits() & keep).to_le_bytes();
                    out.extend(w[row(r)].iter().flat_map(kept));
                    pad(&mut out, 4);
                }
                Self::F16(w) => {
                    out.extend(w[row(r)].iter().flat_map(|v| v.to_le_bytes()));
                    pad(&mut out, 2);
                }
                Self::Bf16(w) => {
                    let bits = |v: &f32| ((v.to_bits() >> 16) as u16).to_le_bytes();
                    out.extend(w[row(r)].iter().flat_map(bits));
                    pad(&mut out, 2);
                }
                Self::Q8_0(_) | Self::Q4_1(_) => unreachable!("a quantized row is whole blocks"),
            }
        }
        out
    }
}

impl VisionSession {
    /// `w x` for `n` rows of `x` (each `cols` wide): `n` rows of `rows`,
    /// then `bias` added to each, by the kernel ggml-metal takes for that
    /// many rows of that width ([`crate::few_row::path_for`]). BF16 is refused
    /// on a GPU without bfloat, where ggml-metal has no such kernel.
    pub fn matmul(
        &mut self,
        w: VisionWeight<'_>,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
        x: &VisionBuf,
        n: usize,
    ) -> Result<VisionBuf, MetalError> {
        if let Some(b) = bias {
            assert_eq!(b.len(), rows, "vision matmul: bias width");
        }
        // Every kind starts on an even byte: with an f32, a half, or a block
        // that begins with a half.
        let out = match path_for(w.kind(), cols, n, true) {
            MatPath::Gemm => self.gemm(w, rows, cols, x, n, !0)?,
            _ => self.unrounded(w, rows, cols, x, n)?,
        };
        if let Some(b) = bias.filter(|_| out.len > 0) {
            let (enc, device) = self.encoder()?;
            let b_buf = upload_f32(&device, b)?;
            encode_vec_add_rows(&enc, &device, &out.buf, &b_buf, rows as u32, n as u32)?;
        }
        Ok(out)
    }

    /// `ggml_conv_2d`'s product of `n` patches, each `cols` values in half,
    /// with the kernel `w` of `rows` channels. ggml hands the patches over as
    /// `src0` and the kernel as `src1`, so the rows its rule counts are the
    /// channels, of which a tower has more than any few-row kernel takes: the
    /// GEMM, whatever `n`. A tensor unit reads an F32 `src1` in place and
    /// cuts it to 11 significant bits; elsewhere both sides are rounded to
    /// half and the order does not show.
    pub fn conv(
        &mut self,
        w: VisionWeight<'_>,
        rows: usize,
        cols: usize,
        x: &VisionBuf,
        n: usize,
    ) -> Result<VisionBuf, MetalError> {
        let cut = crate::tensor_mm::has_tensor();
        self.gemm(w, rows, cols, x, n, if cut { !0x1fff } else { !0 })
    }

    fn check(w: VisionWeight<'_>, rows: usize, cols: usize, x: &VisionBuf, n: usize) {
        assert_eq!(w.len(), rows * cols, "vision matmul: weight shape");
        assert_eq!(
            x.len,
            n * cols,
            "vision matmul: input is not n rows of cols"
        );
    }

    /// The few-row kernel or the matvec, which multiply f32 activations by
    /// the weights as the file has them and round neither.
    fn unrounded(
        &mut self,
        w: VisionWeight<'_>,
        rows: usize,
        cols: usize,
        x: &VisionBuf,
        n: usize,
    ) -> Result<VisionBuf, MetalError> {
        Self::check(w, rows, cols, x, n);
        refuse_bf16(w)?;
        let out = self.alloc(n * rows)?;
        if out.len == 0 {
            return Ok(out);
        }
        let (fn_name, block_bytes, block_elems) = w.in_place();
        let launch = MulMmSgLaunch {
            weights: w.bytes(),
            rows,
            row_bytes: cols / block_elems * block_bytes,
            fn_name,
            block_bytes,
            block_elems,
            scale: None,
        };
        let (enc, device) = self.encoder()?;
        let resident = resident_weight_buffer(&device, w.bytes())?;
        if !encode_unless_gemm(&enc, &device, &launch, &resident, &x.buf, &out.buf, n)? {
            return Err(MetalError::Unsupported(
                "a vision matrix whose kernel changes with where it lies",
            ));
        }
        Ok(out)
    }

    /// ggml-metal's `kernel_mul_mm` staging for every weight type: both sides
    /// rounded to the tile's type, half but for BF16, and f32 accumulation. On
    /// tensor units `x` is handed over in f32
    /// ([`crate::few_row::gemm_rounds_activations`]). An F32 weight keeps the
    /// bits of `keep`.
    ///
    /// - F32: `kernel_mul_mm_f32_f32`. F16: `kernel_mul_mm_f16_f32`, the
    ///   half rows resident as the file holds them.
    /// - Q8_0: `kernel_mul_mm_q8_0_f32` (`q8_0_mul_mm_sg`), each weight
    ///   `half(q * d)`. The activation is NOT quantized to Q8_0, as it
    ///   is on the CPU: ggml-metal's GEMM never does. Q4_1 likewise
    ///   (`kernel_mul_mm_q4_1_f32`), each weight `half(q * d + m)`.
    /// - BF16: `kernel_mul_mm_bf16_f32` stages both sides as bfloat.
    fn gemm(
        &mut self,
        w: VisionWeight<'_>,
        rows: usize,
        cols: usize,
        x: &VisionBuf,
        n: usize,
        keep: u32,
    ) -> Result<VisionBuf, MetalError> {
        Self::check(w, rows, cols, x, n);
        refuse_bf16(w)?;
        let out = self.alloc(n * rows)?;
        if n == 0 || rows == 0 {
            return Ok(out);
        }
        let padded = cols.next_multiple_of(K_BLOCK);
        let device = self.device().clone();
        let (fn_name, elem) = w.gemm();
        let (resident, row_bytes, block_bytes) = match w {
            VisionWeight::Q8_0(b) | VisionWeight::Q4_1(b) => {
                assert_eq!(
                    padded, cols,
                    "vision matmul: quantized rows are whole blocks"
                );
                let block = match w {
                    VisionWeight::Q4_1(_) => frink_quant::Q4_1_BLOCK_BYTES,
                    _ => frink_quant::Q8_0_BLOCK_BYTES,
                };
                (
                    resident_weight_buffer(&device, b)?,
                    cols / K_BLOCK * block,
                    block,
                )
            }
            VisionWeight::F32(_) | VisionWeight::F16(_) if padded == cols && keep == !0 => (
                resident_weight_buffer(&device, w.bytes())?,
                padded * elem,
                K_BLOCK * elem,
            ),
            _ => (
                resident_packed_weight_buffer(&device, w.bytes(), || {
                    Ok(w.packed(cols, padded, keep))
                })?,
                padded * elem,
                K_BLOCK * elem,
            ),
        };
        let act = ActElem::of_gemm(!matches!(w, VisionWeight::Bf16(_)));
        let x_rows = self.gemm_rows(x, n, cols, padded, act)?;
        let launch = MulMmSgLaunch {
            weights: w.bytes(),
            rows,
            row_bytes,
            fn_name,
            block_bytes,
            block_elems: K_BLOCK,
            scale: None,
        };
        let (enc, device) = self.encoder()?;
        let encode = match act {
            ActElem::Half => encode_mul_mm_sg_f16,
            ActElem::F32 => encode_gemm_tiles,
        };
        encode(&enc, &device, &launch, &resident, &x_rows, &out.buf, n)?;
        Ok(out)
    }

    /// `x`'s `n` rows of `cols` as rows of `padded`, the tail zero, as
    /// `act`.
    fn gemm_rows(
        &mut self,
        x: &VisionBuf,
        n: usize,
        cols: usize,
        padded: usize,
        act: ActElem,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, MetalError> {
        let out = self
            .device()
            .newBufferWithLength_options(
                act.bytes(n * padded),
                MTLResourceOptions::StorageModeShared,
            )
            .ok_or(MetalError::BufferAllocFailed)?;
        let (enc, device) = self.encoder()?;
        let kernel = match act {
            ActElem::Half => "vision_rows_to_f16",
            ActElem::F32 => "vision_rows_to_f32",
        };
        let pipe = ensure_pipeline(&device, VISION_KERNEL_SRC, kernel)?;
        enc.setComputePipelineState(&pipe.0);
        // SAFETY: the buffers outlive the command buffer (it retains
        // them), and `setBytes` copies each local before returning.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&x.buf), 0, 0);
            enc.setBuffer_offset_atIndex(Some(&out), 0, 1);
            for (idx, mut v) in [(2usize, cols as u32), (3, padded as u32), (4, n as u32)] {
                enc.setBytes_length_atIndex(
                    NonNull::new(&mut v as *mut u32 as *mut _).unwrap(),
                    4,
                    idx,
                );
            }
        }
        dispatch_counted(
            &enc,
            MTLSize {
                width: padded.div_ceil(K_BLOCK),
                height: n,
                depth: 1,
            },
            MTLSize {
                width: K_BLOCK,
                height: 1,
                depth: 1,
            },
        );
        Ok(out)
    }
}

fn refuse_bf16(w: VisionWeight<'_>) -> Result<(), MetalError> {
    if matches!(w, VisionWeight::Bf16(_)) && !crate::tensor_mm::has_bfloat() {
        return Err(MetalError::Unsupported(
            "a BF16 vision matrix on a GPU without bfloat",
        ));
    }
    Ok(())
}
