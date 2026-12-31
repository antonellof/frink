//! A vision encoder's ops on the device (docs/plans/multimodal.md, step
//! 6b): what `frink_models::mmproj`'s Qwen-VL graph asks of a backend,
//! encoded into one command buffer that runs until the host reads a
//! result back.
//!
//! The graph stays in `frink_models::mmproj` (ADR 0004); this module is
//! its Metal ops, each one an existing kernel where one fits (ADR 0010):
//!
//! | op | kernel |
//! |---|---|
//! | a weight times a batch | `*_mul_mm_sg_f16` (`kernel_mul_mm`'s staging: both sides rounded to half, f32 accumulation): `f32_`, `f16_` (the half rows resident as the file holds them), `q8_0_`, `q4_1_` and `bf16_`, any width ([`VisionSession::matmul`]) |
//! | a bias, a residual | `vec_add_f32` |
//! | RMS norm | `rms_norm_f32` |
//! | SwiGLU | `silu_mul_f32` |
//! | K and V to f16 | `f32_to_f16` |
//! | the vision M-RoPE (Qwen-VL), Pixtral's 2D RoPE | `rope_neox_pairs` or `rope_norm_pairs` over four position streams, a per-band divisor setting each band's exponent ([`VisionSession::rope_table`], [`VisionRopeLayout`]) |
//! | attention, whole or block-diagonal | `gqa_prefill`, its keys per query from `AttnMask::visible` |
//!
//! and five small kernels where none fits: LayerNorm, GELU, erf GELU and
//! quick GELU, each ggml-metal's at the pin (`kernel_norm_f32`,
//! `unary.metal`'s `OP_UNARY_NUM_GELU`, `_GELU_ERF` and `_GELU_QUICK`), and the GEMM
//! input's conversion to half rows padded to the GEMM's 32-wide blocks.
//!
//! # Widths the GEMM does not tile
//!
//! The simdgroup GEMM reads K in blocks of 32 with no bounds check, and
//! real vision towers have K = 588 (a 14-pixel patch's im2col row) and
//! 3420 (Qwen2.5-VL's FFN). ggml-metal zero-fills the tail
//! (`FC_mul_mm_bc_inp`); here the weight is uploaded with its rows
//! padded by zeros once ([`crate::gpu::resident_packed_weight_buffer`])
//! and the activations are padded as they are converted to half. A zero
//! times a zero adds nothing, so the product is the one an unpadded
//! kernel would give.

use crate::attn::{alloc_f32_buffer, encode_gqa_prefill, upload_f32, AttnMask, PrefillAttnKernel};
use crate::dispatch::{dispatch_counted, wait_counted};
use crate::elem::{encode_f32_to_f16, encode_vec_add, encode_vec_add_rows};
use crate::glu::encode_silu_mul;
use crate::gpu::{
    encode_gemm_tiles, encode_mul_mm_sg_f16, ensure_pipeline, resident_packed_weight_buffer,
    resident_weight_buffer, shared_metal, MetalError, MulMmSgLaunch, SharedMetal,
};
use crate::moe_slot_map::upload_u32;
use crate::norm::encode_rms_norm_batch;
use crate::rope::{encode_rope_batch, MetalRope, MetalRopeLayout};
use crate::rope_positions::EncodedPositions;
use half::f16;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue, MTLComputeCommandEncoder,
    MTLDevice, MTLResourceOptions, MTLSize,
};
use std::ptr::NonNull;
use std::sync::Arc;

/// The GEMM's K block.
const K_BLOCK: usize = 32;

const VISION_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// The sum of `v` over the threadgroup, through `scratch` (one float per
// simdgroup). Every thread gets the total.
inline float tg_sum(float v, threadgroup float* scratch, uint tg, uint sgitg, uint tiisg) {
    v = simd_sum(v);
    if (tiisg == 0u) {
        scratch[sgitg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint nsg = (tg + 31u) / 32u;
    float t = tiisg < nsg ? scratch[tiisg] : 0.0f;
    t = simd_sum(t);
    // The next call writes `scratch` again: every thread has read it.
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

// ggml-metal `kernel_norm_f32` (norm.metal at the pin), one row a
// threadgroup: the mean, the deviations, their mean square, `1/sqrt(var
// + eps)`, then `build_norm`'s weight (flags bit 0) and bias (bit 1).
kernel void vision_layer_norm_f32(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    device const float* w [[buffer(2)]],
    device const float* b [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& flags [[buffer(6)]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    uint row [[threadgroup_position_in_grid]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    uint tiisg [[thread_index_in_simdgroup]],
    threadgroup float* scratch [[threadgroup(0)]]
) {
    device const float* xr = x + (size_t)row * n;
    device float* yr = out + (size_t)row * n;
    float s = 0.0f;
    for (uint i = tid; i < n; i += tg) {
        s += xr[i];
    }
    const float mean = tg_sum(s, scratch, tg, sgitg, tiisg) / float(n);
    float v = 0.0f;
    for (uint i = tid; i < n; i += tg) {
        const float d = xr[i] - mean;
        yr[i] = d;
        v += d * d;
    }
    const float variance = tg_sum(v, scratch, tg, sgitg, tiisg) / float(n);
    const float scale = 1.0f / sqrt(variance + eps);
    // Each thread rereads only the elements it wrote above.
    for (uint i = tid; i < n; i += tg) {
        float y = yr[i] * scale;
        if ((flags & 1u) != 0u) {
            y = y * w[i];
        }
        if ((flags & 2u) != 0u) {
            y = y + b[i];
        }
        yr[i] = y;
    }
}

constant float GELU_COEF_A = 0.044715f;
constant float SQRT_2_OVER_PI = 0.79788456080286535587989211986876f;
constant float GELU_QUICK_COEF = -1.702f;

// `OP_UNARY_NUM_GELU` (unary.metal at the pin), in place.
kernel void vision_gelu_f32(
    device float* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + precise::tanh(SQRT_2_OVER_PI * v * (1.0f + GELU_COEF_A * v * v)));
    }
}

// `erf_approx` (common.h at the pin): Abramowitz and Stegun 7.1.26,
// within 1.5e-7 of erf.
inline float erf_approx(float x) {
    const float s = sign(x);
    x = fabs(x);
    const float t = 1.0f / (1.0f + 0.3275911f * x);
    const float y = 1.0f - (((((1.061405429f * t - 1.453152027f) * t) + 1.421413741f) * t
        - 0.284496736f) * t + 0.254829592f) * t * exp(-x * x);
    return s * y;
}

// `OP_UNARY_NUM_GELU_ERF` (unary.metal at the pin), in place.
kernel void vision_gelu_erf_f32(
    device float* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + erf_approx(0.70710678118654752440084436210484f * v));
    }
}

// `OP_UNARY_NUM_GELU_QUICK` (unary.metal at the pin), in place.
kernel void vision_gelu_quick_f32(
    device float* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        const float v = x[i];
        x[i] = v * (1.0f / (1.0f + exp(GELU_QUICK_COEF * v)));
    }
}

// `x[r] *= scale` for every row of `width`: `ggml_mul` by a broadcast
// vector (a ViT's layer scale), in place.
kernel void vision_mul_rows_f32(
    device float* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    constant uint& width [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) {
        x[i] *= scale[i % width];
    }
}

// Rows of `cols` as rows of `padded`, the tail zero: a GEMM's
// activations, as half where its tile rounds them to half anyway and as
// f32 for a bfloat tile.
template<typename T>
kernel void vision_rows(
    device const float* src [[buffer(0)]],
    device T* dst [[buffer(1)]],
    constant uint& cols [[buffer(2)]],
    constant uint& padded [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint c = gid.x;
    const uint r = gid.y;
    if (c < padded && r < rows) {
        dst[(size_t)r * padded + c] = T(c < cols ? src[(size_t)r * cols + c] : 0.0f);
    }
}
template [[host_name("vision_rows_to_f16")]] kernel void vision_rows<half>(
    device const float*, device half*, constant uint&, constant uint&, constant uint&, uint2);
template [[host_name("vision_rows_to_f32")]] kernel void vision_rows<float>(
    device const float*, device float*, constant uint&, constant uint&, constant uint&, uint2);
"#;

/// `build_norm` with `LLM_NORM`: `rows` rows of `width`, each less its mean
/// over its deviation, times `w`, plus `b`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_layer_norm_rows(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    x: &ProtocolObject<dyn MTLBuffer>,
    out: &ProtocolObject<dyn MTLBuffer>,
    w: Option<&ProtocolObject<dyn MTLBuffer>>,
    b: Option<&ProtocolObject<dyn MTLBuffer>>,
    width: usize,
    rows: usize,
    eps: f32,
) -> Result<(), MetalError> {
    use crate::bind::{bind, f, size, u, At};
    let pipe = ensure_pipeline(device, VISION_KERNEL_SRC, "vision_layer_norm_f32")?;
    enc.setComputePipelineState(&pipe.0);
    let flags = usize::from(w.is_some()) | (usize::from(b.is_some()) << 1);
    // An absent weight or bias binds `x`, which the kernel never reads for
    // it.
    let bufs = [x, out, w.unwrap_or(x), b.unwrap_or(x)].map(At::of);
    bind(enc, &bufs, &[u(width), f(eps), u(flags)]);
    // SAFETY: a float a simdgroup, 32 at most.
    unsafe { enc.setThreadgroupMemoryLength_atIndex(32 * 4, 0) };
    let tg = width.next_power_of_two().clamp(32, 256);
    dispatch_counted(enc, size(rows, 1), size(tg, 1));
    Ok(())
}

/// An activation on the device: `len` floats in a shared buffer.
pub struct VisionBuf {
    buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    len: usize,
}

impl VisionBuf {
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

/// A weight matrix as the host holds it, `rows x cols` row-major.
#[derive(Clone, Copy)]
pub enum VisionWeight<'a> {
    F32(&'a [f32]),
    /// A patch embedding's F32 kernel. `ggml_conv_2d` multiplies with the
    /// patches as `src0` and the kernel as `src1`, which a tensor unit reads
    /// in place as f32 and cuts to 11 significant bits; elsewhere both sides
    /// are rounded to half and the order does not show.
    PatchKernel(&'a [f32]),
    F16(&'a [f16]),
    /// BF16, each value held as the f32 it widens to (its low sixteen
    /// bits zero), as `frink_models::mmproj` keeps it for the CPU.
    Bf16(&'a [f32]),
    /// Q8_0 blocks as the file stores them, `cols / 32` a row.
    Q8_0(&'a [u8]),
    /// Q4_1 blocks as the file stores them, `cols / 32` a row.
    Q4_1(&'a [u8]),
}

/// The largest finite half: on a device without bfloat a BF16 weight past
/// it would stage as an infinity in the GEMM's tile.
const HALF_MAX: f32 = 65504.0;

impl VisionWeight<'_> {
    /// Values, not bytes.
    fn len(&self) -> usize {
        match self {
            Self::F32(w) | Self::PatchKernel(w) | Self::Bf16(w) => w.len(),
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
            Self::F32(w) | Self::PatchKernel(w) | Self::Bf16(w) => crate::host_copy::bytes_of(w),
            Self::F16(w) => crate::host_copy::bytes_of(w),
            Self::Q8_0(b) | Self::Q4_1(b) => b,
        }
    }

    /// The GEMM entry and the bytes of one element of a packed row (a
    /// Q8_0 or Q4_1 row is never packed: it is whole 32-value blocks).
    fn gemm(&self) -> (&'static str, usize) {
        match self {
            Self::F32(_) | Self::PatchKernel(_) => ("f32_mul_mm_sg", 4),
            Self::F16(_) => ("f16_mul_mm_sg", 2),
            Self::Bf16(_) => ("bf16_mul_mm_sg", 2),
            Self::Q8_0(_) => ("q8_0_mul_mm_sg", 0),
            Self::Q4_1(_) => ("q4_1_mul_mm_sg", 0),
        }
    }

    /// Rows of `cols` as the GEMM reads them, rows of `padded` with a
    /// zero tail: f32, half, or bf16 bits. Where the tile is half, a BF16
    /// weight past its largest finite value is refused.
    fn packed(&self, cols: usize, padded: usize) -> Result<Vec<u8>, MetalError> {
        let rows = self.len() / cols;
        let row = |r: usize| r * cols..(r + 1) * cols;
        let mut out = Vec::with_capacity(rows * padded * self.gemm().1);
        let pad = |out: &mut Vec<u8>, width: usize| {
            out.resize(out.len() + (padded - cols) * width, 0);
        };
        for r in 0..rows {
            match self {
                Self::F32(w) => {
                    out.extend(w[row(r)].iter().flat_map(|v| v.to_le_bytes()));
                    pad(&mut out, 4);
                }
                Self::PatchKernel(w) => {
                    let keep = if crate::tensor_mm::has_tensor() {
                        !0x1fff
                    } else {
                        !0
                    };
                    let cut = |v: &f32| (v.to_bits() & keep).to_le_bytes();
                    out.extend(w[row(r)].iter().flat_map(cut));
                    pad(&mut out, 4);
                }
                Self::F16(w) => {
                    out.extend(w[row(r)].iter().flat_map(|v| v.to_le_bytes()));
                    pad(&mut out, 2);
                }
                Self::Bf16(w) => {
                    let half_tile = !crate::tensor_mm::has_bfloat();
                    for v in &w[row(r)] {
                        if half_tile && v.abs() > HALF_MAX {
                            return Err(MetalError::Unsupported(
                                "a BF16 weight past half's range on a device without bfloat",
                            ));
                        }
                        out.extend(((v.to_bits() >> 16) as u16).to_le_bytes());
                    }
                    pad(&mut out, 2);
                }
                Self::Q8_0(_) | Self::Q4_1(_) => unreachable!("a quantized row is whole blocks"),
            }
        }
        Ok(out)
    }
}

/// Which normalisation [`VisionSession::norm`] runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionNorm {
    /// `ggml_norm`.
    Layer,
    /// `ggml_rms_norm`.
    Rms,
}

/// The vision rotation of one image's tokens, uploaded once and read by
/// every block ([`VisionSession::rope_table`]).
pub struct VisionRopeTable {
    pos: Retained<ProtocolObject<dyn MTLBuffer>>,
    band_stream: Retained<ProtocolObject<dyn MTLBuffer>>,
    divisors: Retained<ProtocolObject<dyn MTLBuffer>>,
    layout: VisionRopeLayout,
    n_tokens: usize,
    d_head: usize,
}

/// The vision ropes' frequency base (`ggml_rope_multi` with
/// `GGML_ROPE_TYPE_VISION`, and Pixtral's `build_rope_2d`: base 10000).
const VISION_ROPE_BASE: f32 = 10000.0;

/// Which 2D rotation a vision tower applies. Each turns bands `0..d/4`
/// by the patch row and bands `d/4..d/2` by the column.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VisionRopeLayout {
    /// Qwen-VL's vision M-RoPE: band `i` turns the pair `(i, i + d/2)`
    /// at `pos / 10000^(4 (i mod d/4) / d)`, each section's exponent
    /// restarting at 0 (`ggml_mrope_cache_init` with `is_vision`).
    Mrope,
    /// Pixtral's 2D RoPE (`build_rope_2d` with `interleave_freq`): band
    /// `i` turns the pair `(2i, 2i + 1)`, the row's bands at the even
    /// exponents `4i / d` and the column's at the odd `(4 (i - d/4) + 2)
    /// / d`.
    TwoD,
    /// Muse Glimmer's (`build_rope_2d` without `interleave_freq`): the
    /// pairs of [`Self::TwoD`], both halves at the even exponents.
    TwoDSame,
}

impl VisionRopeLayout {
    fn kernel(self) -> MetalRopeLayout {
        match self {
            Self::Mrope => MetalRopeLayout::Neox,
            Self::TwoD | Self::TwoDSame => MetalRopeLayout::Norm,
        }
    }

    /// Band `i`'s exponent numerator: the band turns at `pos /
    /// 10000^(e / d)`.
    fn exponent(self, i: usize, d_head: usize) -> usize {
        let quarter = d_head / 4;
        match self {
            Self::Mrope | Self::TwoDSame => 4 * (i % quarter),
            Self::TwoD => 4 * (i % quarter) + if i < quarter { 0 } else { 2 },
        }
    }
}

/// The per-band divisors that turn the rope kernel's angle into the
/// layout's: the kernel turns band `i` of `d/2` at `pos / 10000^(2i/d)`,
/// and the layout wants `pos / 10000^(e_i / d)`
/// ([`VisionRopeLayout::exponent`]). The divisor is the ratio of the
/// two, `10000^((e_i - 2i) / d)`, computed in f64.
pub fn vision_rope_divisors(d_head: usize, layout: VisionRopeLayout) -> Vec<f32> {
    (0..d_head / 2)
        .map(|i| {
            let e = (layout.exponent(i, d_head) as f64 - 2.0 * i as f64) / d_head as f64;
            f64::from(VISION_ROPE_BASE).powf(e) as f32
        })
        .collect()
}

/// A command buffer the vision ops encode into, committed when the host
/// reads a result ([`Self::read`]). One serial compute encoder: each
/// dispatch sees the writes of the one before it.
pub struct VisionSession {
    shared: Arc<SharedMetal>,
    pending: Option<(CommandBuffer, ComputeEncoder)>,
}

type CommandBuffer = Retained<ProtocolObject<dyn MTLCommandBuffer>>;
type ComputeEncoder = Retained<ProtocolObject<dyn MTLComputeCommandEncoder>>;
type Device = Retained<ProtocolObject<dyn MTLDevice>>;

impl VisionSession {
    pub fn new() -> Result<Self, MetalError> {
        Ok(Self {
            shared: shared_metal()?,
            pending: None,
        })
    }

    fn device(&self) -> &Device {
        &self.shared.device
    }

    fn encoder(&mut self) -> Result<(ComputeEncoder, Device), MetalError> {
        if self.pending.is_none() {
            let cmd = self
                .shared
                .queue
                .commandBuffer()
                .ok_or(MetalError::CommandFailed)?;
            let enc = cmd
                .computeCommandEncoder()
                .ok_or(MetalError::CommandFailed)?;
            self.pending = Some((cmd, enc));
        }
        let (_, enc) = self.pending.as_ref().expect("just set");
        Ok((enc.clone(), self.shared.device.clone()))
    }

    /// Commits what is encoded and waits for it.
    fn flush(&mut self) {
        if let Some((cmd, enc)) = self.pending.take() {
            enc.endEncoding();
            cmd.commit();
            wait_counted(&cmd);
        }
    }

    fn alloc(&self, n: usize) -> Result<VisionBuf, MetalError> {
        Ok(VisionBuf {
            buf: alloc_f32_buffer(self.device(), n.max(1))?,
            len: n,
        })
    }

    pub fn upload(&mut self, data: &[f32]) -> Result<VisionBuf, MetalError> {
        let buf = if data.is_empty() {
            alloc_f32_buffer(self.device(), 1)?
        } else {
            upload_f32(self.device(), data)?
        };
        Ok(VisionBuf {
            buf,
            len: data.len(),
        })
    }

    /// `x` on the host, after everything encoded so far has run.
    pub fn read(&mut self, x: &VisionBuf) -> Result<Vec<f32>, MetalError> {
        self.flush();
        Ok(crate::host_copy::read::<f32>(&x.buf, x.len))
    }

    /// `w x` for `n` rows of `x` (each `cols` wide): `n` rows of `rows`,
    /// then `bias` added to each. ggml-metal's `kernel_mul_mm` staging
    /// for every weight type: both sides rounded to the tile's type, half
    /// but for BF16, and f32 accumulation.
    ///
    /// - F32: `kernel_mul_mm_f32_f32`. F16: `kernel_mul_mm_f16_f32`, the
    ///   half rows resident as the file holds them.
    /// - Q8_0: `kernel_mul_mm_q8_0_f32` (`q8_0_mul_mm_sg`), each weight
    ///   `half(q * d)`. The activation is NOT quantized to Q8_0, as it
    ///   is on the CPU: ggml-metal's GEMM never does. Q4_1 likewise
    ///   (`kernel_mul_mm_q4_1_f32`), each weight `half(q * d + m)`.
    /// - BF16: `kernel_mul_mm_bf16_f32` stages both sides as bfloat.
    pub fn matmul(
        &mut self,
        w: VisionWeight<'_>,
        rows: usize,
        cols: usize,
        bias: Option<&[f32]>,
        x: &VisionBuf,
        n: usize,
    ) -> Result<VisionBuf, MetalError> {
        assert_eq!(w.len(), rows * cols, "vision matmul: weight shape");
        assert_eq!(
            x.len,
            n * cols,
            "vision matmul: input is not n rows of cols"
        );
        if let Some(b) = bias {
            assert_eq!(b.len(), rows, "vision matmul: bias width");
        }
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
            VisionWeight::F32(_) | VisionWeight::F16(_) if padded == cols => (
                resident_weight_buffer(&device, w.bytes())?,
                padded * elem,
                K_BLOCK * elem,
            ),
            _ => (
                resident_packed_weight_buffer(&device, w.bytes(), || w.packed(cols, padded))?,
                padded * elem,
                K_BLOCK * elem,
            ),
        };
        let bf16 = matches!(w, VisionWeight::Bf16(_));
        let x_rows = self.gemm_rows(x, n, cols, padded, !bf16)?;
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
        let encode = if bf16 {
            encode_gemm_tiles
        } else {
            encode_mul_mm_sg_f16
        };
        encode(&enc, &device, &launch, &resident, &x_rows, &out.buf, n)?;
        if let Some(b) = bias {
            let b_buf = upload_f32(&device, b)?;
            encode_vec_add_rows(&enc, &device, &out.buf, &b_buf, rows as u32, n as u32)?;
        }
        Ok(out)
    }

    /// `x`'s `n` rows of `cols` as rows of `padded`, the tail zero, in half
    /// or in f32.
    fn gemm_rows(
        &mut self,
        x: &VisionBuf,
        n: usize,
        cols: usize,
        padded: usize,
        half: bool,
    ) -> Result<Retained<ProtocolObject<dyn MTLBuffer>>, MetalError> {
        let out = self
            .device()
            .newBufferWithLength_options(
                n * padded * if half { 2 } else { 4 },
                MTLResourceOptions::StorageModeShared,
            )
            .ok_or(MetalError::BufferAllocFailed)?;
        let (enc, device) = self.encoder()?;
        let kernel = if half {
            "vision_rows_to_f16"
        } else {
            "vision_rows_to_f32"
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

    /// `acc += x`, element by element.
    pub fn add(&mut self, acc: &VisionBuf, x: &VisionBuf) -> Result<(), MetalError> {
        assert_eq!(acc.len, x.len, "vision add: lengths");
        if acc.len == 0 {
            return Ok(());
        }
        let (enc, device) = self.encoder()?;
        encode_vec_add(&enc, &device, &acc.buf, &x.buf, acc.len as u32)
    }

    /// `x[r] += bias` for every row of `bias.len()`.
    pub fn add_rows(&mut self, x: &VisionBuf, bias: &[f32]) -> Result<(), MetalError> {
        assert!(
            !bias.is_empty() && x.len.is_multiple_of(bias.len()),
            "vision add_rows: rows"
        );
        let (enc, device) = self.encoder()?;
        let b_buf = upload_f32(&device, bias)?;
        let rows = (x.len / bias.len()) as u32;
        encode_vec_add_rows(&enc, &device, &x.buf, &b_buf, bias.len() as u32, rows)
    }

    /// `x[r] *= scale` for every row of `scale.len()`.
    pub fn mul_rows(&mut self, x: &VisionBuf, scale: &[f32]) -> Result<(), MetalError> {
        assert!(
            !scale.is_empty() && x.len.is_multiple_of(scale.len()),
            "vision mul_rows: rows"
        );
        self.in_place("vision_mul_rows_f32", x, Some(scale))
    }

    /// `build_norm`: rows of `width` normalised, times `w`, plus `b`.
    pub fn norm(
        &mut self,
        kind: VisionNorm,
        x: &VisionBuf,
        width: usize,
        eps: f32,
        w: Option<&[f32]>,
        b: Option<&[f32]>,
    ) -> Result<VisionBuf, MetalError> {
        assert!(
            width > 0 && x.len.is_multiple_of(width),
            "vision norm: rows of width"
        );
        let rows = x.len / width;
        let out = self.alloc(x.len)?;
        if rows == 0 {
            return Ok(out);
        }
        let (enc, device) = self.encoder()?;
        match kind {
            VisionNorm::Rms => {
                let ones;
                let weight = match w {
                    Some(w) => w,
                    None => {
                        ones = vec![1f32; width];
                        &ones
                    }
                };
                let w_buf = upload_f32(&device, weight)?;
                encode_rms_norm_batch(
                    &enc,
                    &device,
                    &x.buf,
                    &w_buf,
                    &out.buf,
                    width as u32,
                    rows as u32,
                    eps,
                )?;
                if let Some(b) = b {
                    let b_buf = upload_f32(&device, b)?;
                    encode_vec_add_rows(
                        &enc,
                        &device,
                        &out.buf,
                        &b_buf,
                        width as u32,
                        rows as u32,
                    )?;
                }
            }
            VisionNorm::Layer => {
                let w_buf = w.map(|w| upload_f32(&device, w)).transpose()?;
                let b_buf = b.map(|b| upload_f32(&device, b)).transpose()?;
                encode_layer_norm_rows(
                    &enc,
                    &device,
                    &x.buf,
                    &out.buf,
                    w_buf.as_deref(),
                    b_buf.as_deref(),
                    width,
                    rows,
                    eps,
                )?;
            }
        }
        Ok(out)
    }

    /// The kernel `name` over every element of `x`, in place, with the
    /// vector each row takes when it reads one.
    fn in_place(
        &mut self,
        name: &'static str,
        x: &VisionBuf,
        row: Option<&[f32]>,
    ) -> Result<(), MetalError> {
        if x.len == 0 {
            return Ok(());
        }
        let (enc, device) = self.encoder()?;
        let pipe = ensure_pipeline(&device, VISION_KERNEL_SRC, name)?;
        let row_buf = row.map(|r| upload_f32(&device, r)).transpose()?;
        enc.setComputePipelineState(&pipe.0);
        // SAFETY: as in `rows_to_f16`; the kernels that read buffers 2
        // and 3 are called with `row`, whose length is the width bound
        // beside it.
        unsafe {
            enc.setBuffer_offset_atIndex(Some(&x.buf), 0, 0);
            let mut n_u = x.len as u32;
            enc.setBytes_length_atIndex(
                NonNull::new(&mut n_u as *mut u32 as *mut _).unwrap(),
                4,
                1,
            );
            if let (Some(buf), Some(r)) = (&row_buf, row) {
                enc.setBuffer_offset_atIndex(Some(buf), 0, 2);
                let mut width = r.len() as u32;
                enc.setBytes_length_atIndex(
                    NonNull::new(&mut width as *mut u32 as *mut _).unwrap(),
                    4,
                    3,
                );
            }
        }
        dispatch_counted(
            &enc,
            MTLSize {
                width: x.len.div_ceil(256),
                height: 1,
                depth: 1,
            },
            MTLSize {
                width: 256,
                height: 1,
                depth: 1,
            },
        );
        Ok(())
    }

    /// `ggml_gelu`, in place.
    pub fn gelu(&mut self, x: &VisionBuf) -> Result<(), MetalError> {
        self.in_place("vision_gelu_f32", x, None)
    }

    /// `ggml_gelu_erf`, in place.
    pub fn gelu_erf(&mut self, x: &VisionBuf) -> Result<(), MetalError> {
        self.in_place("vision_gelu_erf_f32", x, None)
    }

    /// `ggml_gelu_quick`, in place.
    pub fn gelu_quick(&mut self, x: &VisionBuf) -> Result<(), MetalError> {
        self.in_place("vision_gelu_quick_f32", x, None)
    }

    /// `ggml_swiglu_split(gate, up)`: `silu(gate) * up`.
    pub fn swiglu(&mut self, gate: &VisionBuf, up: &VisionBuf) -> Result<VisionBuf, MetalError> {
        assert_eq!(gate.len, up.len, "vision swiglu: lengths");
        let out = self.alloc(up.len)?;
        if up.len == 0 {
            return Ok(out);
        }
        let (enc, device) = self.encoder()?;
        encode_silu_mul(&enc, &device, &gate.buf, &up.buf, &out.buf, up.len as u32)?;
        Ok(out)
    }

    /// The vision rope table for tokens at patch `(row, column)`
    /// positions, heads of `d_head`: the row turns bands `0..d/4`, the
    /// column bands `d/4..d/2`, at the exponents and on the pairs
    /// `layout` says ([`vision_rope_divisors`]).
    pub fn rope_table(
        &mut self,
        positions: &[(usize, usize)],
        d_head: usize,
        layout: VisionRopeLayout,
    ) -> Result<VisionRopeTable, MetalError> {
        assert!(
            d_head >= 4 && d_head.is_multiple_of(4),
            "vision rope: a head of four sections"
        );
        let to_u32 = |v: usize| u32::try_from(v).map_err(|_| MetalError::CommandFailed);
        let mut pos = Vec::with_capacity(positions.len() * 4);
        for &(y, x) in positions {
            pos.extend([0, to_u32(y)?, to_u32(x)?, 0]);
        }
        let quarter = d_head / 4;
        let bands: Vec<u32> = (0..d_head / 2)
            .map(|i| if i < quarter { 1 } else { 2 })
            .collect();
        let device = self.device().clone();
        Ok(VisionRopeTable {
            pos: upload_u32(&device, &pos)?,
            band_stream: upload_u32(&device, &bands)?,
            divisors: upload_f32(&device, &vision_rope_divisors(d_head, layout))?,
            layout,
            n_tokens: positions.len(),
            d_head,
        })
    }

    /// Rotates `x` (`[token, head, d_head]`) in place by `table`.
    pub fn rope(
        &mut self,
        x: &VisionBuf,
        n_head: usize,
        table: &VisionRopeTable,
    ) -> Result<(), MetalError> {
        assert_eq!(
            x.len,
            table.n_tokens * n_head * table.d_head,
            "vision rope: shape"
        );
        if x.len == 0 {
            return Ok(());
        }
        let (enc, device) = self.encoder()?;
        encode_rope_batch(
            &enc,
            &device,
            MetalRope::new(table.layout.kernel()),
            &x.buf,
            n_head as u32,
            table.d_head as u32,
            VISION_ROPE_BASE,
            EncodedPositions::Streams {
                pos: &table.pos,
                band_stream: &table.band_stream,
            },
            table.n_tokens as u32,
            Some(&table.divisors),
        )
    }

    /// `softmax(Q K^T / sqrt(d_head)) V` for `visible.len()` queries of
    /// `n_head` heads, K and V cast to f16 first (`build_attn`), query
    /// `t` seeing keys `[visible[t].0, visible[t].1)` of the `k` and `v`
    /// rows, as many as there are queries or not.
    pub fn attention(
        &mut self,
        q: &VisionBuf,
        k: &VisionBuf,
        v: &VisionBuf,
        (n_head, d_head): (usize, usize),
        visible: &[(u32, u32)],
    ) -> Result<VisionBuf, MetalError> {
        let n = visible.len();
        let width = n * n_head * d_head;
        let kv_width = k.len;
        let n_kv = kv_width / (n_head * d_head).max(1);
        assert!(
            q.len == width && kv_width == n_kv * n_head * d_head && v.len == kv_width,
            "vision attention: shapes"
        );
        assert!(
            visible
                .iter()
                .all(|&(lo, hi)| lo <= hi && hi as usize <= n_kv),
            "vision attention: a range past the keys"
        );
        let out = self.alloc(width)?;
        if n == 0 || n_kv == 0 {
            return Ok(out);
        }
        let device = self.device().clone();
        let half = |len: usize| {
            device
                .newBufferWithLength_options(len * 2, MTLResourceOptions::StorageModeShared)
                .ok_or(MetalError::BufferAllocFailed)
        };
        let (k_h, v_h) = (half(kv_width)?, half(kv_width)?);
        let flat: Vec<u32> = visible.iter().flat_map(|&(lo, hi)| [lo, hi]).collect();
        let ranges = upload_u32(&device, &flat)?;
        let (enc, device) = self.encoder()?;
        encode_f32_to_f16(&enc, &device, &k.buf, &k_h, kv_width as u32)?;
        encode_f32_to_f16(&enc, &device, &v.buf, &v_h, kv_width as u32)?;
        encode_gqa_prefill(
            &enc,
            &device,
            &q.buf,
            &k_h,
            &v_h,
            &out.buf,
            n_head as u32,
            n_head as u32,
            d_head as u32,
            n as u32,
            0,
            crate::attn::Score::per_head_width(None),
            AttnMask {
                sinks: None,
                window: 0,
                visible: Some(&ranges),
                blocks: None,
                more: None,
            },
            PrefillAttnKernel::Auto,
            false,
        )?;
        Ok(out)
    }
}

impl Drop for VisionSession {
    /// Nothing encoded is left half-built: a dropped session still runs
    /// what it encoded, so no buffer is freed under a live dispatch.
    fn drop(&mut self) {
        self.flush();
    }
}

#[cfg(test)]
mod tests;
