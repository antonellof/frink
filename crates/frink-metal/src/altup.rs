//! Four residual streams for the fused dense stacks (Gemma 3n's AltUp,
//! `src/models/gemma3n.cpp` at the pinned llama.cpp).
//!
//! A layer of such a model is a Gemma 4 layer over the first stream, with
//! steps around it that read and write all four. The two dense stacks
//! (`crate::decode_dense::launch_decode_dense_stack`,
//! `crate::attn::launch_prefill_dense_stack`) encode those steps from two
//! descriptions: [`AltupMetal`], the way into the streams and out of them,
//! and [`LayerAltupMetal`], what one layer has of its own. Each step is
//! written once, for a decode step's one row and for a prompt's batch: only
//! the products differ ([`Product`]).
//!
//! The host's twin is `frink_models::models::gemma3n`. Sums over a row are
//! taken as `kernel_sum_rows_f32_f32_4` takes them, and a product of 4-wide
//! rows as `kernel_mul_mv_f32_f32_short`, which ggml-metal runs at any batch:
//! its GEMM begins at 32 columns.

use std::sync::{Arc, Mutex, MutexGuard};

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLResourceOptions,
};

use crate::bind::{bind, elementwise, f, size, u, At, Dev, Enc};
use crate::copy_cols::encode_copy_cols;
use crate::dispatch::dispatch_counted;
use crate::gpu::{
    encode_matvec, encode_mul_mm_sg, ensure_pipeline, resident_f32_shared, resident_weight_buffer,
    MatvecLaunch, MetalError, MulMmSgLaunch, ResidentWeightBuffer,
};
use crate::mem_ranges::MemRanges;

type Buf = ProtocolObject<dyn MTLBuffer>;

/// Residual streams. The graph fixes it, and the kernels are written for it.
pub const STREAMS: usize = 4;

/// Whether the kernels take rows of `n`: `kernel_sum_rows_f32_f32_4` has
/// those of whole fours past its short rows (`N_SHORT_ROW_NCOLS`).
pub fn sums_by_fours(n: usize) -> bool {
    n > 8 && n.is_multiple_of(4)
}

/// A product as one of the two stacks encodes it, over f32 rows from the
/// start of a buffer.
pub(crate) trait Product {
    fn rows(&self) -> usize;
    fn cols(&self) -> usize;
    fn weights(&self) -> &[u8];
    fn encode(
        &self,
        enc: &Enc,
        device: &Dev,
        w: &ResidentWeightBuffer,
        x: &Buf,
        out: &Buf,
        batch: usize,
    ) -> Result<(), MetalError>;
}

impl Product for MatvecLaunch<'_> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn cols(&self) -> usize {
        self.row_bytes / self.block_bytes * self.block_elems
    }

    fn weights(&self) -> &[u8] {
        self.weights
    }

    fn encode(
        &self,
        enc: &Enc,
        device: &Dev,
        w: &ResidentWeightBuffer,
        x: &Buf,
        out: &Buf,
        batch: usize,
    ) -> Result<(), MetalError> {
        assert_eq!(batch, 1, "a decode step is one row");
        encode_matvec(enc, device, self, w, x, out)
    }
}

/// Through [`crate::few_row::mat_path`], product by product.
impl Product for MulMmSgLaunch<'_> {
    fn rows(&self) -> usize {
        self.rows
    }

    fn cols(&self) -> usize {
        MulMmSgLaunch::cols(self)
    }

    fn weights(&self) -> &[u8] {
        self.weights
    }

    fn encode(
        &self,
        enc: &Enc,
        device: &Dev,
        w: &ResidentWeightBuffer,
        x: &Buf,
        out: &Buf,
        batch: usize,
    ) -> Result<(), MetalError> {
        encode_mul_mm_sg(enc, device, self, w, x, out, batch)
    }
}

/// An f32 matrix of [`STREAMS`] columns, row after row.
#[derive(Clone, Copy)]
pub struct Coefs<'a> {
    weights: &'a [u8],
    rows: usize,
}

impl<'a> Coefs<'a> {
    /// `None` for a matrix that is not `rows` by [`STREAMS`].
    pub fn new(weights: &'a [f32], rows: usize) -> Option<Self> {
        // SAFETY: the same bytes, for as long, and any byte is a `u8`.
        let bytes = unsafe {
            std::slice::from_raw_parts(weights.as_ptr().cast::<u8>(), size_of_val(weights))
        };
        (weights.len() == rows * STREAMS).then_some(Self {
            weights: bytes,
            rows,
        })
    }
}

/// The way into the streams and out of them: a matrix for each stream after
/// the first.
pub struct AltupMetal<L> {
    pub enter: Vec<L>,
    pub leave: Vec<L>,
}

/// What a layer has beside Gemma 4's. Its fields are
/// `frink_models::models::gemma3n::LayerStreams`'.
pub struct LayerAltupMetal<'a, L> {
    pub router: L,
    pub router_norm: &'a Arc<[f32]>,
    /// `STREAMS * STREAMS` rows.
    pub predict: Coefs<'a>,
    /// `STREAMS` rows.
    pub correct: Coefs<'a>,
    pub correct_scale: &'a Arc<[f32]>,
    pub laurel_l: L,
    pub laurel_r: L,
    pub laurel_norm: &'a Arc<[f32]>,
    /// How many deviations above the mean the feed-forward gate opens.
    pub sparse: Option<f32>,
}

const ALTUP_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// `kernel_mul_mv_t_t_short`: `out[r][i] = w[i] . tanh(routed[r])`, for `rows`
// rows of `n` coefficients. The `tanh` is ggml's own step ahead of it.
kernel void altup_coefs(
    device const float* w [[buffer(0)]],
    device const float* routed [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= n * rows) return;
    const uint r = id / n;
    const uint i = id - r * n;
    float res = 0.0f;
    for (uint s = 0; s < 4; ++s) {
        const float t = precise::tanh(routed[r * 4 + s]);
        res += w[i * 4 + s] * t;
    }
    out[id] = res;
}

// Stream `s` of `predicted` is that of `streams` and a mix of all four, by
// row `s` of the token's coefficients. `plane` is a stream's rows by width.
kernel void altup_predict(
    device const float* streams [[buffer(0)]],
    device const float* coefs [[buffer(1)]],
    device float* predicted [[buffer(2)]],
    constant uint& d [[buffer(3)]],
    constant uint& plane [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= 4 * plane) return;
    const uint s = id / plane;
    const uint at = id - s * plane;
    device const float* c = coefs + (at / d) * 16 + s * 4;
    float res = 0.0f;
    for (uint i = 0; i < 4; ++i) {
        res += streams[i * plane + at] * c[i];
    }
    predicted[id] = res + streams[id];
}

// Each predicted stream and its share of what the layer changed of the first.
kernel void altup_correct(
    device const float* predicted [[buffer(0)]],
    device const float* active [[buffer(1)]],
    device const float* coefs [[buffer(2)]],
    device float* streams [[buffer(3)]],
    constant uint& d [[buffer(4)]],
    constant uint& plane [[buffer(5)]],
    uint id [[thread_position_in_grid]]
) {
    if (id >= 4 * plane) return;
    const uint s = id / plane;
    const uint at = id - s * plane;
    const float changed = active[at] - predicted[at];
    const float c = coefs[(at / d) * 4 + s] + 1.0f;
    streams[id] = changed * c + predicted[id];
}

// `out[r] = x[r] * w`, for rows of `d`.
kernel void altup_scale_rows(
    device const float* x [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& d [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    if (id < n) out[id] = x[id] * w[id % d];
}

// `x` to every stream but the first.
kernel void altup_add_to_rest(
    device float* streams [[buffer(0)]],
    device const float* x [[buffer(1)]],
    constant uint& plane [[buffer(2)]],
    uint id [[thread_position_in_grid]]
) {
    if (id < 3 * plane) streams[plane + id] += x[id % plane];
}

// `h = ((h + attended) + laurel) * by`.
kernel void altup_join(
    device float* h [[buffer(0)]],
    device const float* attended [[buffer(1)]],
    device const float* laurel [[buffer(2)]],
    constant float& by [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    uint id [[thread_position_in_grid]]
) {
    if (id < n) {
        const float sum = h[id] + attended[id];
        h[id] = (sum + laurel[id]) * by;
    }
}

// The end of `kernel_sum_rows_impl`: the sum of every thread's own.
static float row_sum(
    float4 own,
    threadgroup float4* shared,
    ushort sgitg,
    ushort tiisg
) {
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0) shared[tiisg] = 0.0f;
    own = simd_sum(own);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tiisg == 0) shared[sgitg] = own;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    own = simd_sum(shared[tiisg]);
    return own.x + own.y + own.z + own.w;
}

// `calc_magnitude` of each row.
kernel void altup_length(
    device const float4* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& d [[buffer(2)]],
    threadgroup float4* shared [[threadgroup(0)]],
    uint r [[threadgroup_position_in_grid]],
    ushort t [[thread_position_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort nth [[threads_per_threadgroup]]
) {
    device const float4* row = x + r * (d / 4);
    float4 own = 0.0f;
    for (uint i = t; i < d / 4; i += nth) own += row[i] * row[i];
    const float sum = row_sum(own, shared, sgitg, tiisg);
    if (t == 0) out[r] = sqrt(sum);
}

// Each row made `want[r]` long, in place.
kernel void altup_to_length(
    device float4* x [[buffer(0)]],
    device const float* want [[buffer(1)]],
    constant uint& d [[buffer(2)]],
    threadgroup float4* shared [[threadgroup(0)]],
    uint r [[threadgroup_position_in_grid]],
    ushort t [[thread_position_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort nth [[threads_per_threadgroup]]
) {
    device float4* row = x + r * (d / 4);
    float4 own = 0.0f;
    for (uint i = t; i < d / 4; i += nth) own += row[i] * row[i];
    const float length = sqrt(row_sum(own, shared, sgitg, tiisg));
    for (uint i = t; i < d / 4; i += nth) row[i] = row[i] * want[r] / length;
}

// `gaussian_topk`, in place: what each value is above `deviations` deviations
// over its row's mean, and zero below.
kernel void altup_sparsify(
    device float4* x [[buffer(0)]],
    constant uint& d [[buffer(1)]],
    constant float& deviations [[buffer(2)]],
    threadgroup float4* shared [[threadgroup(0)]],
    uint r [[threadgroup_position_in_grid]],
    ushort t [[thread_position_in_threadgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort nth [[threads_per_threadgroup]]
) {
    device float4* row = x + r * (d / 4);
    float4 own = 0.0f;
    for (uint i = t; i < d / 4; i += nth) own += row[i];
    const float mean = row_sum(own, shared, sgitg, tiisg) / d;
    own = 0.0f;
    for (uint i = t; i < d / 4; i += nth) {
        const float4 off = row[i] - mean;
        own += off * off;
    }
    const float squares = row_sum(own, shared, sgitg, tiisg);
    const float deviation = sqrt(squares * (1.0f / float(d - 1)));
    const float cutoff = mean + deviation * deviations;
    for (uint i = t; i < d / 4; i += nth) row[i] = fmax(0.0f, row[i] - cutoff);
}
"#;

/// One thread per element of `n`.
fn each(
    enc: &Enc,
    device: &Dev,
    name: &'static str,
    bufs: &[At<'_>],
    consts: &[[u8; 4]],
    n: usize,
) -> Result<(), MetalError> {
    let pipe = ensure_pipeline(device, ALTUP_KERNEL_SRC, name)?;
    enc.setComputePipelineState(&pipe.0);
    bind(enc, bufs, consts);
    elementwise(enc, n);
    Ok(())
}

/// One threadgroup per row of `d`, with the threads `ggml_metal_op_sum_rows`
/// gives a row of fours: simdgroups doubled up to the row, and no more
/// threads than fours.
fn each_row(
    enc: &Enc,
    device: &Dev,
    name: &'static str,
    bufs: &[At<'_>],
    consts: &[[u8; 4]],
    d: usize,
    rows: usize,
) -> Result<(), MetalError> {
    assert!(sums_by_fours(d), "a row of {d}");
    let pipe = ensure_pipeline(device, ALTUP_KERNEL_SRC, name)?;
    enc.setComputePipelineState(&pipe.0);
    bind(enc, bufs, consts);
    let (fours, most) = (d / 4, pipe.0.maxTotalThreadsPerThreadgroup());
    let mut threads = 32;
    while threads < fours && threads < most {
        threads *= 2;
    }
    // SAFETY: index 0 is the kernels' one threadgroup buffer: a `float4` for
    // each of the 32 lanes, and for each of at most 32 simdgroups.
    unsafe { enc.setThreadgroupMemoryLength_atIndex(32 * 16, 0) };
    dispatch_counted(enc, size(rows, 1), size(threads.min(most).min(fours), 1));
    Ok(())
}

/// The streams as a layer reads them and as it predicts them: one allocation
/// of `2 * STREAMS` planes of `rows * d` floats, for the length of one command
/// buffer.
pub(crate) struct AltupScratch {
    buf: Retained<Buf>,
}

// SAFETY: gated by `ALTUP_SCRATCH`; one encode at a time.
unsafe impl Send for AltupScratch {}

static ALTUP_SCRATCH: Mutex<Option<AltupScratch>> = Mutex::new(None);

/// Taken inside a stack's own scratch guard, after the per-layer inputs', and
/// held until the command buffer has been waited for.
pub(crate) struct AltupGuard(MutexGuard<'static, Option<AltupScratch>>);

impl AltupGuard {
    pub(crate) fn borrow(device: &Dev, d: usize, rows: usize) -> Result<Self, MetalError> {
        let bytes = 2 * STREAMS * rows * d * 4;
        let mut guard = ALTUP_SCRATCH.lock().unwrap_or_else(|p| p.into_inner());
        if (guard.as_ref()).is_none_or(|s| s.buf.length() < bytes) {
            let buf = device
                .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
                .ok_or(MetalError::BufferAllocFailed)?;
            *guard = Some(AltupScratch { buf });
        }
        Ok(Self(guard))
    }

    /// The planes for `rows` rows of `d`. Panics where they do not fit.
    pub(crate) fn planes(&self, d: usize, rows: usize) -> Planes<'_> {
        let buf = &*self.0.as_ref().expect("allocated in `borrow`").buf;
        assert!(2 * STREAMS * rows * d * 4 <= buf.length());
        Planes { buf, d, rows }
    }
}

/// The streams of a run, each `rows` rows of `d` one after the other as
/// ggml's `[n_embd, n_tokens, n_altup]`, then the predicted ones.
#[derive(Clone, Copy)]
pub(crate) struct Planes<'a> {
    buf: &'a Buf,
    d: usize,
    rows: usize,
}

/// Buffers a step may write over: f32, `hidden` ones of `rows * d` and `wide`
/// ones of `rows * max_gate`.
#[derive(Clone, Copy)]
pub(crate) struct Free<'a> {
    pub(crate) hidden: [&'a Buf; 2],
    pub(crate) wide: [&'a Buf; 2],
}

/// What every step encodes with.
pub(crate) struct Step<'a, 'm> {
    pub(crate) enc: &'a Enc,
    pub(crate) mrs: &'m mut MemRanges,
    pub(crate) device: &'a Dev,
    pub(crate) eps: f32,
}

impl Step<'_, '_> {
    /// Declares `f`'s reads and writes around it.
    fn op(
        &mut self,
        reads: &[&Buf],
        writes: &[&Buf],
        f: impl FnOnce(&Enc, &Dev) -> Result<(), MetalError>,
    ) -> Result<(), MetalError> {
        self.mrs.begin_op(self.enc, reads, writes);
        f(self.enc, self.device)?;
        self.mrs.end_op(reads, writes);
        Ok(())
    }

    fn product(
        &mut self,
        l: &impl Product,
        x: &Buf,
        out: &Buf,
        rows: usize,
    ) -> Result<(), MetalError> {
        for (buf, width) in [(x, l.cols()), (out, l.rows())] {
            assert!(rows * width * 4 <= buf.length(), "{rows} rows of {width}");
        }
        let w = resident_weight_buffer(self.device, l.weights())?;
        self.op(&[x], &[out], |enc, device| {
            l.encode(enc, device, &w, x, out, rows)
        })
    }

    fn norm(
        &mut self,
        x: At<'_>,
        weight: &Arc<[f32]>,
        out: &Buf,
        rows: usize,
    ) -> Result<(), MetalError> {
        let (w, eps, d) = (
            resident_f32_shared(self.device, weight)?,
            self.eps,
            weight.len() as u32,
        );
        self.op(&[x.buf], &[out], |enc, device| {
            let (x, out) = ((x.buf, x.off), (out, 0));
            crate::norm::encode_rms_norm_rows_at(
                enc,
                device,
                x,
                &w.buffer,
                out,
                d,
                rows as u32,
                eps,
            )
        })
    }
}

impl<'a> Planes<'a> {
    fn plane(&self) -> usize {
        self.d * self.rows
    }

    fn stream(&self, s: usize) -> At<'a> {
        At::row(self.buf, s, self.plane())
    }

    fn predicted(&self) -> At<'a> {
        self.stream(STREAMS)
    }

    fn copy(&self, s: &mut Step<'_, '_>, from: At<'_>, to: At<'_>) -> Result<(), MetalError> {
        let (d, rows) = (self.d, self.rows);
        s.op(&[from.buf], &[to.buf], |enc, device| {
            encode_copy_cols(enc, device, (from, d), (to, d), d, rows)
        })
    }

    /// `x` made as long as the rows whose lengths `want` has.
    fn fit_length(&self, s: &mut Step<'_, '_>, x: &Buf, want: &Buf) -> Result<(), MetalError> {
        s.op(&[x, want], &[x], |enc, device| {
            let bufs = [At::of(x), At::of(want)];
            let name = "altup_to_length";
            each_row(enc, device, name, &bufs, &[u(self.d)], self.d, self.rows)
        })
    }

    fn lengths(&self, s: &mut Step<'_, '_>, x: At<'_>, out: &Buf) -> Result<(), MetalError> {
        s.op(&[x.buf], &[out], |enc, device| {
            let bufs = [x, At::of(out)];
            let name = "altup_length";
            each_row(enc, device, name, &bufs, &[u(self.d)], self.d, self.rows)
        })
    }

    /// The streams of the embedded rows `h`: themselves, and three
    /// projections made as long as they are.
    pub(crate) fn open<L: Product>(
        &self,
        s: &mut Step<'_, '_>,
        ends: &AltupMetal<L>,
        h: &Buf,
        free: Free<'_>,
    ) -> Result<(), MetalError> {
        let ([x, _], [lengths, _]) = (free.hidden, free.wide);
        self.lengths(s, At::of(h), lengths)?;
        self.copy(s, At::of(h), self.stream(0))?;
        for (i, l) in ends.enter.iter().enumerate() {
            s.product(l, h, x, self.rows)?;
            self.fit_length(s, x, lengths)?;
            self.copy(s, At::of(x), self.stream(i + 1))?;
        }
        Ok(())
    }

    /// The mean of the streams to `h`, each but the first projected back and
    /// made as long as the first. Of every row: the graph takes the rows it
    /// reads only after this.
    pub(crate) fn close<L: Product>(
        &self,
        s: &mut Step<'_, '_>,
        ends: &AltupMetal<L>,
        h: &Buf,
        free: Free<'_>,
    ) -> Result<(), MetalError> {
        let ([x, back], [lengths, _]) = (free.hidden, free.wide);
        let n = self.plane() as u32;
        self.lengths(s, self.stream(0), lengths)?;
        self.copy(s, self.stream(0), At::of(h))?;
        for (i, l) in ends.leave.iter().enumerate() {
            self.copy(s, self.stream(i + 1), At::of(x))?;
            s.product(l, x, back, self.rows)?;
            self.fit_length(s, back, lengths)?;
            s.op(&[h, back], &[h], |enc, device| {
                crate::elem::encode_vec_add(enc, device, h, back, n)
            })?;
        }
        s.op(&[h], &[h], |enc, device| {
            crate::elem::encode_scale(enc, device, h, 1.0 / STREAMS as f32, n)
        })
    }

    /// The coefficients `m` gives the rows `x`, to the buffer returned:
    /// `altup_compute_router_modalities`, and the product after it.
    fn route<'f, L: Product>(
        &self,
        s: &mut Step<'_, '_>,
        l: &LayerAltupMetal<'_, L>,
        m: Coefs<'_>,
        x: At<'_>,
        free: Free<'f>,
    ) -> Result<&'f Buf, MetalError> {
        let ([normed, _], [routed, coefs]) = (free.hidden, free.wide);
        let n = self.plane() as u32;
        s.norm(x, l.router_norm, normed, self.rows)?;
        s.op(&[normed], &[normed], |enc, device| {
            crate::elem::encode_scale(enc, device, normed, 1.0 / self.d as f32, n)
        })?;
        s.product(&l.router, normed, routed, self.rows)?;
        let w = resident_weight_buffer(s.device, m.weights)?;
        assert!(self.rows * m.rows * 4 <= coefs.length());
        s.op(&[routed], &[coefs], |enc, device| {
            let w = At {
                buf: &w.buffer,
                off: w.weight_offset,
            };
            let bufs = [w, At::of(routed), At::of(coefs)];
            let consts = [u(m.rows), u(self.rows)];
            let n = m.rows * self.rows;
            each(enc, device, "altup_coefs", &bufs, &consts, n)
        })?;
        Ok(coefs)
    }

    /// `altup_predict`, and its first stream to `h` for the layer's body.
    pub(crate) fn predict<L: Product>(
        &self,
        s: &mut Step<'_, '_>,
        l: &LayerAltupMetal<'_, L>,
        h: &Buf,
        free: Free<'_>,
    ) -> Result<(), MetalError> {
        let coefs = self.route(s, l, l.predict, self.stream(0), free)?;
        s.op(&[self.buf, coefs], &[self.buf], |enc, device| {
            let bufs = [self.stream(0), At::of(coefs), self.predicted()];
            let (consts, n) = ([u(self.d), u(self.plane())], STREAMS * self.plane());
            each(enc, device, "altup_predict", &bufs, &consts, n)
        })?;
        self.copy(s, self.predicted(), At::of(h))
    }

    /// `laurel` of the normed rows `x`, its input in it, to `out`.
    pub(crate) fn laurel<L: Product>(
        &self,
        s: &mut Step<'_, '_>,
        l: &LayerAltupMetal<'_, L>,
        x: &Buf,
        low: &Buf,
        out: &Buf,
    ) -> Result<(), MetalError> {
        s.product(&l.laurel_l, x, low, self.rows)?;
        s.product(&l.laurel_r, low, out, self.rows)?;
        s.norm(At::of(out), l.laurel_norm, out, self.rows)?;
        s.op(&[out, x], &[out], |enc, device| {
            crate::elem::encode_vec_add(enc, device, out, x, self.plane() as u32)
        })
    }

    /// The attention and Laurel to the predicted stream, in `h`.
    pub(crate) fn join(
        &self,
        s: &mut Step<'_, '_>,
        h: &Buf,
        attended: &Buf,
        laurel: &Buf,
    ) -> Result<(), MetalError> {
        s.op(&[h, attended, laurel], &[h], |enc, device| {
            let bufs = [At::of(h), At::of(attended), At::of(laurel)];
            let consts = [f(1.0 / 2f32.sqrt()), u(self.plane())];
            each(enc, device, "altup_join", &bufs, &consts, self.plane())
        })
    }

    /// The gate of a sparse feed-forward, `width` wide, in place.
    pub(crate) fn sparsify(
        &self,
        s: &mut Step<'_, '_>,
        deviations: f32,
        gate: &Buf,
        width: usize,
    ) -> Result<(), MetalError> {
        s.op(&[gate], &[gate], |enc, device| {
            let (bufs, consts) = ([At::of(gate)], [u(width), f(deviations)]);
            let name = "altup_sparsify";
            each_row(enc, device, name, &bufs, &consts, width, self.rows)
        })
    }

    /// `altup_correct` by the layer's answer in `h`, and then to `h` the first
    /// stream as the per-layer gate reads it.
    pub(crate) fn correct<L: Product>(
        &self,
        s: &mut Step<'_, '_>,
        l: &LayerAltupMetal<'_, L>,
        h: &Buf,
        free: Free<'_>,
    ) -> Result<(), MetalError> {
        let coefs = self.route(s, l, l.correct, At::of(h), free)?;
        s.op(&[self.buf, h, coefs], &[self.buf], |enc, device| {
            let bufs = [self.predicted(), At::of(h), At::of(coefs), self.stream(0)];
            let (consts, n) = ([u(self.d), u(self.plane())], STREAMS * self.plane());
            each(enc, device, "altup_correct", &bufs, &consts, n)
        })?;
        let scale = resident_f32_shared(s.device, l.correct_scale)?;
        s.op(&[self.buf], &[h], |enc, device| {
            let bufs = [self.stream(0), At::of(&scale.buffer), At::of(h)];
            let (consts, n) = ([u(self.d), u(self.plane())], self.plane());
            each(enc, device, "altup_scale_rows", &bufs, &consts, n)
        })
    }

    /// `x` to every stream but the first: where the per-layer embedding goes.
    pub(crate) fn add_to_rest(
        &self,
        enc: &Enc,
        mrs: &mut MemRanges,
        device: &Dev,
        x: &Buf,
    ) -> Result<(), MetalError> {
        mrs.begin_op(enc, &[self.buf, x], &[self.buf]);
        let (bufs, n) = ([self.stream(0), At::of(x)], (STREAMS - 1) * self.plane());
        each(
            enc,
            device,
            "altup_add_to_rest",
            &bufs,
            &[u(self.plane())],
            n,
        )?;
        mrs.end_op(&[self.buf, x], &[self.buf]);
        Ok(())
    }
}

/// Panics on ends that do not fit streams of `d`.
pub(crate) fn check_ends(ends: &AltupMetal<impl Product>, d: usize) {
    assert!(sums_by_fours(d), "streams of {d}");
    for ends in [&ends.enter, &ends.leave] {
        assert_eq!(ends.len(), STREAMS - 1);
        assert!(ends.iter().all(|l| (l.rows(), l.cols()) == (d, d)));
    }
}

/// Panics on a layer whose shapes do not fit streams of `d` and a gate of
/// `ffn`.
pub(crate) fn check_layer(l: &LayerAltupMetal<'_, impl Product>, d: usize, ffn: usize) {
    assert_eq!((l.router.rows(), l.router.cols()), (STREAMS, d));
    assert_eq!(l.predict.rows, STREAMS * STREAMS);
    assert_eq!(l.correct.rows, STREAMS);
    assert_eq!(l.laurel_l.cols(), d);
    assert_eq!(l.laurel_r.cols(), l.laurel_l.rows());
    assert_eq!(l.laurel_r.rows(), d);
    for w in [l.router_norm, l.correct_scale, l.laurel_norm] {
        assert_eq!(w.len(), d);
    }
    assert!(l.sparse.is_none() || sums_by_fours(ffn), "a gate of {ffn}");
}

/// The narrowest `wide` buffer of [`Free`] a layer takes.
pub(crate) fn wide(l: &LayerAltupMetal<'_, impl Product>) -> usize {
    l.laurel_l.rows().max(STREAMS * STREAMS)
}

#[cfg(test)]
mod tests;
