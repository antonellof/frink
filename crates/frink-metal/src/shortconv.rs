//! LFM2's short convolution as a device op, so a conv layer can sit in
//! the dense decode stack (`crate::decode_dense`) beside the attention
//! layers instead of sending every token's whole model to the host.
//!
//! The op is `frink_models::shortconv` (`lfm-base.cpp:9-112`): `bcx =
//! in_proj(x)` split in three, `bx = b * x`, a causal depthwise conv of
//! width `l_cache` over the previous `l_cache - 1` inputs and `bx`, and
//! `y = c * conv`, which `out_proj` then projects. The two projections
//! are the stack's own matvecs; this file is the middle.
//!
//! # Where the window lives
//!
//! The HOST stays the authority for the conv history: it is the layer's
//! `KvCache`, which every prefix, rollback and paging path already
//! knows how to carry. Each token the caller copies the last
//! `l_cache - 1` inputs into [`ConvWindows`], the stack appends `bx` as
//! the window's last row, and after the wait the caller pushes that row
//! to the host cache. Two rows of `n_embd` floats each way per conv
//! layer, against a device mirror that every one of those paths would
//! have had to keep in step.

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLResourceOptions,
    MTLSize,
};

use crate::decode_dense::ShortConvMixer;
use crate::gpu::{
    encode_matvec, ensure_pipeline, resident_f32_shared, resident_weight_buffer, MetalError,
};
use crate::mem_ranges::MemRanges;

pub const SHORTCONV_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

// `rows` tokens of the short convolution, one thread per (row, channel).
//
// `hist` is `[l-1][n]`, the inputs before the first row, oldest first.
// `bcx` is `in_proj`'s output `[rows][b | c | x]`, `taps` the kernel
// `[n][l]` with the newest input on tap l-1 (ops.cpp:9601-9603), `y` the
// gated output `[rows][n]`, and `bx_out` gets each row's `b * x`, the
// history the host keeps (`frink_models::shortconv`).
//
// A thread recomputes the `b * x` of the rows its window reaches back
// over instead of reading another thread's, so one dispatch has no
// ordering inside it; for one row with `bx_out` the window's last row
// this is the decode step.
kernel void shortconv_rows(
    device const float* hist [[buffer(0)]],
    device const float* taps [[buffer(1)]],
    device const float* bcx [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant uint4& dims [[buffer(4)]],
    device float* bx_out [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    const uint n = dims.x;
    const uint l = dims.y;
    const uint rows = dims.z;
    if (i >= n * rows) {
        return;
    }
    const uint r = i / n;
    const uint ch = i - r * n;
    device const float* t = taps + (size_t)ch * l;
    // A float accumulator over the window in order, the newest input
    // last, as the host and ggml_ssm_conv sum it. Window slot `j` is
    // input `r + j - (l - 1)`: a history row while that is negative.
    float acc = 0.0f;
    float bx = 0.0f;
    for (uint j = 0; j < l; ++j) {
        const int src = int(r + j) - int(l - 1u);
        float v;
        if (src < 0) {
            v = hist[(size_t)(int(l - 1u) + src) * n + ch];
        } else {
            device const float* row = bcx + (size_t)src * 3u * n;
            v = row[ch] * row[2u * n + ch];
        }
        acc += v * t[j];
        bx = v;
    }
    bx_out[(size_t)r * n + ch] = bx;
    y[(size_t)r * n + ch] = bcx[(size_t)r * 3u * n + n + ch] * acc;
}
"#;

/// The widest conv the kernel serves. Every LFM export is 3; the bound
/// only keeps a hostile `l_cache` from becoming a huge window buffer.
pub const MAX_L_CACHE: usize = 16;

/// Every conv layer's window for one token, in ONE shared buffer:
/// window `i` is `[l_cache][n]` floats at `i * l_cache * n`.
pub struct ConvWindows {
    buf: Retained<ProtocolObject<dyn MTLBuffer>>,
    n: usize,
    l_cache: usize,
    count: usize,
}

// SAFETY: one shared-mode MTLBuffer, read and written by the host only
// between launches (every launch that binds it waits before returning)
// and by the GPU only inside them; the same justification as
// `MetalKvBuffers`.
unsafe impl Send for ConvWindows {}
// SAFETY: as for `Send`.
unsafe impl Sync for ConvWindows {}

impl ConvWindows {
    /// `count` windows of `l_cache` rows of `n` floats, zeroed.
    pub fn new(count: usize, n: usize, l_cache: usize) -> Result<Self, MetalError> {
        if count == 0 || n == 0 || !(2..=MAX_L_CACHE).contains(&l_cache) {
            return Err(MetalError::Unsupported("short conv window shape"));
        }
        let shared = crate::gpu::shared_metal()?;
        let floats = count * l_cache * n;
        let buf = shared
            .device
            .newBufferWithLength_options(floats * 4, MTLResourceOptions::StorageModeShared)
            .ok_or(MetalError::BufferAllocFailed)?;
        let mut w = Self {
            buf,
            n,
            l_cache,
            count,
        };
        w.all_mut().fill(0.0);
        Ok(w)
    }

    /// Whether this holds `count` windows of this shape.
    pub fn fits(&self, count: usize, n: usize, l_cache: usize) -> bool {
        (self.count, self.n, self.l_cache) == (count, n, l_cache)
    }

    fn all(&self) -> &[f32] {
        // SAFETY: shared storage of exactly `count * l_cache * n` floats
        // this value owns. The GPU touches it only inside a launch, and
        // every launch that binds it waits before returning, so no
        // command buffer is writing it while the host reads.
        unsafe {
            std::slice::from_raw_parts(
                self.buf.contents().as_ptr() as *const f32,
                self.count * self.l_cache * self.n,
            )
        }
    }

    fn all_mut(&mut self) -> &mut [f32] {
        // SAFETY: as `all`, and `&mut self` makes this the only view.
        unsafe {
            std::slice::from_raw_parts_mut(
                self.buf.contents().as_ptr() as *mut f32,
                self.count * self.l_cache * self.n,
            )
        }
    }

    /// Window `i`'s history rows, `[l_cache - 1][n]`, oldest first, for
    /// the host to fill before a launch.
    pub fn history_mut(&mut self, i: usize) -> &mut [f32] {
        assert!(i < self.count);
        let (n, l) = (self.n, self.l_cache);
        &mut self.all_mut()[i * l * n..(i * l + l - 1) * n]
    }

    /// Window `i`'s newest row, the `bx` the last launch appended.
    pub fn newest(&self, i: usize) -> &[f32] {
        assert!(i < self.count);
        let (n, l) = (self.n, self.l_cache);
        &self.all()[(i * l + l - 1) * n..(i + 1) * l * n]
    }

    pub(crate) fn buffer(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.buf
    }

    pub(crate) fn offset_bytes(&self, i: usize) -> usize {
        assert!(i < self.count);
        i * self.l_cache * self.n * 4
    }

    pub fn n(&self) -> usize {
        self.n
    }

    pub fn l_cache(&self) -> usize {
        self.l_cache
    }
}

/// Where [`encode_shortconv_mixer`] works: room for `3 n`, `n` and `n` floats.
pub(crate) struct ConvMixerBufs<'b> {
    pub x: &'b ProtocolObject<dyn MTLBuffer>,
    pub bcx: &'b ProtocolObject<dyn MTLBuffer>,
    pub y: &'b ProtocolObject<dyn MTLBuffer>,
    pub out: &'b ProtocolObject<dyn MTLBuffer>,
}

impl ShortConvMixer<'_> {
    /// Whether the widths agree for a stream of `hidden` channels.
    pub(crate) fn fits(&self, hidden: usize) -> bool {
        let (n, l) = (self.windows.n, self.windows.l_cache);
        n == hidden
            && self.in_proj.rows == 3 * n
            && self.out_proj.rows == n
            && self.taps.len() == n * l
    }
}

/// One token through the whole block (`lfm-base.cpp:26-110`): `bcx =
/// in_proj(x)`, the conv and its gate, `out_proj`.
pub(crate) fn encode_shortconv_mixer(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    mrs: &mut MemRanges,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    c: &ShortConvMixer<'_>,
    b: &ConvMixerBufs<'_>,
) -> Result<(), MetalError> {
    let in_w = resident_weight_buffer(device, c.in_proj.weights)?;
    let out_w = resident_weight_buffer(device, c.out_proj.weights)?;
    let taps = resident_f32_shared(device, c.taps)?;
    let win = c.windows.buffer();
    mrs.begin_op(encoder, &[b.x], &[b.bcx]);
    encode_matvec(encoder, device, &c.in_proj, &in_w, b.x, b.bcx)?;
    mrs.end_op(&[b.x], &[b.bcx]);
    mrs.begin_op(encoder, &[b.bcx, win], &[b.y, win]);
    encode_shortconv_step(
        encoder,
        device,
        c.windows,
        c.window,
        &taps.buffer,
        b.bcx,
        b.y,
    )?;
    mrs.end_op(&[b.bcx, win], &[b.y, win]);
    mrs.begin_op(encoder, &[b.y], &[b.out]);
    encode_matvec(encoder, device, &c.out_proj, &out_w, b.y, b.out)?;
    mrs.end_op(&[b.y], &[b.out]);
    Ok(())
}

/// `y = c * conv(window, b * x)` for one token, appending `b * x` to
/// window `i`. `taps` is the resident `[n][l_cache]` kernel.
#[allow(clippy::too_many_arguments)]
fn encode_shortconv_step(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    windows: &ConvWindows,
    i: usize,
    taps: &ProtocolObject<dyn MTLBuffer>,
    bcx: &ProtocolObject<dyn MTLBuffer>,
    y: &ProtocolObject<dyn MTLBuffer>,
) -> Result<(), MetalError> {
    let (n, l) = (windows.n, windows.l_cache);
    let at = windows.offset_bytes(i);
    encode_shortconv_rows(
        encoder,
        device,
        ConvRowsIo {
            hist: (windows.buffer(), at),
            bx_out: (windows.buffer(), at + (l - 1) * n * 4),
            taps,
            bcx,
            y,
            n,
            l_cache: l,
            rows: 1,
        },
    )
}

/// Where [`encode_shortconv_rows`] reads and writes: buffers with byte
/// offsets for the history and the `b * x` rows it appends.
pub(crate) struct ConvRowsIo<'b> {
    pub hist: (&'b ProtocolObject<dyn MTLBuffer>, usize),
    pub bx_out: (&'b ProtocolObject<dyn MTLBuffer>, usize),
    pub taps: &'b ProtocolObject<dyn MTLBuffer>,
    pub bcx: &'b ProtocolObject<dyn MTLBuffer>,
    pub y: &'b ProtocolObject<dyn MTLBuffer>,
    pub n: usize,
    pub l_cache: usize,
    pub rows: usize,
}

/// `rows` tokens of the conv in one dispatch: a decode token's window
/// ([`encode_shortconv_step`]) and a prompt batch (`crate::ssm_prefill`)
/// are this with different operands.
pub(crate) fn encode_shortconv_rows(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    io: ConvRowsIo<'_>,
) -> Result<(), MetalError> {
    if io.l_cache < 2 || io.l_cache > MAX_L_CACHE || io.rows == 0 || io.n == 0 {
        return Err(MetalError::Unsupported("short conv shape"));
    }
    let pipe = ensure_pipeline(device, SHORTCONV_KERNEL_SRC, "shortconv_rows")?;
    encoder.setComputePipelineState(&pipe.0);
    // SAFETY: every buffer outlives the encoder's command buffer (the
    // caller waits on it before any of them is dropped), and `dims` is
    // copied into the command stream by `setBytes`.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(io.hist.0), io.hist.1, 0);
        encoder.setBuffer_offset_atIndex(Some(io.taps), 0, 1);
        encoder.setBuffer_offset_atIndex(Some(io.bcx), 0, 2);
        encoder.setBuffer_offset_atIndex(Some(io.y), 0, 3);
        let mut dims: [u32; 4] = [io.n as u32, io.l_cache as u32, io.rows as u32, 0];
        encoder.setBytes_length_atIndex(NonNull::new(dims.as_mut_ptr() as *mut _).unwrap(), 16, 4);
        encoder.setBuffer_offset_atIndex(Some(io.bx_out.0), io.bx_out.1, 5);
    }
    let total = io.n * io.rows;
    let tg = pipe.0.maxTotalThreadsPerThreadgroup().clamp(1, 256);
    crate::dispatch::dispatch_counted(
        encoder,
        MTLSize {
            width: total.div_ceil(tg),
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: tg,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

    /// The host's arithmetic (`frink_models::shortconv::ShortConv::
    /// forward_rows` between its projections), spelled out: the scalar
    /// twin the kernel is checked against.
    fn host_step(history: &[f32], taps: &[f32], bcx: &[f32], n: usize, l: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; n];
        for ch in 0..n {
            let bx = bcx[ch] * bcx[2 * n + ch];
            let t = &taps[ch * l..(ch + 1) * l];
            let mut acc = 0.0f32;
            for i in 0..l - 1 {
                acc += history[i * n + ch] * t[i];
            }
            acc += bx * t[l - 1];
            y[ch] = bcx[n + ch] * acc;
        }
        y
    }

    /// One step against the host twin, on the second of two windows so
    /// the offset is exercised, with a history that is not zero and taps
    /// that are not symmetric (an off-by-one in the window or the tap
    /// order changes the answer).
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn one_step_matches_the_host_and_appends_bx() {
        let (n, l) = (300usize, 3usize);
        let val = |i: usize, s: f32| ((i * 37 % 101) as f32 / 50.0 - 1.0) * s;
        let taps: Vec<f32> = (0..n * l).map(|i| val(i, 0.7) + (i % l) as f32).collect();
        let bcx: Vec<f32> = (0..3 * n).map(|i| val(i + 11, 1.3)).collect();
        let history: Vec<f32> = (0..(l - 1) * n).map(|i| val(i + 5, 2.0)).collect();
        let mut windows = ConvWindows::new(2, n, l).expect("windows");
        windows.history_mut(1).copy_from_slice(&history);

        let shared = crate::gpu::shared_metal().expect("metal");
        let device = &shared.device;
        // Fresh buffers, not the resident cache: that is keyed on the
        // slice's address, which a later test's vector can reuse.
        let upload = |v: &[f32]| {
            let b = device
                .newBufferWithLength_options(v.len() * 4, MTLResourceOptions::StorageModeShared)
                .expect("buffer");
            // SAFETY: shared storage of exactly `v.len()` floats, not yet
            // bound to any command buffer.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    v.as_ptr(),
                    b.contents().as_ptr() as *mut f32,
                    v.len(),
                )
            };
            b
        };
        let (taps_b, bcx_b) = (upload(&taps), upload(&bcx));
        let y_b = device
            .newBufferWithLength_options(n * 4, MTLResourceOptions::StorageModeShared)
            .expect("y");
        let cmd = shared.queue.commandBuffer().expect("cb");
        let enc = cmd.computeCommandEncoder().expect("enc");
        encode_shortconv_step(&enc, device, &windows, 1, &taps_b, &bcx_b, &y_b).expect("encode");
        enc.endEncoding();
        cmd.commit();
        crate::dispatch::wait_counted(&cmd);
        // SAFETY: shared storage of `n` floats written by the waited
        // command buffer.
        let got = unsafe { std::slice::from_raw_parts(y_b.contents().as_ptr() as *const f32, n) };
        let want = host_step(&history, &taps, &bcx, n, l);
        for (ch, (g, w)) in got.iter().zip(&want).enumerate() {
            assert!(
                (g - w).abs() <= 1e-5 * w.abs().max(1.0),
                "channel {ch}: {g} vs {w}"
            );
        }
        let bx: Vec<f32> = (0..n).map(|c| bcx[c] * bcx[2 * n + c]).collect();
        assert_eq!(windows.newest(1), &bx[..], "bx is the window's last row");
        assert!(
            windows.newest(0).iter().all(|&v| v == 0.0),
            "the other window is untouched"
        );
    }
}
