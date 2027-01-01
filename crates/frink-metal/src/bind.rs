//! Binding a small kernel's arguments: buffers first, 4-byte constants
//! after them, and the dispatch shapes the model runs' own kernels take
//! (`crate::inkling`, `crate::qwen4exp`).

use std::ptr::NonNull;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLSize,
};

use crate::dispatch::dispatch_counted;

/// A buffer bound at a byte offset.
#[derive(Clone, Copy)]
pub(crate) struct At<'a> {
    pub(crate) buf: &'a ProtocolObject<dyn MTLBuffer>,
    pub(crate) off: usize,
}

impl<'a> At<'a> {
    pub(crate) fn of(buf: &'a ProtocolObject<dyn MTLBuffer>) -> Self {
        Self { buf, off: 0 }
    }

    /// Row `i` of `width` floats.
    pub(crate) fn row(buf: &'a ProtocolObject<dyn MTLBuffer>, i: usize, width: usize) -> Self {
        Self {
            buf,
            off: i * width * 4,
        }
    }
}

pub(crate) type Enc = ProtocolObject<dyn MTLComputeCommandEncoder>;
pub(crate) type Dev = Retained<ProtocolObject<dyn MTLDevice>>;

/// Binds `bufs` at indices `0..` and the `u32`/`f32` constants after.
pub(crate) fn bind(enc: &Enc, bufs: &[At<'_>], consts: &[[u8; 4]]) {
    // SAFETY: every bound buffer outlives the command buffer (the run
    // holds them until its wait), and `setBytes` copies each 4-byte
    // constant out of the live slice before returning.
    unsafe {
        for (i, b) in bufs.iter().enumerate() {
            enc.setBuffer_offset_atIndex(Some(b.buf), b.off, i);
        }
        for (j, c) in consts.iter().enumerate() {
            enc.setBytes_length_atIndex(
                NonNull::new(c.as_ptr() as *mut _).unwrap(),
                4,
                bufs.len() + j,
            );
        }
    }
}

pub(crate) fn u(v: usize) -> [u8; 4] {
    (v as u32).to_ne_bytes()
}

pub(crate) fn f(v: f32) -> [u8; 4] {
    v.to_ne_bytes()
}

pub(crate) fn size(w: usize, h: usize) -> MTLSize {
    MTLSize {
        width: w,
        height: h,
        depth: 1,
    }
}

/// One thread per element, 256 to a threadgroup.
pub(crate) fn elementwise(enc: &Enc, n: usize) {
    dispatch_counted(enc, size(n.div_ceil(256), 1), size(256, 1));
}

/// Threads for a row reduction of `width`: whole simdgroups, at most 1024.
pub(crate) fn row_threads(width: usize) -> usize {
    width.next_multiple_of(32).clamp(32, 1024)
}

/// One threadgroup per row of `d`, with the threads `ggml_metal_op_sum_rows`
/// gives a row: of `d / 4` fours where it has those, simdgroups doubled up to
/// the row, and no more threads than it has terms. `pipe` is the one set, and
/// `sum_across_msl!` has its threadgroup memory.
pub(crate) fn each_summed_row(
    enc: &Enc,
    pipe: &ProtocolObject<dyn MTLComputePipelineState>,
    d: usize,
    rows: usize,
) {
    let terms = if d.is_multiple_of(4) { d / 4 } else { d };
    let most = pipe.maxTotalThreadsPerThreadgroup();
    let mut threads = 32;
    while threads < terms && threads < most {
        threads *= 2;
    }
    // SAFETY: index 0 is the kernels' one threadgroup buffer: a `float4` for
    // each of the 32 lanes, and for each of at most 32 simdgroups.
    unsafe { enc.setThreadgroupMemoryLength_atIndex(32 * 16, 0) };
    dispatch_counted(enc, size(rows, 1), size(threads.min(most).min(terms), 1));
}

/// What the kernel tests of the model runs share.
#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use crate::gpu::shared_metal;
    use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

    pub(crate) type Buf = Retained<ProtocolObject<dyn MTLBuffer>>;

    pub(crate) fn buf(dev: &Dev, v: &[f32]) -> Buf {
        crate::attn::upload_f32(dev, v).expect("buffer")
    }

    pub(crate) fn read(b: &Buf, n: usize) -> Vec<f32> {
        crate::host_copy::read::<f32>(b, n)
    }

    /// Encodes `f` into one serial command buffer and waits for it.
    pub(crate) fn run(f: impl FnOnce(&Enc, &Dev)) {
        let shared = shared_metal().expect("metal");
        let cmd = shared.queue.commandBuffer().expect("cmd");
        let enc = cmd.computeCommandEncoder().expect("enc");
        f(&enc, &shared.device);
        enc.endEncoding();
        cmd.commit();
        crate::dispatch::wait_counted(&cmd);
    }

    /// A test's own kernel `name`: `groups` of 32 threads over `ins`, its
    /// `out` floats at the index after them and `consts` past that.
    pub(crate) fn launch(
        (src, name): (&'static str, &'static str),
        groups: usize,
        ins: &[&[f32]],
        out: usize,
        consts: &[[u8; 4]],
    ) -> Vec<f32> {
        let mut got: Option<Buf> = None;
        run(|enc, dev| {
            let mut bufs: Vec<Buf> = ins.iter().map(|x| buf(dev, x)).collect();
            bufs.push(buf(dev, &vec![9.0; out]));
            let pipeline = crate::gpu::ensure_pipeline(dev, src, name).expect("pipeline");
            enc.setComputePipelineState(&pipeline.0);
            let at: Vec<At<'_>> = bufs.iter().map(|b| At::of(b)).collect();
            bind(enc, &at, consts);
            dispatch_counted(enc, size(groups, 1), size(32, 1));
            got = bufs.pop();
        });
        read(&got.expect("ran"), out)
    }

    /// A deterministic pseudo-random vector in `[-scale, scale)`.
    pub(crate) fn noise(n: usize, seed: u32, scale: f32) -> Vec<f32> {
        let mut s = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        (0..n)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 17;
                s ^= s << 5;
                ((s as f32 / u32::MAX as f32) * 2.0 - 1.0) * scale
            })
            .collect()
    }

    /// Half an ulp of 1 in single precision: what one rounding may be off,
    /// relative to its result.
    pub(crate) const EPS: f64 = 0.5 * f32::EPSILON as f64;

    /// Each value within its own bound, both derived in `f64`.
    pub(crate) fn within(got: &[f32], want: &[(f64, f64)], what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (&g, &(w, off))) in got.iter().zip(want).enumerate() {
            let far = (f64::from(g) - w).abs();
            assert!(far <= off, "{what}[{i}]: gpu {g}, {w}, {far:e} of {off:e}");
        }
    }

    pub(crate) fn close(got: &[f32], want: &[f32], tol: f32, what: &str) {
        assert_eq!(got.len(), want.len(), "{what}: length");
        for (i, (g, w)) in got.iter().zip(want).enumerate() {
            assert!(
                (g - w).abs() <= tol * w.abs().max(1.0),
                "{what}[{i}]: gpu {g} vs host {w}"
            );
        }
    }
}
