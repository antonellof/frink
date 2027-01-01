//! The greedy sampler's argmax on the device.
//!
//! The host's (`frink_models::sampling::argmax`) keeps the first maximum,
//! never chooses a NaN, and answers 0 when logit 0 is one, because no
//! comparison with it holds. The kernel answers the same, on integer keys
//! made from the bits: Metal's fast math leaves a float comparison with a
//! NaN undefined.
//!
//! The host never sees these scores, so the kernel also says whether they
//! are ones to choose from: a flag for a row that holds a NaN or +infinity,
//! or nothing finite (#1205, `frink_models::sampling::usable_row` for the
//! rows the host has). The id stays a valid one, because the next step's
//! embedding gather may already be reading it.

use crate::attn::alloc_u32_buffer;
use crate::dispatch::dispatch_counted;
use crate::gpu::{ensure_pipeline, MetalError};
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLDevice, MTLSize};
use std::ptr::NonNull;

/// What [`encode_argmax`] writes: an id a row, then a flag a row. The flags
/// are behind the ids so that a gather reads the ids as they lie.
pub(crate) struct Choices(Retained<ProtocolObject<dyn MTLBuffer>>);

impl Choices {
    pub(crate) fn alloc(
        device: &Retained<ProtocolObject<dyn MTLDevice>>,
        rows: usize,
    ) -> Result<Self, MetalError> {
        Ok(Choices(alloc_u32_buffer(device, 2 * rows)?))
    }

    pub(crate) fn buffer(&self) -> &Retained<ProtocolObject<dyn MTLBuffer>> {
        &self.0
    }

    /// The choices of a dispatch over `rows` rows, once its command buffer
    /// has completed. `None` for a row with no scores to choose from.
    pub(crate) fn read(&self, rows: usize) -> Vec<Option<u32>> {
        let all = crate::host_copy::read::<u32>(&self.0, 2 * rows);
        let (ids, unusable) = all.split_at(rows);
        let one = |(&id, &bad): (&u32, &u32)| (bad == 0).then_some(id);
        ids.iter().zip(unusable).map(one).collect()
    }

    /// The one row of a token's decode, as the sampler takes a token chosen
    /// for it: the id alone, or a NaN, which it refuses by name.
    pub(crate) fn read_folded(&self) -> Vec<f32> {
        vec![self.read(1)[0].map_or(f32::NAN, |id| id as f32)]
    }
}

/// One threadgroup a row. Each thread scans a strided slice, then a
/// tree-reduce keeps the lowest index of equal keys. A single thread over
/// the vocabulary (~128k) was measured to erase the gain from keeping
/// lm_head on the GPU.
const ARGMAX_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant uint KEY_PLUS_INF = 0xff800000u;
constant uint KEY_MINUS_INF = 0x00800000u;

// Orders as the floats do: 0 for a NaN, one key for both zeros.
static inline uint argmax_key(uint bits) {
    uint mag = bits & 0x7fffffffu;
    if (mag > 0x7f800000u) return 0u;
    return (bits >> 31) != 0u ? 0x80000000u - mag : 0x80000000u + mag;
}

kernel void argmax_rows(
    device const uint* logits [[buffer(0)]],
    device uint* out_idx [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    uint rows [[threadgroups_per_grid]],
    threadgroup uint* sh_k [[threadgroup(0)]],
    threadgroup uint* sh_i [[threadgroup(1)]],
    threadgroup uint* sh_nan [[threadgroup(2)]]
) {
    device const uint* x = logits + (size_t)row * n;
    uint bk = 0u;
    uint bi = 0u;
    uint nans = 0u;
    for (uint i = tid; i < n; i += tg) {
        uint k = argmax_key(x[i]);
        nans |= uint(k == 0u);
        if (k > bk) {
            bk = k;
            bi = i;
        }
    }
    sh_k[tid] = bk;
    sh_i[tid] = bi;
    sh_nan[tid] = nans;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            uint k2 = sh_k[tid + stride];
            uint i2 = sh_i[tid + stride];
            uint k1 = sh_k[tid];
            uint i1 = sh_i[tid];
            if (k2 > k1 || (k2 == k1 && i2 < i1)) {
                sh_k[tid] = k2;
                sh_i[tid] = i2;
            }
            sh_nan[tid] |= sh_nan[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        out_idx[row] = argmax_key(x[0]) == 0u ? 0u : sh_i[0];
        // The largest key says both: +infinity is above every other score,
        // and nothing finite leaves -infinity.
        bool usable = sh_nan[0] == 0u && sh_k[0] < KEY_PLUS_INF && sh_k[0] > KEY_MINUS_INF;
        out_idx[rows + row] = usable ? 0u : 1u;
    }
}
"#;

/// Encode the argmax of each of `rows` rows of `n` f32 values in `x` into
/// `choices`.
pub(crate) fn encode_argmax(
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    x: &ProtocolObject<dyn MTLBuffer>,
    choices: &Choices,
    n: usize,
    rows: usize,
) -> Result<(), MetalError> {
    assert!(n > 0 && x.length() >= rows * n * 4 && choices.0.length() >= rows * 8);
    let pipe = ensure_pipeline(device, ARGMAX_KERNEL_SRC, "argmax_rows")?;
    encoder.setComputePipelineState(&pipe.0);
    // Power-of-two TG; 1024 covers vocab with ~128 iters/thread on Llama-3.
    let tg = 1024usize;
    // SAFETY: arguments bound as `crate::host_copy` says; the kernel reads
    // `rows * n` values and writes `2 * rows`, asserted above.
    unsafe {
        encoder.setBuffer_offset_atIndex(Some(x), 0, 0);
        encoder.setBuffer_offset_atIndex(Some(&choices.0), 0, 1);
        let mut n_u = n as u32;
        encoder.setBytes_length_atIndex(
            NonNull::new(&mut n_u as *mut u32 as *mut _).unwrap(),
            4,
            2,
        );
        encoder.setThreadgroupMemoryLength_atIndex(tg * 4, 0);
        encoder.setThreadgroupMemoryLength_atIndex(tg * 4, 1);
        encoder.setThreadgroupMemoryLength_atIndex(tg * 4, 2);
    }
    dispatch_counted(
        encoder,
        MTLSize {
            width: rows,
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
    use crate::gpu::shared_metal;
    use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder, MTLCommandQueue};

    /// `frink_models::sampling::argmax`, which this crate is below.
    fn host(row: &[f32]) -> u32 {
        let mut best = 0;
        for (i, v) in row.iter().enumerate() {
            if *v > row[best] {
                best = i;
            }
        }
        best as u32
    }

    /// Every row in one dispatch, against the host's rule.
    ///
    /// Sabotage: keep the later index of equal keys; red. Do not look at
    /// logit 0; red. Drop the row's offset; red. Leave the flag at 0, or
    /// leave `sh_nan` out of the reduce; red.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn every_row_is_the_hosts_greedy_choice() {
        const N: usize = 3000;
        let plain: Vec<f32> = (0..N).map(|i| (i as f32 * 0.13).sin()).collect();
        let with = |at: &[(usize, f32)]| {
            let mut row = plain.clone();
            for &(i, v) in at {
                row[i] = v;
            }
            row
        };
        let filled = |v: f32, at: &[(usize, f32)]| {
            let mut row = vec![v; N];
            for &(i, v) in at {
                row[i] = v;
            }
            row
        };
        let (nan, inf) = (f32::NAN, f32::INFINITY);
        let tiny = f32::from_bits(1);
        let rows = [
            with(&[(7, 100.0)]),
            with(&[(2, 50.0), (9, 50.0)]),
            // Ties between threads and within one thread's slice.
            with(&[(2047, 50.0), (1023, 50.0), (2999, 50.0)]),
            with(&[(1030, 50.0), (6, 50.0)]),
            with(&[(0, nan), (40, 9.0)]),
            with(&[(5, nan), (1500, -nan), (40, 9.0)]),
            with(&[(2999, inf), (3, nan)]),
            filled(-inf, &[]),
            filled(-inf, &[(2998, -3.0e38)]),
            filled(-0.0, &[(1700, 0.0)]),
            filled(-1.0, &[(1700, -0.0), (1800, 0.0)]),
            filled(0.0, &[(1234, tiny)]),
            filled(-1.0, &[(77, -tiny), (78, -tiny)]),
            filled(nan, &[]),
            with(&[(2998, inf)]),
        ];
        let want: Vec<u32> = rows.iter().map(|r| host(r)).collect();
        assert!(want.contains(&1023) && want.contains(&1234), "{want:?}");
        let usable = |r: &[f32]| {
            r.iter().any(|v| v.is_finite()) && !r.iter().any(|v| v.is_nan() || *v == inf)
        };
        let unusable: Vec<u32> = rows.iter().map(|r| u32::from(!usable(r))).collect();
        assert_eq!(unusable, [0, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 0, 0, 1, 1]);

        let shared = shared_metal().expect("metal");
        let device = &shared.device;
        let x = crate::attn::upload_f32(device, &rows.concat()).unwrap();
        let out = Choices(crate::attn::upload_f32(device, &vec![-1.0; 2 * rows.len()]).unwrap());
        let cmd = shared.queue.commandBuffer().unwrap();
        let enc = cmd.computeCommandEncoder().unwrap();
        encode_argmax(&enc, device, &x, &out, N, rows.len()).unwrap();
        enc.endEncoding();
        cmd.commit();
        crate::dispatch::wait_counted(&cmd);
        let got = crate::host_copy::read::<u32>(&out.0, 2 * rows.len());
        assert_eq!(got, [want.clone(), unusable.clone()].concat());
        let read = out.read(rows.len());
        for (row, got) in read.into_iter().enumerate() {
            assert_eq!(got, (unusable[row] == 0).then_some(want[row]), "row {row}");
        }
    }
}
