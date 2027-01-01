//! Engram on the device: what a hashed n-gram table holds for a batch,
//! added to the residual streams before a layer reads them. `build_engram`
//! of `hy-v4-flash.cpp:508-563`; the host's is `frink_models::engram`.
//!
//! The table stays on disk, so the host hashes the tokens and reads the
//! rows, as llama.cpp does, and uploads them with a flag a token. The rest
//! is in the batch's one command buffer: the rows normed, `engram_kv`, and
//! one kernel for the norms, the gate and the sum.
//!
//! DeepSeek-V4.1 has the same memory without the bias, the norms of the rows
//! and of the value, and the channels' own gates. That is a second form of
//! [`EngramSite`], to come with a device run of that model.

use std::sync::Arc;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState};

use crate::bind::{bind, f, row_threads, size, u, At, Dev, Enc};
use crate::dispatch::dispatch_counted;
use crate::gdn_prefill::{cols_of, encode_gemm};
use crate::gpu::{ensure_pipeline, resident_f32_shared, MetalError, MulMmSgLaunch};
use crate::norm::encode_rms_norm_streams;
use crate::scratch_pool::Scratch;

/// One Engram layer's weights.
pub struct EngramSite<'a> {
    pub layer: usize,
    /// `engram_kv`: the rows to a key for each stream, then a value.
    pub kv: MulMmSgLaunch<'a>,
    /// `engram_lookup_norm`, `[column][width]`.
    pub lookup_norm: &'a Arc<[f32]>,
    /// `engram_kv_b`, `[streams + 1][n_embd]`.
    pub bias: &'a Arc<[f32]>,
    /// `engram_gate`, `[streams][n_embd]`.
    pub gate: &'a Arc<[f32]>,
    /// `engram_pre_gamma`, `[n_embd]`.
    pub gamma: &'a Arc<[f32]>,
    /// `engram_hc_scale`, `[streams][n_embd]`.
    pub scale: &'a Arc<[f32]>,
}

pub struct EngramMetal<'a> {
    /// Values of one row of the table.
    pub width: usize,
    /// Of every norm here.
    pub eps: f32,
    pub sites: Vec<EngramSite<'a>>,
}

/// What the table holds for a batch.
#[derive(Clone, Copy)]
pub struct EngramRows<'a> {
    /// A site each, `[n][columns * width]`.
    pub rows: &'a [Vec<f32>],
    /// A token without an id in the hashed vocabulary takes nothing.
    pub dead: &'a [bool],
}

/// A batch's.
mod slot {
    /// 1 for a token that takes what was found, 0 for a dead one.
    pub const LIVE: usize = 0;
    pub const NORMED: usize = 1;
    /// `[n][streams + 1][n_embd]`.
    pub const KV: usize = 2;
    /// The first site's rows; the others' follow.
    pub const ROWS: usize = 3;
}

impl EngramMetal<'_> {
    /// Whether the widths agree, for `n_layer` layers of `count` streams of
    /// `d` values.
    pub(crate) fn fits(&self, n_layer: usize, count: usize, d: usize) -> bool {
        self.width > 0
            && self.sites.iter().all(|s| {
                s.layer < n_layer
                    && s.kv.rows == (count + 1) * d
                    && cols_of(&s.kv) == s.lookup_norm.len()
                    && s.lookup_norm.len().is_multiple_of(self.width)
                    && s.bias.len() == (count + 1) * d
                    && s.gate.len() == count * d
                    && s.gamma.len() == d
                    && s.scale.len() == count * d
            })
    }

    /// A batch's own buffers, `found` in them. They go back to the pool
    /// with the run, which has then waited for its command buffer or not
    /// committed it.
    pub(crate) fn begin(&self, dev: &Dev, found: EngramRows<'_>) -> Result<Scratch, MetalError> {
        let n = found.dead.len();
        if found.rows.len() != self.sites.len() {
            return Err(MetalError::Unsupported("n-gram rows of another model"));
        }
        let most = |of: fn(&EngramSite) -> usize| self.sites.iter().map(of).max().unwrap_or(0);
        let mut lens = vec![
            n,
            n * most(|s| s.lookup_norm.len()),
            n * most(|s| s.kv.rows),
        ];
        lens.extend(self.sites.iter().map(|s| n * s.lookup_norm.len()));
        let sc = Scratch::take(dev, &lens).ok_or(MetalError::BufferAllocFailed)?;
        let live = found.dead.iter().map(|&dead| f32::from(!dead));
        let live: Vec<f32> = live.collect();
        sc.write(slot::LIVE, &live)
            .ok_or(MetalError::CommandFailed)?;
        for (i, rows) in found.rows.iter().enumerate() {
            // Of another length than the site's: refused.
            sc.write(slot::ROWS + i, rows)
                .ok_or(MetalError::CommandFailed)?;
        }
        Ok(sc)
    }

    /// What was found, added to `streams`, `[n][count][d]`, if layer `il` is
    /// an Engram layer.
    pub(crate) fn encode(
        &self,
        enc: &Enc,
        dev: &Dev,
        il: usize,
        sc: &Scratch,
        streams: &ProtocolObject<dyn MTLBuffer>,
        (n, count, d): (usize, usize, usize),
    ) -> Result<(), MetalError> {
        let Some(i) = self.sites.iter().position(|s| s.layer == il) else {
            return Ok(());
        };
        let site = &self.sites[i];
        let (found, normed) = (sc.buf(slot::ROWS + i), sc.buf(slot::NORMED));
        let columns = site.lookup_norm.len() / self.width;
        let norm = resident_f32_shared(dev, site.lookup_norm)?;
        encode_rms_norm_streams(
            enc,
            dev,
            found,
            &norm.buffer,
            columns,
            normed,
            self.width,
            n * columns,
            self.eps,
        )?;
        let kv = sc.buf(slot::KV);
        encode_gemm(enc, dev, &site.kv, normed, kv, n)?;
        let weights = [site.bias, site.gate, site.gamma, site.scale];
        let [bias, gate, gamma, scale] = weights.map(|w| resident_f32_shared(dev, w));
        let [bias, gate, gamma, scale] = [bias?, gate?, gamma?, scale?];
        let weights = [&bias, &gate, &gamma, &scale].map(|w| At::of(&w.buffer));
        let bufs = (At::of(kv), At::of(sc.buf(slot::LIVE)), At::of(streams));
        encode_add(enc, dev, bufs, weights, (n, count, d), self.eps)
    }
}

const ENGRAM_KERNEL_SRC: &str = concat!(
    r#"
#include <metal_stdlib>
using namespace metal;
"#,
    signed_root_gate_msl!(),
    r#"
// One threadgroup a (token, stream). The stream and its key are divided by
// their root mean squares and multiplied with the gate's weights; the sum
// makes the stream's gate. The token's value, normed too, is added to the
// stream by that gate and a channel's own.
kernel void engram_add(
    device const float* kv [[buffer(0)]],
    device const float* live [[buffer(1)]],
    device float* streams [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    device const float* weight [[buffer(4)]],
    device const float* gamma [[buffer(5)]],
    device const float* channel [[buffer(6)]],
    constant uint& count [[buffer(7)]],
    constant uint& d [[buffer(8)]],
    constant float& eps [[buffer(9)]],
    constant float& scale [[buffer(10)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]
) {
    const uint token = row / count;
    const uint s = row % count;
    if (live[token] == 0.0f) return;
    device float* x = streams + (size_t)row * d;
    device const float* made = kv + (size_t)token * (count + 1u) * d;
    device const float* key = made + (size_t)s * d;
    device const float* value = made + (size_t)count * d;
    device const float* key_b = bias + (size_t)s * d;
    device const float* value_b = bias + (size_t)count * d;
    weight += (size_t)s * d;
    channel += (size_t)s * d;

    threadgroup float3 squares[32];
    float3 sq = 0.0f;
    for (uint i = tid; i < d; i += tg) {
        const float3 v = float3(x[i], key[i] + key_b[i], value[i] + value_b[i]);
        sq += v * v;
    }
    sq = simd_sum(sq);
    if (lane == 0u) squares[sg] = sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sq = simd_sum(lane < n_sg ? squares[lane] : float3(0.0f));
    const float3 by = 1.0f / sqrt(sq / float(d) + eps);

    threadgroup float part[32];
    float dot = 0.0f;
    for (uint i = tid; i < d; i += tg) {
        dot += ((x[i] * by.x) * ((key[i] + key_b[i]) * by.y)) * weight[i];
    }
    dot = simd_sum(dot);
    if (lane == 0u) part[sg] = dot;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    dot = simd_sum(lane < n_sg ? part[lane] : 0.0f) * scale;
    const float g = signed_root_gate(dot, 1.0f);
    for (uint i = tid; i < d; i += tg) {
        x[i] += (((value[i] + value_b[i]) * by.z) * gamma[i]) * (g + channel[i]);
    }
}
"#
);

/// `engram_add` of `n` tokens' `(kv, live, streams)`, by the bias, the
/// gate's weights, the value's and the channels' gates.
fn encode_add(
    enc: &Enc,
    dev: &Dev,
    (kv, live, streams): (At<'_>, At<'_>, At<'_>),
    [bias, gate, gamma, scale]: [At<'_>; 4],
    (n, count, d): (usize, usize, usize),
    eps: f32,
) -> Result<(), MetalError> {
    let pipe = ensure_pipeline(dev, ENGRAM_KERNEL_SRC, "engram_add")?;
    enc.setComputePipelineState(&pipe.0);
    let root = 1.0 / (d as f32).sqrt();
    bind(
        enc,
        &[kv, live, streams, bias, gate, gamma, scale],
        &[u(count), u(d), f(eps), f(root)],
    );
    let threads = row_threads(d).min(pipe.0.maxTotalThreadsPerThreadgroup());
    dispatch_counted(enc, size(n * count, 1), size(threads, 1));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bind::testing::{buf, close, noise, read, run};

    fn normed(x: &[f32], eps: f32) -> Vec<f32> {
        let mean = x.iter().map(|x| x * x).sum::<f32>() / x.len() as f32;
        x.iter().map(|x| x / (mean + eps).sqrt()).collect()
    }

    /// `frink_models::engram::Site::add` restated, for widths of one
    /// simdgroup, less and more: a dead token's streams keep their bits, a
    /// match of 0 counts as positive, and a small row shows the epsilon.
    #[test]
    #[ignore = "needs Metal"]
    fn what_was_found_is_added_as_on_the_host() {
        let (n, eps) = (4, 0.01f32);
        for (count, d) in [(2, 20), (3, 32), (4, 96), (5, 100)] {
            let all = count * d;
            let mut x = noise(n * all, 1, 2.0);
            // Token 0's first stream matches nothing.
            x[..d].fill(0.0);
            x[all..][..d].iter_mut().for_each(|x| *x *= 0.02);
            let kv = noise(n * (all + d), 2, 1.0);
            let bias = noise(all + d, 3, 0.5);
            let weight = noise(all, 4, 1.5);
            let gamma = noise(d, 5, 1.0);
            let channel = noise(all, 6, 0.3);
            let live = [1.0, 1.0, 0.0, 1.0];
            let mut want = x.clone();
            for (row, x) in want.chunks_exact_mut(d).enumerate() {
                let (token, s) = (row / count, row % count);
                if live[token] == 0.0 {
                    continue;
                }
                let of = |i: usize| {
                    let made = &kv[token * (all + d) + i * d..][..d];
                    let with = made.iter().zip(&bias[i * d..]).map(|(x, b)| x + b);
                    normed(&with.collect::<Vec<f32>>(), eps)
                };
                let (query, key, value) = (normed(x, eps), of(s), of(count));
                let dot: f32 = (0..d)
                    .map(|i| query[i] * key[i] * weight[s * d + i])
                    .sum::<f32>()
                    / (d as f32).sqrt();
                let root = dot.abs().max(1e-6).sqrt();
                let root = if dot < 0.0 { -root } else { root };
                let g = 1.0 / (1.0 + (-root).exp());
                assert!(row != 0 || g > 0.5002, "positive at 0");
                for i in 0..d {
                    x[i] += value[i] * gamma[i] * (g + channel[s * d + i]);
                }
            }
            let mut got = Vec::new();
            run(|enc, dev| {
                let b = [&kv[..], &live, &x, &bias, &weight, &gamma, &channel];
                let b = b.map(|v| buf(dev, v));
                let [kv, live, x, bias, weight, gamma, channel] =
                    [0, 1, 2, 3, 4, 5, 6].map(|i: usize| At::of(&b[i]));
                let weights = [bias, weight, gamma, channel];
                encode_add(enc, dev, (kv, live, x), weights, (n, count, d), eps).unwrap();
                got = vec![b[2].clone()];
            });
            let got = read(&got[0], want.len());
            close(&got, &want, 3e-6, &format!("{count} streams of {d}"));
            assert_eq!(got[2 * all..3 * all], x[2 * all..3 * all], "a dead token");
        }
    }
}
