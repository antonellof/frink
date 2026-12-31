//! Attention over the residual (`frink_models::mla_dsa::residual`): what a
//! block reads is a mix of the residual's stored states and the one that
//! runs, weighed token by token.

use std::sync::Arc;

use objc2_metal::{MTLComputeCommandEncoder, MTLComputePipelineState};

use crate::bind::{bind, f, row_threads, size, u, At, Dev, Enc};
use crate::dispatch::dispatch_counted;
use crate::gpu::{ensure_pipeline, MetalError};

/// The most states one mix reads, the running one too.
pub(super) const MAX_STATES: usize = 64;

/// The scores, `[n_embd]` each, on the normed states.
pub struct ResidualMetal<'a> {
    /// `attn_res.block_size`: a layer whose index it divides stores the
    /// residual it reads.
    pub block: usize,
    /// Before the attention and before the feed-forward, layer by layer.
    pub scores: Vec<[&'a Arc<[f32]>; 2]>,
    /// Before the output's norm.
    pub output: &'a Arc<[f32]>,
}

impl ResidualMetal<'_> {
    /// The states `n_layer` layers store.
    pub(super) fn states(&self, n_layer: usize) -> usize {
        n_layer.div_ceil(self.block)
    }

    pub(super) fn fits(&self, d: usize, n_layer: usize) -> bool {
        self.block > 0
            && self.scores.len() == n_layer
            && self.scores.iter().flatten().all(|s| s.len() == d)
            && self.output.len() == d
            && self.states(n_layer) < MAX_STATES
    }
}

const RESIDUAL_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

#define MAX_STATES 64

// The sum over a threadgroup of what each of its threads holds.
static inline float over_group(
    float v, threadgroup float* part, uint lane, uint sg, uint n_sg
) {
    v = simd_sum(v);
    if (lane == 0u) part[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = 0.0f;
    for (uint i = 0u; i < n_sg; ++i) t += part[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

// One token a threadgroup. State `s` of `count` is row `token` of
// `stored[s]`, `[n][d]`, and the last one is `now`'s. Each is scored by
// `sum(rms_norm(state) * score)`, and the states as they are, not normed,
// are summed under the softmax of the scores.
kernel void residual_mix(
    device const float* stored [[buffer(0)]],
    device const float* now [[buffer(1)]],
    device const float* score [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& d [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    constant uint& first [[buffer(6)]],
    constant uint& count [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]
) {
    threadgroup float part[256];
    float p[MAX_STATES];
    const size_t at = (size_t)(first + row) * d;
    float top = -INFINITY;
    for (uint s = 0u; s < count; ++s) {
        device const float* x = s + 1u < count ? stored + (size_t)s * n * d + at : now + at;
        float squares = 0.0f;
        for (uint i = tid; i < d; i += threads) squares += x[i] * x[i];
        squares = over_group(squares, part, lane, sg, n_sg);
        const float scale = 1.0f / sqrt(squares / float(d) + eps);
        float sum = 0.0f;
        for (uint i = tid; i < d; i += threads) sum += (x[i] * scale) * score[i];
        p[s] = over_group(sum, part, lane, sg, n_sg);
        top = max(top, p[s]);
    }
    float all = 0.0f;
    for (uint s = 0u; s < count; ++s) {
        p[s] = exp(p[s] - top);
        all += p[s];
    }
    for (uint i = tid; i < d; i += threads) {
        float mixed = 0.0f;
        for (uint s = 0u; s + 1u < count; ++s) {
            mixed += stored[(size_t)s * n * d + at + i] * (p[s] / all);
        }
        out[(size_t)row * d + i] = mixed + now[at + i] * (p[count - 1u] / all);
    }
}
"#;

/// A batch's states as a mix reads them.
#[derive(Clone, Copy)]
pub(super) struct States<'a> {
    /// `[held][n][d]`.
    pub(super) stored: At<'a>,
    pub(super) held: usize,
    /// `[n][d]`: the residual that runs.
    pub(super) now: At<'a>,
    pub(super) n: usize,
}

/// What the `rows` tokens from `first` on read of `states`, into `out`,
/// `[rows][d]`.
pub(super) fn encode_mix(
    enc: &Enc,
    dev: &Dev,
    states: States<'_>,
    (score, d): (At<'_>, usize),
    out: At<'_>,
    (first, rows): (usize, usize),
    eps: f32,
) -> Result<(), MetalError> {
    let States {
        stored,
        held,
        now,
        n,
    } = states;
    if held >= MAX_STATES {
        return Err(MetalError::Unsupported("more states than a mix reads"));
    }
    let pipe = ensure_pipeline(dev, RESIDUAL_KERNEL_SRC, "residual_mix")?;
    enc.setComputePipelineState(&pipe.0);
    let consts = [u(d), u(n), u(first), u(held + 1), f(eps)];
    bind(enc, &[stored, now, score, out], &consts);
    let threads = row_threads(d).min(pipe.0.maxTotalThreadsPerThreadgroup());
    dispatch_counted(enc, size(rows, 1), size(threads, 1));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::bind::testing::{buf, close, noise, read, run};

    /// Against the host's rule, from a token that is not the first, over a
    /// width that is no multiple of a simdgroup's; the scale of a state does
    /// not weigh it and does reach the sum.
    #[test]
    #[ignore = "needs a real Metal GPU"]
    fn a_mix_is_the_hosts() {
        let (d, n, held, first) = (40, 5, 3, 2);
        let mut stored = noise(held * n * d, 3, 2.0);
        stored[..n * d].iter_mut().for_each(|x| *x *= 50.0);
        let (now, score) = (noise(n * d, 5, 1.0), noise(d, 7, 0.2));
        let eps = 1e-5;
        let mut want = Vec::new();
        for t in first..n {
            let old = (0..held).map(|s| &stored[(s * n + t) * d..][..d]);
            let states: Vec<&[f32]> = old.chain([&now[t * d..][..d]]).collect();
            let scored = states.iter().map(|x| {
                let mean = x.iter().map(|v| v * v).sum::<f32>() / d as f32;
                let scale = 1.0 / (mean + eps).sqrt();
                x.iter()
                    .zip(&score)
                    .map(|(x, s)| x * scale * s)
                    .sum::<f32>()
            });
            let p: Vec<f32> = scored.map(f32::exp).collect();
            let all: f32 = p.iter().sum();
            want.extend((0..d).map(|i| {
                let parts = states.iter().zip(&p).map(|(x, p)| x[i] * p / all);
                parts.sum::<f32>()
            }));
        }
        let mut got = None;
        run(|enc, dev| {
            let (stored, now) = (buf(dev, &stored), buf(dev, &now));
            let (score, out) = (buf(dev, &score), buf(dev, &vec![9.0; want.len()]));
            let states = States {
                stored: At::of(&stored),
                held,
                now: At::of(&now),
                n,
            };
            let score = (At::of(&score), d);
            encode_mix(
                enc,
                dev,
                states,
                score,
                At::of(&out),
                (first, n - first),
                eps,
            )
            .unwrap();
            got = Some(out);
        });
        close(&read(&got.unwrap(), want.len()), &want, 1e-4, "mix");
    }
}
