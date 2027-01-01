//! The Qwen4 ops no other Metal kernel in this crate computes.
//!
//! Each names the `qwen4exp.cpp` lines it stands for (at the pin,
//! `447c7e64`). The host twin is `frink_models::models::qwen4exp`'s body,
//! restated as a scalar reference in `super::tests`.
//!
//! | kernel       | upstream                                                     |
//! |--------------|--------------------------------------------------------------|
//! | `q4x_low`    | `build_hc_mix`: the mean over the streams, `silu` of the low rank, the joined write weights apart |
//! | `q4x_reduce` | `build_hc_mix`: `mul(sigmoid(gate))`, the sum over the streams, `scale` |
//! | `q4x_write`  | `build_hc_combine`: `add(mul(cur, 2 * sigmoid(inject)))`      |
//! | `q4x_match`  | `build_ple`: key against query, the gate, and the gated value |
//! | `q4x_pool`   | `build_qsa_sel`: the mean of a block's raw keys               |
//!
//! The choice of the blocks is [`crate::block_index`]'s, GLM-5.3-Flash's
//! too.

use crate::bind::{bind, elementwise, f, row_threads, size, u, At, Dev, Enc};
pub(crate) use crate::block_index::{encode_select, encode_take, Blocks};
use crate::dispatch::dispatch_counted;
use crate::gpu::{ensure_pipeline, MetalError};
use objc2_metal::MTLComputeCommandEncoder;

pub(crate) const QWEN4EXP_KERNEL_SRC: &str = concat!(
    r#"
#include <metal_stdlib>
using namespace metal;
"#,
    signed_root_gate_msl!(),
    r#"

static inline float q4x_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// `[n][rank + rest]` into `silu(mean * low)` and `mean * rest`.
kernel void q4x_low(
    device const float* low [[buffer(0)]],
    device float* mid [[buffer(1)]],
    device float* inject [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& rank [[buffer(4)]],
    constant uint& rest [[buffer(5)]],
    constant float& mean [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    const uint cols = rank + rest;
    if (i >= n * cols) return;
    const uint t = i / cols;
    const uint c = i % cols;
    const float v = low[i] * mean;
    if (c < rank) {
        mid[t * rank + c] = v * q4x_sigmoid(v);
    } else {
        inject[t * rest + (c - rank)] = v;
    }
}

// `x` and `gate` are `[n][streams][d]`, `out` is `[n][d]`.
kernel void q4x_reduce(
    device const float* x [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& streams [[buffer(4)]],
    constant uint& d [[buffer(5)]],
    constant float& mean [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * d) return;
    const size_t token = (size_t)(i / d) * streams * d + i % d;
    float sum = 0.0f;
    for (uint s = 0u; s < streams; ++s) {
        const size_t at = token + (size_t)s * d;
        sum += x[at] * q4x_sigmoid(gate[at]);
    }
    out[i] = mean * sum;
}

// `x[t][s] += out[t] * 2 * sigmoid(inject[t][s])`.
kernel void q4x_write(
    device float* x [[buffer(0)]],
    device const float* out [[buffer(1)]],
    device const float* inject [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& streams [[buffer(4)]],
    constant uint& d [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * streams * d) return;
    const uint row = i / d;
    x[i] += out[(size_t)(row / streams) * d + i % d] * (q4x_sigmoid(inject[row]) * 2.0f);
}

// One threadgroup a (token, stream): the scaled product of its key and
// query through the signed-root gate, and the token's value times that.
kernel void q4x_match(
    device const float* keys [[buffer(0)]],
    device const float* queries [[buffer(1)]],
    device const float* values [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& streams [[buffer(4)]],
    constant uint& d [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]
) {
    threadgroup float part[32];
    const size_t at = (size_t)row * d;
    float s = 0.0f;
    for (uint i = tid; i < d; i += tg) {
        s += keys[at + i] * queries[at + i];
    }
    s = simd_sum(s);
    if (lane == 0u) part[sg] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    s = simd_sum(lane < n_sg ? part[lane] : 0.0f) * scale;
    const float g = signed_root_gate(s, 0.0f);
    device const float* v = values + (size_t)(row / streams) * d;
    for (uint i = tid; i < d; i += tg) {
        out[at + i] = v[i] * g;
    }
}

// Block `first + b`'s mean over its `block` raw keys.
kernel void q4x_pool(
    device const half* raw [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& blocks [[buffer(2)]],
    constant uint& first [[buffer(3)]],
    constant uint& block [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= blocks * dim) return;
    const size_t row = (size_t)(first + i / dim) * block;
    float sum = 0.0f;
    for (uint m = 0u; m < block; ++m) {
        sum += float(raw[(row + m) * dim + i % dim]);
    }
    out[i] = sum * (1.0f / float(block));
}

"#
);

fn pipe(enc: &Enc, dev: &Dev, name: &'static str) -> Result<(), MetalError> {
    let p = ensure_pipeline(dev, QWEN4EXP_KERNEL_SRC, name)?;
    enc.setComputePipelineState(&p.0);
    Ok(())
}

/// `n` tokens of `streams` streams of `d` values.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Shape {
    pub n: usize,
    pub streams: usize,
    pub d: usize,
}

impl Shape {
    pub fn mean(self) -> f32 {
        1.0 / self.streams as f32
    }

    /// Floats of the streams.
    pub fn len(self) -> usize {
        self.n * self.streams * self.d
    }
}

/// `q4x_low`: `rest` rows past the `rank` ones go to `inject`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_low(
    enc: &Enc,
    dev: &Dev,
    low: At<'_>,
    mid: At<'_>,
    inject: At<'_>,
    n: usize,
    (rank, rest): (usize, usize),
    mean: f32,
) -> Result<(), MetalError> {
    pipe(enc, dev, "q4x_low")?;
    bind(enc, &[low, mid, inject], &[u(n), u(rank), u(rest), f(mean)]);
    elementwise(enc, n * (rank + rest));
    Ok(())
}

pub(crate) fn encode_reduce(
    enc: &Enc,
    dev: &Dev,
    x: At<'_>,
    gate: At<'_>,
    out: At<'_>,
    s: Shape,
) -> Result<(), MetalError> {
    pipe(enc, dev, "q4x_reduce")?;
    bind(
        enc,
        &[x, gate, out],
        &[u(s.n), u(s.streams), u(s.d), f(s.mean())],
    );
    elementwise(enc, s.n * s.d);
    Ok(())
}

pub(crate) fn encode_write(
    enc: &Enc,
    dev: &Dev,
    x: At<'_>,
    out: At<'_>,
    inject: At<'_>,
    s: Shape,
) -> Result<(), MetalError> {
    pipe(enc, dev, "q4x_write")?;
    bind(enc, &[x, out, inject], &[u(s.n), u(s.streams), u(s.d)]);
    elementwise(enc, s.len());
    Ok(())
}

pub(crate) fn encode_match(
    enc: &Enc,
    dev: &Dev,
    [keys, queries, values]: [At<'_>; 3],
    out: At<'_>,
    s: Shape,
) -> Result<(), MetalError> {
    pipe(enc, dev, "q4x_match")?;
    let scale = 1.0 / (s.d as f32).sqrt();
    bind(
        enc,
        &[keys, queries, values, out],
        &[u(s.streams), u(s.d), f(scale)],
    );
    dispatch_counted(enc, size(s.n * s.streams, 1), size(row_threads(s.d), 1));
    Ok(())
}

/// `q4x_pool` of `blocks` blocks from block `first` on.
pub(crate) fn encode_pool(
    enc: &Enc,
    dev: &Dev,
    raw: At<'_>,
    out: At<'_>,
    blocks: usize,
    first: usize,
    ix: Blocks,
) -> Result<(), MetalError> {
    pipe(enc, dev, "q4x_pool")?;
    bind(
        enc,
        &[raw, out],
        &[u(blocks), u(first), u(ix.block), u(ix.dim)],
    );
    elementwise(enc, blocks * ix.dim);
    Ok(())
}
