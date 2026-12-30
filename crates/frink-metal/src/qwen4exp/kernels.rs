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
//! | `q4x_score`  | `ggml_lightning_indexer` over the block keys                 |
//! | `q4x_top`    | `ggml_top_k` over each token's finished blocks               |
//! | `q4x_take`   | `crop_before_nextn`: the rows that give an answer            |

use crate::bind::{bind, elementwise, f, row_threads, size, u, At, Dev, Enc};
use crate::dispatch::dispatch_counted;
use crate::gpu::{ensure_pipeline, MetalError};
use objc2_metal::MTLComputeCommandEncoder;

pub(crate) const QWEN4EXP_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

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
    const float g = q4x_sigmoid(sign(s) * sqrt(max(fabs(s), 1e-6f)));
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

// Each token's score of each block finished at or before it: the sum over
// the heads of `max(q . k, 0) * weight`. `x` counts blocks, `y` tokens.
kernel void q4x_score(
    device const float* q [[buffer(0)]],
    device const half* keys [[buffer(1)]],
    device float* scores [[buffer(2)]],
    constant uint& stride [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant uint& start [[buffer(6)]],
    constant uint& block [[buffer(7)]],
    constant float& weight [[buffer(8)]],
    uint2 at [[thread_position_in_grid]]
) {
    if (at.x >= (start + at.y + 1u) / block) return;
    device const half* k = keys + (size_t)at.x * dim;
    float sum = 0.0f;
    for (uint h = 0u; h < heads; ++h) {
        device const float* qh = q + ((size_t)at.y * heads + h) * dim;
        float dot = 0.0f;
        for (uint i = 0u; i < dim; ++i) {
            dot += qh[i] * float(k[i]);
        }
        sum += max(dot, 0.0f) * weight;
    }
    scores[(size_t)at.y * stride + at.x] = sum;
}

// One threadgroup a token: the `kept` best of its finished blocks,
// ascending, a tie keeping the lower one. A token with no more than
// `kept` reads every key (`AttnMask::blocks`) and writes nothing.
//
// Scores are sums of non-negative terms, so their bits order as they do:
// the largest bits that `kept` scores reach is the last one kept, found a
// bit at a time. What is above it is in, and of its equals the first ones.
kernel void q4x_top(
    device const uint* scores [[buffer(0)]],
    device uint* ids [[buffer(1)]],
    constant uint& stride [[buffer(2)]],
    constant uint& start [[buffer(3)]],
    constant uint& block [[buffer(4)]],
    constant uint& kept [[buffer(5)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup atomic_uint reached[31];
    threadgroup uint above[256];
    threadgroup uint equal[256];
    const uint finished = (start + t + 1u) / block;
    if (finished <= kept) return;
    device const uint* s = scores + (size_t)t * stride;
    device uint* out = ids + (size_t)t * kept;
    if (tid < 31u) {
        atomic_store_explicit(&reached[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint last = 0u;
    for (uint r = 0u; r < 31u; ++r) {
        const uint next = last | (1u << (30u - r));
        uint c = 0u;
        for (uint b = tid; b < finished; b += tg) {
            c += s[b] >= next ? 1u : 0u;
        }
        c = simd_sum(c);
        if (lane == 0u) {
            atomic_fetch_add_explicit(&reached[r], c, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (atomic_load_explicit(&reached[r], memory_order_relaxed) >= kept) {
            last = next;
        }
    }
    const uint chunk = (finished + tg - 1u) / tg;
    const uint from = min(tid * chunk, finished);
    const uint to = min(from + chunk, finished);
    uint n_above = 0u;
    uint n_equal = 0u;
    for (uint b = from; b < to; ++b) {
        n_above += s[b] > last ? 1u : 0u;
        n_equal += s[b] == last ? 1u : 0u;
    }
    above[tid] = n_above;
    equal[tid] = n_equal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    n_above = 0u;
    n_equal = 0u;
    uint all_above = 0u;
    for (uint i = 0u; i < tg; ++i) {
        n_above += i < tid ? above[i] : 0u;
        n_equal += i < tid ? equal[i] : 0u;
        all_above += above[i];
    }
    const uint ties = kept - all_above;
    for (uint b = from; b < to; ++b) {
        if (s[b] > last) {
            out[n_above + min(n_equal, ties)] = b;
            n_above += 1u;
        } else if (s[b] == last) {
            if (n_equal < ties) {
                out[n_above + n_equal] = b;
            }
            n_equal += 1u;
        }
    }
}

// `x[i] = x[from + i]`, the two ranges apart.
kernel void q4x_take(
    device float* x [[buffer(0)]],
    constant uint& from [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) x[i] = x[from + i];
}
"#;

/// Threads of `q4x_top`: its arrays hold one entry each.
const TOP_THREADS: usize = 256;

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

/// The blocks a layer's indexer cuts the sequence into.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Blocks {
    /// Positions a block holds.
    pub block: usize,
    /// Blocks a token keeps.
    pub kept: usize,
    pub heads: usize,
    pub dim: usize,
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

/// `q4x_score` and `q4x_top` for the `n` tokens from position `start` on:
/// `ids` gets `[n][kept]`, `scores` is `[n][stride]` of scratch.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_select(
    enc: &Enc,
    dev: &Dev,
    q: At<'_>,
    keys: At<'_>,
    scores: At<'_>,
    ids: At<'_>,
    stride: usize,
    n: usize,
    start: usize,
    ix: Blocks,
) -> Result<(), MetalError> {
    let finished = (start + n) / ix.block;
    pipe(enc, dev, "q4x_score")?;
    let weight = 1.0 / (ix.dim as f32).sqrt();
    bind(
        enc,
        &[q, keys, scores],
        &[
            u(stride),
            u(ix.heads),
            u(ix.dim),
            u(start),
            u(ix.block),
            f(weight),
        ],
    );
    dispatch_counted(enc, size(finished.div_ceil(64), n), size(64, 1));
    pipe(enc, dev, "q4x_top")?;
    bind(
        enc,
        &[scores, ids],
        &[u(stride), u(start), u(ix.block), u(ix.kept)],
    );
    dispatch_counted(enc, size(n, 1), size(TOP_THREADS, 1));
    Ok(())
}

/// The last of `rows` rows of `width` floats moved to the front.
pub(crate) fn encode_take_last(
    enc: &Enc,
    dev: &Dev,
    x: At<'_>,
    rows: usize,
    width: usize,
) -> Result<(), MetalError> {
    if rows < 2 {
        return Ok(());
    }
    pipe(enc, dev, "q4x_take")?;
    bind(enc, &[x], &[u((rows - 1) * width), u(width)]);
    elementwise(enc, width);
    Ok(())
}
