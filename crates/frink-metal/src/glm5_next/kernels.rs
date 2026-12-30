//! The GLM-5.3-Flash ops no other Metal kernel in this crate computes.
//!
//! Each names the `glm5-next.cpp` lines it stands for, or the DeepSeek-V4
//! op whose streams these are (at the pin, `447c7e64`). The host twin is
//! `frink_models::models::glm5_next`'s body, restated as a scalar
//! reference in `super::tests`.
//!
//! | kernel        | upstream                                                  |
//! |---------------|-----------------------------------------------------------|
//! | `g5n_gates`   | `build_hc_mixes` after its product: the pre and post gates, `ggml_dsv4_hc_comb` |
//! | `g5n_reduce`  | `ggml_dsv4_hc_pre`, and `build_hc_mean` with four quarters |
//! | `g5n_write`   | `ggml_dsv4_hc_post`                                       |
//! | `g5n_decay`   | `build_kda_layer`: the log decay of each key channel      |
//! | `g5n_sigmoid` | `build_kda_layer`: `beta`                                 |
//! | `g5n_pool`    | `build_kpool_select`: a block's key from its members' gates |

use crate::bind::{bind, elementwise, f, u, At, Dev, Enc};
use crate::gpu::{ensure_pipeline, MetalError};
use objc2_metal::MTLComputeCommandEncoder;

/// Residual streams, and what a site's product gives a token: the pre
/// gates, the post gates and the mix.
pub(crate) const STREAMS: usize = 4;
pub(crate) const MIX: usize = (2 + STREAMS) * STREAMS;

const GLM5_NEXT_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

constant uint HC = 4u;
constant uint MIX = 24u;

static inline float g5n_sigmoid_of(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// `out[t]` is `[pre | post | comb]`, `comb` at `dst + HC * src`: a softmax
// over the destinations of each source, then Sinkhorn, one column
// normalisation (over the sources of a destination) and `iters - 1` times
// rows and columns again.
kernel void g5n_gates(
    device const float* mixes [[buffer(0)]],
    device const float* base [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& iters [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant float& pre_scale [[buffer(6)]],
    constant float& post_scale [[buffer(7)]],
    constant float& comb_scale [[buffer(8)]],
    uint t [[thread_position_in_grid]]
) {
    if (t >= n) return;
    device const float* m = mixes + (size_t)t * MIX;
    device float* o = out + (size_t)t * MIX;
    for (uint i = 0u; i < HC; ++i) {
        o[i] = g5n_sigmoid_of(m[i] * pre_scale + base[i]) + eps;
        o[HC + i] = g5n_sigmoid_of(m[HC + i] * post_scale + base[HC + i]) * 2.0f;
    }
    // A source's row, its destinations in the vector.
    float4 comb[4];
    for (uint src = 0u; src < HC; ++src) {
        const uint at = (2u + src) * HC;
        const float4 mix = float4(m[at], m[at + 1u], m[at + 2u], m[at + 3u]);
        const float4 add = float4(base[at], base[at + 1u], base[at + 2u], base[at + 3u]);
        float4 c = mix * comb_scale + add;
        c = exp(c - max(max(c.x, c.y), max(c.z, c.w)));
        comb[src] = c * (1.0f / (c.x + c.y + c.z + c.w)) + eps;
    }
    for (uint it = 0u; it < iters; ++it) {
        if (it > 0u) {
            for (uint src = 0u; src < HC; ++src) {
                const float4 c = comb[src];
                comb[src] = c * (1.0f / (eps + c.x + c.y + c.z + c.w));
            }
        }
        const float4 inv = 1.0f / (eps + comb[0] + comb[1] + comb[2] + comb[3]);
        for (uint src = 0u; src < HC; ++src) {
            comb[src] *= inv;
        }
    }
    for (uint src = 0u; src < HC; ++src) {
        for (uint dst = 0u; dst < HC; ++dst) {
            o[(2u + src) * HC + dst] = comb[src][dst];
        }
    }
}

// `x` is `[n][HC][d]`, `out` `[n][d]`: the streams weighed by the first
// `HC` of each token's `stride` gates.
kernel void g5n_reduce(
    device const float* x [[buffer(0)]],
    device const float* gates [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& d [[buffer(4)]],
    constant uint& stride [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * d) return;
    const uint t = i / d;
    device const float* g = gates + (size_t)t * stride;
    device const float* s = x + (size_t)t * HC * d + i % d;
    float sum = 0.0f;
    for (uint k = 0u; k < HC; ++k) {
        sum += s[k * d] * g[k];
    }
    out[i] = sum;
}

// Stream `dst` becomes `out * post[dst]` plus every stream `src` times
// `comb[dst + HC * src]`. A thread owns one element of all four.
kernel void g5n_write(
    device float* x [[buffer(0)]],
    device const float* out [[buffer(1)]],
    device const float* gates [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& d [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * d) return;
    const uint t = i / d;
    device const float* g = gates + (size_t)t * MIX;
    device float* s = x + (size_t)t * HC * d + i % d;
    float was[4];
    for (uint k = 0u; k < HC; ++k) {
        was[k] = s[k * d];
    }
    for (uint dst = 0u; dst < HC; ++dst) {
        float sum = out[i] * g[HC + dst];
        for (uint src = 0u; src < HC; ++src) {
            sum += was[src] * g[(2u + src) * HC + dst];
        }
        s[dst * d] = sum;
    }
}

// In place over `[n][heads * dim]`: a channel's gate plus its bias, and
// the log decay of that with its head's `a`, bounded or free.
kernel void g5n_decay(
    device float* g [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* a [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& width [[buffer(4)]],
    constant uint& dim [[buffer(5)]],
    constant uint& bounded [[buffer(6)]],
    constant float& bound [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * width) return;
    const uint c = i % width;
    const float v = g[i] + bias[c];
    const float scale = a[c / dim];
    if (bounded != 0u) {
        g[i] = g5n_sigmoid_of(-(v * scale)) * bound;
    } else {
        g[i] = (v > 20.0f ? v : log(1.0f + exp(v))) * scale;
    }
}

kernel void g5n_sigmoid(
    device float* x [[buffer(0)]],
    constant uint& n [[buffer(1)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < n) x[i] = g5n_sigmoid_of(x[i]);
}

// Block `first + b`'s key, channel by channel: its members' keys weighed
// by a softmax over the block of their gates plus the place's bias.
kernel void g5n_pool(
    device const half* keys [[buffer(0)]],
    device const half* gates [[buffer(1)]],
    device const float* ape [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& blocks [[buffer(4)]],
    constant uint& first [[buffer(5)]],
    constant uint& block [[buffer(6)]],
    constant uint& dim [[buffer(7)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= blocks * dim) return;
    const uint c = i % dim;
    const size_t row = (size_t)(first + i / dim) * block;
    float top = -MAXFLOAT;
    for (uint m = 0u; m < block; ++m) {
        top = max(top, float(gates[(row + m) * dim + c]) + ape[m * dim + c]);
    }
    float sum = 0.0f;
    float key = 0.0f;
    for (uint m = 0u; m < block; ++m) {
        const size_t at = (row + m) * dim + c;
        const float w = exp(float(gates[at]) + ape[m * dim + c] - top);
        sum += w;
        key += w * float(keys[at]);
    }
    out[i] = key / sum;
}
"#;

fn pipe(enc: &Enc, dev: &Dev, name: &'static str) -> Result<(), MetalError> {
    let p = ensure_pipeline(dev, GLM5_NEXT_KERNEL_SRC, name)?;
    enc.setComputePipelineState(&p.0);
    Ok(())
}

/// How a site's products become gates (`HcParams`, `hc_*_scale`).
#[derive(Clone, Copy, Debug)]
pub(crate) struct GateParams {
    pub iters: usize,
    pub eps: f32,
    /// Of the pre gates, the post gates and the mix.
    pub scale: [f32; 3],
}

/// `[n][MIX]` products into `[n][MIX]` gates, `base` `[MIX]`.
pub(crate) fn encode_gates(
    enc: &Enc,
    dev: &Dev,
    mixes: At<'_>,
    base: At<'_>,
    out: At<'_>,
    n: usize,
    p: GateParams,
) -> Result<(), MetalError> {
    pipe(enc, dev, "g5n_gates")?;
    let [pre, post, comb] = p.scale.map(f);
    let consts = [u(n), u(p.iters), f(p.eps), pre, post, comb];
    bind(enc, &[mixes, base, out], &consts);
    elementwise(enc, n);
    Ok(())
}

/// `stride` floats from one token's gates to the next's, 0 for the same
/// four throughout.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_reduce(
    enc: &Enc,
    dev: &Dev,
    x: At<'_>,
    gates: At<'_>,
    out: At<'_>,
    n: usize,
    d: usize,
    stride: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "g5n_reduce")?;
    bind(enc, &[x, gates, out], &[u(n), u(d), u(stride)]);
    elementwise(enc, n * d);
    Ok(())
}

pub(crate) fn encode_write(
    enc: &Enc,
    dev: &Dev,
    x: At<'_>,
    out: At<'_>,
    gates: At<'_>,
    n: usize,
    d: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "g5n_write")?;
    bind(enc, &[x, out, gates], &[u(n), u(d)]);
    elementwise(enc, n * d);
    Ok(())
}

/// `g` is `[n][heads * dim]`, `bias` `[heads * dim]`, `a` `[heads]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_decay(
    enc: &Enc,
    dev: &Dev,
    g: At<'_>,
    bias: At<'_>,
    a: At<'_>,
    n: usize,
    (heads, dim): (usize, usize),
    lower_bound: Option<f32>,
) -> Result<(), MetalError> {
    pipe(enc, dev, "g5n_decay")?;
    let consts = [
        u(n),
        u(heads * dim),
        u(dim),
        u(usize::from(lower_bound.is_some())),
        f(lower_bound.unwrap_or(0.0)),
    ];
    bind(enc, &[g, bias, a], &consts);
    elementwise(enc, n * heads * dim);
    Ok(())
}

pub(crate) fn encode_sigmoid(enc: &Enc, dev: &Dev, x: At<'_>, n: usize) -> Result<(), MetalError> {
    pipe(enc, dev, "g5n_sigmoid")?;
    bind(enc, &[x], &[u(n)]);
    elementwise(enc, n);
    Ok(())
}

/// The keys of `blocks` blocks from block `first` on, of `block` positions
/// each. `keys` and `gates` are half rows a position, `ape` `[block][dim]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_pool(
    enc: &Enc,
    dev: &Dev,
    [keys, gates, ape]: [At<'_>; 3],
    out: At<'_>,
    blocks: usize,
    first: usize,
    block: usize,
    dim: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "g5n_pool")?;
    let consts = [u(blocks), u(first), u(block), u(dim)];
    bind(enc, &[keys, gates, ape, out], &consts);
    elementwise(enc, blocks * dim);
    Ok(())
}
