//! The RWKV ops no other Metal kernel in this crate computes, but for the time
//! mix of RWKV-6, which is in [`super::kernels6`].
//!
//! Each names the lines it stands for at the pin (`447c7e64`), of
//! `rwkv7-base.cpp` where no other file is named. The host twin is
//! `frink_models::models::rwkv`'s body, restated as a scalar reference in
//! `super::tests`.
//!
//! A product or a sum that is an operation of its own there is rounded by itself
//! here (`rounded_msl!`), and what one of ggml-metal's kernels does in one
//! expression is one here.
//!
//! | kernel        | upstream                                                     |
//! |---------------|--------------------------------------------------------------|
//! | `rwkv7_norm`  | `build_norm` with a bias: `kernel_norm_mul_add_f32_4` and, of `LLM_NORM_RMS`, `kernel_rms_norm_mul_add_f32_4` |
//! | `rwkv7_mix`   | `:50-54`, `rwkv7.cpp:33-34`: a row mixed with the one before |
//! | `rwkv7_act`   | an activation of its own, [`Act`]                            |
//! | `rwkv7_value` | `:80-84`: what a layer takes of the first one's value        |
//! | `rwkv7_keys`  | `:95-100,109,137-138`: the key's three readers               |
//! | `rwkv7_wkv`   | `:109`: `kernel_rwkv_wkv7_f32`                               |
//! | `rwkv7_join`  | `:118-144`, `rwkv6-base.cpp:162-173`: the group norm, the token's own term, the gate |
//! | `rwkv7_silu`  | `build_ffn` of `LLM_FFN_SILU`, `LLM_FFN_PAR`                 |

use objc2_metal::MTLComputeCommandEncoder;

use super::HEAD_SIZE;
use crate::bind::{bind, elementwise, f, row_threads, size, u, At, Dev, Enc};
use crate::dispatch::dispatch_counted;
use crate::gpu::{ensure_pipeline, MetalError};

const RWKV7_KERNEL_SRC: &str = concat!(
    "#include <metal_stdlib>\nusing namespace metal;\n",
    rounded_msl!(),
    r#"
// A head's width, which ggml-metal's own kernel has as a constant too.
constant uint HS = 64u;

static inline float rwkv7_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// One threadgroup a row of `d`, a multiple of four.
kernel void rwkv7_norm(
    device const float4* x [[buffer(0)]],
    device const float4* weight [[buffer(1)]],
    device const float4* bias [[buffer(2)]],
    device float4* out [[buffer(3)]],
    constant int& d [[buffer(4)]],
    constant float& eps [[buffer(5)]],
    constant uint& centred [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]
) {
    threadgroup float part[32];
    const uint n4 = uint(d) / 4u;
    device const float4* from = x + (size_t)row * n4;
    device float4* y = out + (size_t)row * n4;
    float mean = 0.0f;
    float sum = 0.0f;
    if (centred != 0u) {
        float4 by4 = 0.0f;
        for (uint i = tid; i < n4; i += tg) by4 += from[i];
        sum = simd_sum(dot(by4, float4(1.0f)));
        if (lane == 0u) part[sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = simd_sum(lane < n_sg ? part[lane] : 0.0f);
        mean = sum / d;
        sum = 0.0f;
    }
    for (uint i = tid; i < n4; i += tg) {
        y[i] = from[i] - mean;
        sum += dot(y[i], y[i]);
    }
    sum = simd_sum(sum);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    sum = simd_sum(lane < n_sg ? part[lane] : 0.0f);
    const float variance = sum / d;
    const float scale = 1.0f / sqrt(variance + eps);
    for (uint i = tid; i < n4; i += tg) {
        y[i] = (y[i] * scale) * weight[i] + bias[i];
    }
}

// `(before - x) * lerp + x` of the rows from `skip` on. The row before the
// batch's first is `kept`.
kernel void rwkv7_mix(
    device const float* x [[buffer(0)]],
    device const float* kept [[buffer(1)]],
    device const float* lerp [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& len [[buffer(4)]],
    constant uint& d [[buffer(5)]],
    constant uint& skip [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= len) return;
    const size_t at = (size_t)skip * d + i;
    const float before = at < d ? kept[at] : x[at - d];
    out[i] = added(rounded(added(before, -x[at]), lerp[i % d]), x[at]);
}

kernel void rwkv7_act(
    device float* x [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant uint& len [[buffer(2)]],
    constant uint& d [[buffer(3)]],
    constant uint& act [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= len) return;
    switch (act) {
        case 0u: x[i] = precise::tanh(x[i]); break;
        case 1u: x[i] = rwkv7_sigmoid(x[i]); break;
        case 2u: x[i] = rwkv7_sigmoid(added(x[i], bias[i % d])); break;
        case 3u: {
            const float open = rwkv7_sigmoid(added(x[i], bias[i % d]));
            x[i] = exp(rounded(open, -0.606531f));
            break;
        }
        case 4u: {
            const float y = fmax(0.0f, x[i]);
            x[i] = y * y;
            break;
        }
        case 5u: x[i] = added(x[i], bias[i % d]); break;
        case 6u: x[i] = x[i] / (1.0f + exp(-x[i])); break;
        case 7u: x[i] = exp(-exp(added(x[i], bias[i % d]))); break;
        case 8u: x[i] = rounded(x[i], bias[i % d]); break;
        default: x[i] = 0.5f * x[i];
    }
}

// `v + (first - v) * sigmoid(share + bias)`.
kernel void rwkv7_value(
    device float* v [[buffer(0)]],
    device const float* first [[buffer(1)]],
    device const float* share [[buffer(2)]],
    device const float* bias [[buffer(3)]],
    constant uint& len [[buffer(4)]],
    constant uint& d [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= len) return;
    const float open = rwkv7_sigmoid(added(share[i], bias[i % d]));
    v[i] = added(v[i], rounded(added(first[i], -v[i]), open));
}

// One threadgroup of one simdgroup a (token, head). The key by `k_k` and of
// length 1 is `-minus`, and by the learning rate `a` it is `by_a`. The key
// itself is then scaled by `k_a` as far as `a` says, and `own` is the sum of it
// by `r` and `r_k`. Both sums are in the order of kernel_l2_norm_f32_f32_4 and
// kernel_sum_rows_f32_f32_4.
kernel void rwkv7_keys(
    device float* k [[buffer(0)]],
    device const float* a [[buffer(1)]],
    device const float* r [[buffer(2)]],
    device const float* k_k [[buffer(3)]],
    device const float* k_a [[buffer(4)]],
    device const float* r_k [[buffer(5)]],
    device float* minus [[buffer(6)]],
    device float* by_a [[buffer(7)]],
    device float* own [[buffer(8)]],
    constant uint& heads [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    threadgroup float unit[HS];
    threadgroup float seen[HS];
    const size_t at = (size_t)row * HS;
    const uint c = (row % heads) * HS;
    float sum = 0.0f;
    for (uint i = 4u * lane; i < HS; i += 128u) {
        float4 x;
        for (uint j = 0u; j < 4u; ++j) x[j] = unit[i + j] = rounded(k[at + i + j], k_k[c + i + j]);
        sum += dot(x, x);
    }
    sum = simd_sum(sum);
    const float scale = 1.0f / max(sqrt(sum), 1e-12f);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = lane; i < HS; i += 32u) {
        const float one = rounded(unit[i], scale);
        minus[at + i] = -one;
        by_a[at + i] = rounded(one, a[at + i]);
        const float ka = rounded(k[at + i], k_a[c + i]);
        const float key = added(k[at + i], added(rounded(a[at + i], ka), -ka));
        k[at + i] = key;
        seen[i] = rounded(rounded(key, r[at + i]), r_k[c + i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 by4 = 0.0f;
    for (uint i = 4u * lane; i < HS; i += 128u) {
        by4 += float4(seen[i], seen[i + 1u], seen[i + 2u], seen[i + 3u]);
    }
    by4 = simd_sum(by4);
    if (lane == 0u) own[row] = by4[0] + by4[1] + by4[2] + by4[3];
}

// One threadgroup a head, a thread a row of its matrix, over the batch's
// tokens in order: kernel_rwkv_wkv7_f32 with the state it leaves in a buffer
// of its own.
kernel void rwkv7_wkv(
    device const float* r [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device const float* k [[buffer(2)]],
    device const float* v [[buffer(3)]],
    device const float* a [[buffer(4)]],
    device const float* b [[buffer(5)]],
    device const float* state_in [[buffer(6)]],
    device float* out [[buffer(7)]],
    device float* state_out [[buffer(8)]],
    constant uint& n [[buffer(9)]],
    constant uint& heads [[buffer(10)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float _r[HS];
    threadgroup float _w[HS];
    threadgroup float _k[HS];
    threadgroup float _a[HS];
    threadgroup float _b[HS];
    float state[HS];
    const size_t own = (size_t)head * HS * HS + tid * HS;
    for (uint i = 0u; i < HS; ++i) state[i] = state_in[own + i];
    for (uint token = 0u; token < n; ++token) {
        const size_t t = ((size_t)token * heads + head) * HS + tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _r[tid] = r[t];
        _w[tid] = w[t];
        _k[tid] = k[t];
        _a[tid] = a[t];
        _b[tid] = b[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float v_val = v[t];
        float y = 0.0f, sa = 0.0f;
        float4 sa_vec(0.0f);
        for (uint j = 0u; j < HS; j += 4u) {
            float4 a_vec = float4(_a[j], _a[j + 1u], _a[j + 2u], _a[j + 3u]);
            float4 s_vec = float4(state[j], state[j + 1u], state[j + 2u], state[j + 3u]);
            sa_vec += a_vec * s_vec;
        }
        sa = sa_vec[0] + sa_vec[1] + sa_vec[2] + sa_vec[3];
        for (uint j = 0u; j < HS; j += 4u) {
            float4 r_vec = float4(_r[j], _r[j + 1u], _r[j + 2u], _r[j + 3u]);
            float4 w_vec = float4(_w[j], _w[j + 1u], _w[j + 2u], _w[j + 3u]);
            float4 k_vec = float4(_k[j], _k[j + 1u], _k[j + 2u], _k[j + 3u]);
            float4 b_vec = float4(_b[j], _b[j + 1u], _b[j + 2u], _b[j + 3u]);
            float4 s_vec = float4(state[j], state[j + 1u], state[j + 2u], state[j + 3u]);
            float4 kv = k_vec * v_val;
            s_vec = s_vec * w_vec + kv + sa * b_vec;
            y += dot(s_vec, r_vec);
            state[j] = s_vec[0];
            state[j + 1u] = s_vec[1];
            state[j + 2u] = s_vec[2];
            state[j + 3u] = s_vec[3];
        }
        out[t] = y;
    }
    for (uint i = 0u; i < HS; ++i) state_out[own + i] = state[i];
}

// One threadgroup of one simdgroup a (token, head). The norm's weight and bias
// are of a stream's width where the norm is of a head's, so that ggml-metal
// does not fuse the three (ggml-metal-fusion.cpp:1277).
kernel void rwkv7_join(
    device float* x [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device const float* own [[buffer(2)]],
    device const float* weight [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device const float* gate [[buffer(5)]],
    constant uint& heads [[buffer(6)]],
    constant int& width [[buffer(7)]],
    constant float& eps [[buffer(8)]],
    constant uint& normed [[buffer(9)]],
    constant uint& gated [[buffer(10)]],
    constant uint& joined [[buffer(11)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const size_t at = (size_t)row * HS;
    const uint c = (row % heads) * HS;
    device float4* y = (device float4*)(x + at);
    float mean = 0.0f;
    float scale = 1.0f;
    if (normed != 0u) {
        float4 by4 = 0.0f;
        for (uint i = lane; i < HS / 4u; i += 32u) by4 += y[i];
        float sum = simd_sum(dot(by4, float4(1.0f)));
        mean = sum / width;
        sum = 0.0f;
        for (uint i = lane; i < HS / 4u; i += 32u) {
            const float4 less = y[i] - mean;
            sum += dot(less, less);
        }
        const float variance = simd_sum(sum) / width;
        scale = 1.0f / sqrt(variance + eps);
        simdgroup_barrier(mem_flags::mem_device);
    }
    for (uint i = lane; i < HS; i += 32u) {
        float z = x[at + i];
        if (normed != 0u) {
            z = rounded(added(z, -mean), scale);
            z = added(rounded(z, weight[c + i]), bias[c + i]);
        }
        if (joined != 0u) z = added(z, rounded(v[at + i], own[row]));
        x[at + i] = gated != 0u ? rounded(z, gate[at + i]) : z;
    }
}

kernel void rwkv7_silu(
    device float* up [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    constant uint& len [[buffer(2)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= len) return;
    const float open = gate[i] / (1.0f + exp(-gate[i]));
    up[i] = rounded(open, up[i]);
}
"#
);

fn pipe(enc: &Enc, dev: &Dev, name: &'static str) -> Result<(), MetalError> {
    let p = ensure_pipeline(dev, RWKV7_KERNEL_SRC, name)?;
    enc.setComputePipelineState(&p.0);
    Ok(())
}

/// One simdgroup for each of `rows` (token, head).
fn by_head(enc: &Enc, rows: usize) {
    dispatch_counted(enc, size(rows, 1), size(32, 1));
}

/// `n` rows of `x` normed by `[weight, bias]` into `out`, which is not `x`:
/// a LayerNorm where `centred`, an RMS norm otherwise.
pub(crate) fn encode_norm(
    enc: &Enc,
    dev: &Dev,
    [x, out]: [At<'_>; 2],
    [weight, bias]: [At<'_>; 2],
    (n, d): (usize, usize),
    (eps, centred): (f32, bool),
) -> Result<(), MetalError> {
    pipe(enc, dev, "rwkv7_norm")?;
    let words = [u(d), f(eps), u(usize::from(centred))];
    bind(enc, &[x, weight, bias, out], &words);
    dispatch_counted(enc, size(n, 1), size(row_threads(d / 4), 1));
    Ok(())
}

/// Rows `skip..skip + n` of `x`, each mixed by `lerp` with the one before it,
/// into `out`. `kept` is the row before the batch.
pub(crate) fn encode_mix(
    enc: &Enc,
    dev: &Dev,
    [x, kept, lerp, out]: [At<'_>; 4],
    (skip, n, d): (usize, usize, usize),
) -> Result<(), MetalError> {
    pipe(enc, dev, "rwkv7_mix")?;
    bind(enc, &[x, kept, lerp, out], &[u(n * d), u(d), u(skip)]);
    elementwise(enc, n * d);
    Ok(())
}

/// What `rwkv7_act` makes of its rows, in place. `b` is a bias by channel.
#[derive(Clone, Copy)]
pub(crate) enum Act<'b> {
    /// `tanh(x)` (`:67`).
    Tanh,
    /// `sigmoid(x)` (`:88`).
    Sigmoid,
    /// `sigmoid(x + b)` (`:90-92`).
    SigmoidOf(At<'b>),
    /// `exp(sigmoid(x + b) * -0.606531)` (`:66-69`).
    Decay(At<'b>),
    /// `relu(x)^2` (`rwkv7.cpp:38`).
    ReluSquared,
    /// `x + b` (`rwkv6-base.cpp:98-106`).
    Plus(At<'b>),
    /// `silu(x)` (`rwkv6-base.cpp:111`).
    Silu,
    /// `exp(-exp(x + b))` (`rwkv6-base.cpp:130-131`).
    DoubleExp(At<'b>),
    /// `x * b` (`rwkv6-base.cpp:25`).
    Times(At<'b>),
    /// `x / 2` (`rwkv6.cpp:177`).
    Half,
}

pub(crate) fn encode_act(
    enc: &Enc,
    dev: &Dev,
    x: At<'_>,
    act: Act<'_>,
    (len, d): (usize, usize),
) -> Result<(), MetalError> {
    // Without a bias the kernel reads none.
    let (kind, bias) = match act {
        Act::Tanh => (0, x),
        Act::Sigmoid => (1, x),
        Act::SigmoidOf(b) => (2, b),
        Act::Decay(b) => (3, b),
        Act::ReluSquared => (4, x),
        Act::Plus(b) => (5, b),
        Act::Silu => (6, x),
        Act::DoubleExp(b) => (7, b),
        Act::Times(b) => (8, b),
        Act::Half => (9, x),
    };
    pipe(enc, dev, "rwkv7_act")?;
    bind(enc, &[x, bias], &[u(len), u(d), u(kind)]);
    elementwise(enc, len);
    Ok(())
}

pub(crate) fn encode_value(
    enc: &Enc,
    dev: &Dev,
    [v, first, share, bias]: [At<'_>; 4],
    (n, d): (usize, usize),
) -> Result<(), MetalError> {
    pipe(enc, dev, "rwkv7_value")?;
    bind(enc, &[v, first, share, bias], &[u(n * d), u(d)]);
    elementwise(enc, n * d);
    Ok(())
}

/// What `rwkv7_keys` reads and writes.
pub(crate) struct Keys<'b> {
    /// The key, in place.
    pub k: At<'b>,
    pub a: At<'b>,
    pub r: At<'b>,
    /// `time_mix_k_k`, `time_mix_k_a` and `time_mix_r_k`.
    pub scales: [At<'b>; 3],
    pub minus: At<'b>,
    pub by_a: At<'b>,
    /// One a (token, head).
    pub own: At<'b>,
}

pub(crate) fn encode_keys(
    enc: &Enc,
    dev: &Dev,
    x: Keys<'_>,
    (n, heads): (usize, usize),
) -> Result<(), MetalError> {
    pipe(enc, dev, "rwkv7_keys")?;
    let [k_k, k_a, r_k] = x.scales;
    bind(
        enc,
        &[x.k, x.a, x.r, k_k, k_a, r_k, x.minus, x.by_a, x.own],
        &[u(heads)],
    );
    by_head(enc, n * heads);
    Ok(())
}

/// The recurrence over `rows` (`r, w, k, v, a, b` of `ggml_rwkv_wkv7`) after
/// `state`, whose second buffer gets what the next batch reads.
pub(crate) fn encode_wkv(
    enc: &Enc,
    dev: &Dev,
    [r, w, k, v, a, b]: [At<'_>; 6],
    [state, next]: [At<'_>; 2],
    out: At<'_>,
    (n, heads): (usize, usize),
) -> Result<(), MetalError> {
    pipe(enc, dev, "rwkv7_wkv")?;
    bind(
        enc,
        &[r, w, k, v, a, b, state, out, next],
        &[u(n), u(heads)],
    );
    dispatch_counted(enc, size(heads, 1), size(HEAD_SIZE, 1));
    Ok(())
}

/// What follows the recurrence, in place on its rows `x`.
pub(crate) struct Join<'b> {
    pub x: At<'b>,
    /// RWKV-7's value and the sum it is scaled by.
    pub own: Option<[At<'b>; 2]>,
    /// `time_mix_ln`, the weight and the bias, and its epsilon.
    pub norm: Option<([At<'b>; 2], f32)>,
    pub gate: Option<At<'b>>,
}

pub(crate) fn encode_join(
    enc: &Enc,
    dev: &Dev,
    j: Join<'_>,
    (n, heads): (usize, usize),
) -> Result<(), MetalError> {
    pipe(enc, dev, "rwkv7_join")?;
    // What is not there is not read.
    let ([weight, bias], eps) = j.norm.unwrap_or(([j.x; 2], 0.0));
    let gate = j.gate.unwrap_or(j.x);
    let [v, own] = j.own.unwrap_or([j.x; 2]);
    bind(
        enc,
        &[j.x, v, own, weight, bias, gate],
        &[
            u(heads),
            u(HEAD_SIZE),
            f(eps),
            u(usize::from(j.norm.is_some())),
            u(usize::from(j.gate.is_some())),
            u(usize::from(j.own.is_some())),
        ],
    );
    by_head(enc, n * heads);
    Ok(())
}

/// `up *= silu(gate)`.
pub(crate) fn encode_silu(
    enc: &Enc,
    dev: &Dev,
    [up, gate]: [At<'_>; 2],
    len: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "rwkv7_silu")?;
    bind(enc, &[up, gate], &[u(len)]);
    elementwise(enc, len);
    Ok(())
}
