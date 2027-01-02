//! The ops of RWKV-6's time mix that [`super::kernels`] does not have, by its
//! conventions, and with the lines of `rwkv6-base.cpp` at the pin.
//!
//! | kernel        | upstream                                                       |
//! |---------------|----------------------------------------------------------------|
//! | `rwkv6_mix`   | `:60-66`: a term's second half, and a row mixed by it          |
//! | `rwkv6_heads` | `:115-119,134-137`: keys and values repeated, keys less `k * w` |
//! | `rwkv6_wkv`   | `:145`: `kernel_rwkv_wkv6_f32`; `:143`: see below              |
//!
//! ggml-metal has no kernel for `GGML_OP_GATED_LINEAR_ATTN` and leaves it to its
//! CPU (`ggml_compute_forward_gla_f32`). Here it is the recurrence above without
//! `time_mix_first`, and a token reads the matrix after its own step.

use objc2_metal::MTLComputeCommandEncoder;

use super::HEAD_SIZE;
use crate::bind::{bind, elementwise, f, size, u, At, Dev, Enc};
use crate::dispatch::dispatch_counted;
use crate::gpu::{ensure_pipeline, MetalError};

const RWKV6_KERNEL_SRC: &str = concat!(
    "#include <metal_stdlib>\nusing namespace metal;\n",
    rounded_msl!(),
    r#"
// A head's width, which ggml-metal's own kernel has as a constant too.
constant uint HS = 64u;
// Outputs a simdgroup computes at once. Each has the sum it has alone.
constant uint OUTS = 8u;

// `(up @ term + lerp) * (before - x) + x`. The product is of one token's term at
// a time in ggml, so it is kernel_mul_mv_f32_f32_4's for every token, and below
// 32 columns kernel_mul_mv_f32_f32_short's: in single precision in any batch.
// Above 128 columns upstream takes more simdgroups, whose sums add up in another
// order.
kernel void rwkv6_mix(
    device const float* terms [[buffer(0)]],
    device const float* up [[buffer(1)]],
    device const float* lerp [[buffer(2)]],
    device const float* x [[buffer(3)]],
    device const float* kept [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint& d [[buffer(6)]],
    constant uint& rank [[buffer(7)]],
    constant uint& mix [[buffer(8)]],
    uint tile [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]
) {
    const uint token = tile / (d / OUTS);
    const uint first = (tile % (d / OUTS)) * OUTS;
    device const float* term = terms + ((size_t)token * 5u + mix) * rank;
    float sums[OUTS];
    for (uint o = 0u; o < OUTS; ++o) sums[o] = 0.0f;
    if (rank < 32u) {
        if (lane < OUTS) {
            device const float* row = up + (size_t)(first + lane) * rank;
            float sum = 0.0f;
            for (uint i = 0u; i < rank; ++i) sum += row[i] * term[i];
            sums[lane] = sum;
        }
    } else {
        // Sixteen columns a lane, two lanes to a block of 32.
        const uint blocks = rank / 32u;
        for (uint block = lane / 2u; block < blocks; block += 16u) {
            const uint at = block * 32u + (lane % 2u) * 16u;
            device const packed_float4* t = (device const packed_float4*)(term + at);
            for (uint o = 0u; o < OUTS; ++o) {
                device const packed_float4* row =
                    (device const packed_float4*)(up + (size_t)(first + o) * rank + at);
                float part = 0.0f;
                for (uint i = 0u; i < 4u; ++i) part += dot(float4(row[i]), float4(t[i]));
                sums[o] += part;
            }
        }
        const uint i = blocks * 32u + lane;
        if (i < rank) {
            for (uint o = 0u; o < OUTS; ++o) sums[o] += up[(size_t)(first + o) * rank + i] * term[i];
        }
        for (uint o = 0u; o < OUTS; ++o) sums[o] = simd_sum(sums[o]);
    }
    if (lane < OUTS) {
        const uint c = first + lane;
        const size_t at = (size_t)token * d + c;
        const float before = token == 0u ? kept[c] : x[at - d];
        const float moved = rounded(added(sums[lane], lerp[c]), added(before, -x[at]));
        out[at] = added(moved, x[at]);
    }
}

// Every head's keys or values from the ones it shares, `times` heads in a row
// each, and a key less what of it the decay keeps.
kernel void rwkv6_heads(
    device const float* from [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& len [[buffer(3)]],
    constant uint& heads [[buffer(4)]],
    constant uint& times [[buffer(5)]],
    constant uint& less [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= len) return;
    const uint row = i / HS;
    const size_t at = ((size_t)(row / heads) * (heads / times) + (row % heads) / times) * HS;
    const float x = from[at + i % HS];
    out[i] = less != 0u ? added(x, -rounded(x, w[i])) : x;
}

// One threadgroup a head, a thread a column of its matrix, over the batch's
// tokens in order, with the state it leaves in a buffer of its own.
kernel void rwkv6_wkv(
    device const float* k [[buffer(0)]],
    device const float* v [[buffer(1)]],
    device const float* r [[buffer(2)]],
    device const float* w [[buffer(3)]],
    device const float* first [[buffer(4)]],
    device const float* state_in [[buffer(5)]],
    device float* out [[buffer(6)]],
    device float* state_out [[buffer(7)]],
    constant uint& n [[buffer(8)]],
    constant uint& heads [[buffer(9)]],
    constant uint& linear [[buffer(10)]],
    constant float& scale [[buffer(11)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]]
) {
    threadgroup float _k[HS];
    threadgroup float _r[HS];
    threadgroup float _tf[HS];
    threadgroup float _td[HS];
    float state[HS];
    const size_t own = (size_t)head * HS * HS + tid;
    for (uint i = 0u; i < HS; ++i) state[i] = state_in[own + i * HS];
    _tf[tid] = linear != 0u ? 0.0f : first[head * HS + tid];
    for (uint token = 0u; token < n; ++token) {
        const size_t t = ((size_t)token * heads + head) * HS + tid;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        _k[tid] = k[t];
        _r[tid] = linear != 0u ? rounded(r[t], scale) : r[t];
        _td[tid] = w[t];
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float v_val = v[t];
        float y = 0.0f;
        for (uint j = 0u; j < HS; j += 4u) {
            float4 k_vec = float4(_k[j], _k[j + 1u], _k[j + 2u], _k[j + 3u]);
            float4 r_vec = float4(_r[j], _r[j + 1u], _r[j + 2u], _r[j + 3u]);
            float4 tf_vec = float4(_tf[j], _tf[j + 1u], _tf[j + 2u], _tf[j + 3u]);
            float4 td_vec = float4(_td[j], _td[j + 1u], _td[j + 2u], _td[j + 3u]);
            float4 s_vec = float4(state[j], state[j + 1u], state[j + 2u], state[j + 3u]);
            float4 kv = k_vec * v_val;
            float4 seen = tf_vec * kv + s_vec;
            s_vec = s_vec * td_vec + kv;
            if (linear != 0u) seen = s_vec;
            y += dot(r_vec, seen);
            state[j] = s_vec[0];
            state[j + 1u] = s_vec[1];
            state[j + 2u] = s_vec[2];
            state[j + 3u] = s_vec[3];
        }
        out[t] = y;
    }
    for (uint i = 0u; i < HS; ++i) state_out[own + i * HS] = state[i];
}
"#
);

fn pipe(enc: &Enc, dev: &Dev, name: &'static str) -> Result<(), MetalError> {
    let p = ensure_pipeline(dev, RWKV6_KERNEL_SRC, name)?;
    enc.setComputePipelineState(&p.0);
    Ok(())
}

/// What `rwkv6_mix` reads and writes.
pub(crate) struct Mix<'b> {
    /// `[n][5][rank]`, every mix's.
    pub terms: At<'b>,
    /// This mix's `[d][rank]`, and its row of fixed weights.
    pub up: At<'b>,
    pub lerp: At<'b>,
    pub x: At<'b>,
    /// The row before the batch.
    pub kept: At<'b>,
    pub out: At<'b>,
}

pub(crate) fn encode_mix(
    enc: &Enc,
    dev: &Dev,
    m: Mix<'_>,
    mix: usize,
    (n, d, rank): (usize, usize, usize),
) -> Result<(), MetalError> {
    pipe(enc, dev, "rwkv6_mix")?;
    bind(
        enc,
        &[m.terms, m.up, m.lerp, m.x, m.kept, m.out],
        &[u(d), u(rank), u(mix)],
    );
    // `OUTS` outputs a simdgroup; `d` is heads of 64.
    dispatch_counted(enc, size(n * d / 8, 1), size(32, 1));
    Ok(())
}

/// `[n][heads / times]` heads' rows into `[n][heads]`, less themselves by
/// `less` where it is given.
pub(crate) fn encode_heads(
    enc: &Enc,
    dev: &Dev,
    [from, out]: [At<'_>; 2],
    less: Option<At<'_>>,
    (n, heads, times): (usize, usize, usize),
) -> Result<(), MetalError> {
    pipe(enc, dev, "rwkv6_heads")?;
    let len = n * heads * HEAD_SIZE;
    bind(
        enc,
        &[from, less.unwrap_or(from), out],
        &[u(len), u(heads), u(times), u(usize::from(less.is_some()))],
    );
    elementwise(enc, len);
    Ok(())
}

/// What `rwkv6_wkv` reads and writes.
pub(crate) struct Heads<'b> {
    /// `k, v, r, w`, `[n][heads][HEAD_SIZE]` each.
    pub rows: [At<'b>; 4],
    /// `time_mix_first`; `None` is the gated linear attention.
    pub first: Option<At<'b>>,
    /// The matrices this batch reads, and where it leaves the next one's.
    pub state: [At<'b>; 2],
    pub out: At<'b>,
}

pub(crate) fn encode_wkv(
    enc: &Enc,
    dev: &Dev,
    h: Heads<'_>,
    (n, heads): (usize, usize),
) -> Result<(), MetalError> {
    pipe(enc, dev, "rwkv6_wkv")?;
    let ([k, v, r, w], [state, next]) = (h.rows, h.state);
    // What is not there is not read.
    let first = h.first.unwrap_or(k);
    let linear = usize::from(h.first.is_none());
    let scale = (HEAD_SIZE as f32).sqrt().recip();
    bind(
        enc,
        &[k, v, r, w, first, state, h.out, next],
        &[u(n), u(heads), u(linear), f(scale)],
    );
    dispatch_counted(enc, size(heads, 1), size(HEAD_SIZE, 1));
    Ok(())
}
