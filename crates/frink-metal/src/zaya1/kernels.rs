//! The ZAYA1 ops no other Metal kernel in this crate computes.
//!
//! Each names the lines of `zaya1.cpp` it stands for (at the pin,
//! `447c7e64`). The host twin is `frink_models::models::zaya1`'s body,
//! restated as a scalar reference in `super::tests`.
//!
//! A product or a sum that is an operation of its own there is rounded by itself
//! here (`rounded_msl!`), and what one of ggml-metal's kernels does in one
//! expression is one here.
//!
//! | kernel          | upstream                                                  |
//! |-----------------|-----------------------------------------------------------|
//! | `zaya1_conv`    | `:203-204`: `ggml_ssm_conv` and its bias                  |
//! | `zaya1_qk`      | `:142,165-181,206-217`: the grouped convolution's two taps joined, the residual, the L2 norm, the temperature |
//! | `zaya1_values`  | `:223-231`: a token's value beside the one before         |
//! | `zaya1_history` | `:192-195`: the last two rows of the raw queries and keys |
//! | `zaya1_shift`   | `:245-248`: the router's bias and state                   |
//! | `zaya1_gelu`    | `:252-253`: a layer's bias and its `gelu_erf`             |
//! | `zaya1_pick`    | `:255-265`: softmax, bias, the best expert or none        |
//! | `zaya1_join`    | `:117-120`: `zaya1_residual_scale`                        |

use objc2_metal::MTLComputeCommandEncoder;

use super::N_KV;
use crate::bind::{bind, elementwise, f, row_threads, size, u, At, Dev, Enc};
use crate::dispatch::dispatch_counted;
use crate::gpu::{ensure_pipeline, MetalError};
use crate::score_order::{argsort_ties, bind_ties, score_key_msl};

const ZAYA1_KERNEL_SRC: &str = concat!(
    score_key_msl!(),
    gelu_erf_msl!(),
    rounded_msl!(),
    r#"
// Channel `c` of row `r` of the raw queries and keys: two rows of history,
// then the batch's own.
static inline float zaya1_raw(
    device const float* hist, device const float* q, device const float* k,
    uint nq, uint nk, size_t r, uint c
) {
    if (r < 2u) return hist[r * (nq + nk) + c];
    return c < nq ? q[(r - 2u) * nq + c] : k[(r - 2u) * nk + (c - nq)];
}

// `n + 1` rows; `before` takes all but the last and `now` all but the first.
kernel void zaya1_conv(
    device const float* hist [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const float* k [[buffer(2)]],
    device const float* taps [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* before [[buffer(5)]],
    device float* now [[buffer(6)]],
    constant uint& n [[buffer(7)]],
    constant uint& nq [[buffer(8)]],
    constant uint& nk [[buffer(9)]],
    uint i [[thread_position_in_grid]]
) {
    const uint width = nq + nk;
    const size_t t = i / width;
    const uint c = i % width;
    if (t > n) return;
    // kernel_ssm_conv_f32_f32's `sumf += s[i] * c[i]` as it is compiled, the
    // last product fused, and the bias in an ADD after it.
    const float first = rounded(zaya1_raw(hist, q, k, nq, nk, t, c), taps[2u * c]);
    const float both = fma(zaya1_raw(hist, q, k, nq, nk, t + 1u, c), taps[2u * c + 1u], first);
    const float v = added(both, bias[c]);
    if (t < n) before[t * width + c] = v;
    if (t > 0u) now[(t - 1u) * width + c] = v;
}

kernel void zaya1_history(
    device const float* hist [[buffer(0)]],
    device const float* q [[buffer(1)]],
    device const float* k [[buffer(2)]],
    device float* next [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant uint& nq [[buffer(5)]],
    constant uint& nk [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    const uint width = nq + nk;
    if (i >= 2u * width) return;
    next[i] = zaya1_raw(hist, q, k, nq, nk, (size_t)n + i / width, i % width);
}

// `raw` is `[n][2][hd]`. Head 0 is the token's own first half, head 1 the
// second half of the token before, `state` before the first.
kernel void zaya1_values(
    device const float* raw [[buffer(0)]],
    device const float* state [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& hd [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * 2u * hd) return;
    if (i % (2u * hd) < hd) {
        out[i] = raw[i];
    } else {
        out[i] = i < 2u * hd ? state[i - hd] : raw[i - 2u * hd];
    }
}

// One threadgroup a (token, head), the queries' heads and then the keys'.
// `p0` and `p1` are the taps' products, `share` one by the queries' heads of a
// group. The squares are summed as kernel_l2_norm_f32_f32_4 does, or by one
// where a head is no multiple of four.
kernel void zaya1_qk(
    device const float* p0 [[buffer(0)]],
    device const float* p1 [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* q [[buffer(3)]],
    device const float* k [[buffer(4)]],
    device const float* temperature [[buffer(5)]],
    device float* q_out [[buffer(6)]],
    device float* k_out [[buffer(7)]],
    constant uint& nh [[buffer(8)]],
    constant uint& n_kv [[buffer(9)]],
    constant uint& hd [[buffer(10)]],
    constant float& root [[buffer(11)]],
    constant float& share [[buffer(12)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]
) {
    threadgroup float part[32];
    const size_t t = row / (nh + n_kv);
    const uint head = row % (nh + n_kv);
    const uint n_rep = nh / n_kv;
    const bool key = head >= nh;
    const uint group = key ? head - nh : head / n_rep;
    device const float* k_row = k + (t * n_kv + group) * hd;
    device const float* q_rows = q + (t * nh + (key ? group * n_rep : head)) * hd;
    device float* out = key ? k_out + (t * n_kv + group) * hd : q_out + (t * nh + head) * hd;
    const size_t at = (size_t)row * hd;
    const uint wide = hd % 4u == 0u ? 4u : 1u;
    float sum = 0.0f;
    for (uint i = tid; i < hd / wide; i += tg) {
        float4 x = 0.0f;
        for (uint j = 0u; j < wide; ++j) {
            const uint c = i * wide + j;
            float res = rounded(added(q_rows[c], k_row[c]), 0.5f);
            if (key) {
                for (uint r = 1u; r < n_rep; ++r) {
                    res = added(res, rounded(added(q_rows[(size_t)r * hd + c], k_row[c]), 0.5f));
                }
                res = rounded(res, share);
            }
            x[j] = added(added(added(p0[at + c], p1[at + c]), bias[head * hd + c]), res);
            out[c] = x[j];
        }
        sum += wide == 4u ? dot(x, x) : x[0] * x[0];
    }
    sum = simd_sum(sum);
    if (lane == 0u) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum = simd_sum(lane < n_sg ? part[lane] : 0.0f);
    const float scale = 1.0f / max(sqrt(sum), 1e-6f);
    for (uint c = tid; c < hd; c += tg) {
        const float x = rounded(rounded(out[c], scale), root);
        out[c] = key ? rounded(x, temperature[group]) : x;
    }
}

// `r + b`, and with `handed` the state of the layer before.
kernel void zaya1_shift(
    device float* r [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* state [[buffer(2)]],
    device const float* eda [[buffer(3)]],
    constant uint& len [[buffer(4)]],
    constant uint& d [[buffer(5)]],
    constant uint& handed [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= len) return;
    const float v = added(r[i], bias[i % d]);
    r[i] = handed != 0u ? added(v, rounded(state[i], eda[i % d])) : v;
}

kernel void zaya1_gelu(
    device float* h [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    constant uint& len [[buffer(2)]],
    constant uint& d [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < len) h[i] = gelu_erf(added(h[i], bias[i % d]));
}

// One threadgroup of one simdgroup a token, over `experts + 1` classes.
// `ran` is the expert, or `experts` where the last class is strictly above
// it: on the score's keys, and not where that class is a NaN, which
// `ggml_step` has as no step up.
kernel void zaya1_pick(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device int* ids [[buffer(2)]],
    device float* weights [[buffer(3)]],
    device int* ran [[buffer(4)]],
    constant uint& experts [[buffer(5)]],
    constant uint& n [[buffer(6)]],
    constant uint& block [[buffer(7)]],
    uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    threadgroup float* scores [[threadgroup(0)]],
    threadgroup uint* order [[threadgroup(1)]]
) {
    if (t >= n) return;
    const uint classes = experts + 1u;
    device const float* row = logits + (size_t)t * classes;
    float top = -INFINITY;
    for (uint i = lane; i < classes; i += 32u) top = max(top, row[i]);
    const float most = simd_max(top);
    // In the order of kernel_soft_max_short, of kernel_soft_max_4, or of
    // kernel_soft_max, as the classes are 8 at most, a multiple of four, or
    // neither.
    float all = 0.0f;
    if (classes <= 8u) {
        for (uint i = 0u; i < classes; ++i) all += exp(row[i] - most);
    } else if (classes % 4u == 0u) {
        float4 by4 = 0.0f;
        for (uint i = lane; i < classes / 4u; i += 32u) {
            by4 += exp(float4(row[4u * i], row[4u * i + 1u], row[4u * i + 2u], row[4u * i + 3u]) - most);
        }
        all = simd_sum(by4[0] + by4[1] + by4[2] + by4[3]);
    } else {
        for (uint i = lane; i < classes; i += 32u) all += exp(row[i] - most);
        all = simd_sum(all);
    }
    const float part = 1.0f / all;
    for (uint i = lane; i < classes; i += 32u) {
        scores[i] = added(rounded(exp(row[i] - most), part), bias[i]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    moe_sorted_top(scores, order, experts, 1u, block, lane, ids + t);
    if (lane != 0u) return;
    const uint best = uint(ids[t]);
    threadgroup const uint* bits = (threadgroup const uint*)scores;
    const uint skip = moe_score_key(bits[experts]);
    const bool skipped = skip != 0xffffffffu && skip > moe_score_key(bits[best]);
    weights[t] = skipped ? 0.0f : exp(row[best] - most) * part;
    ran[t] = skipped ? int(experts) : int(best);
}

// `x = hs * s_hs + (x * s_x + b)`, each of the four rounded.
kernel void zaya1_join(
    device const float* hs [[buffer(0)]],
    device float* x [[buffer(1)]],
    device const float* s_hs [[buffer(2)]],
    device const float* s_x [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    constant uint& len [[buffer(5)]],
    constant uint& d [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= len) return;
    const uint c = i % d;
    x[i] = added(rounded(hs[i], s_hs[c]), added(rounded(x[i], s_x[c]), bias[c]));
}
"#
);

fn pipe(enc: &Enc, dev: &Dev, name: &'static str) -> Result<(), MetalError> {
    let p = ensure_pipeline(dev, ZAYA1_KERNEL_SRC, name)?;
    enc.setComputePipelineState(&p.0);
    Ok(())
}

/// A batch's raw queries and keys, and the two rows of both before it.
#[derive(Clone, Copy)]
pub(crate) struct Raw<'b> {
    pub history: At<'b>,
    pub q: At<'b>,
    pub k: At<'b>,
    pub n: usize,
    /// Channels of a row of `q`, and of `k`.
    pub widths: (usize, usize),
}

impl Raw<'_> {
    fn width(&self) -> usize {
        self.widths.0 + self.widths.1
    }

    fn consts(&self) -> [[u8; 4]; 3] {
        [u(self.n), u(self.widths.0), u(self.widths.1)]
    }
}

/// `zaya1_conv`: each of the batch's rows after the depthwise convolution
/// into `now`, and the row before it into `before`.
pub(crate) fn encode_conv(
    enc: &Enc,
    dev: &Dev,
    raw: Raw<'_>,
    [taps, bias]: [At<'_>; 2],
    [before, now]: [At<'_>; 2],
) -> Result<(), MetalError> {
    pipe(enc, dev, "zaya1_conv")?;
    let bufs = [raw.history, raw.q, raw.k, taps, bias, before, now];
    bind(enc, &bufs, &raw.consts());
    elementwise(enc, (raw.n + 1) * raw.width());
    Ok(())
}

/// `zaya1_history`: what the next batch reads as its history.
pub(crate) fn encode_history(
    enc: &Enc,
    dev: &Dev,
    raw: Raw<'_>,
    next: At<'_>,
) -> Result<(), MetalError> {
    pipe(enc, dev, "zaya1_history")?;
    bind(enc, &[raw.history, raw.q, raw.k, next], &raw.consts());
    elementwise(enc, 2 * raw.width());
    Ok(())
}

pub(crate) fn encode_values(
    enc: &Enc,
    dev: &Dev,
    [raw, state, out]: [At<'_>; 3],
    n: usize,
    head_dim: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "zaya1_values")?;
    bind(enc, &[raw, state, out], &[u(n), u(head_dim)]);
    elementwise(enc, n * N_KV * head_dim);
    Ok(())
}

/// What `zaya1_qk` reads beside the raw rows.
pub(crate) struct Joined<'b> {
    /// The two taps of the grouped convolution, `[n][heads + N_KV][hd]`.
    pub taps: [At<'b>; 2],
    pub bias: At<'b>,
    pub temperature: At<'b>,
}

/// `zaya1_qk`: the queries and keys before their rotation.
pub(crate) fn encode_qk(
    enc: &Enc,
    dev: &Dev,
    w: Joined<'_>,
    raw: Raw<'_>,
    [q, k]: [At<'_>; 2],
) -> Result<(), MetalError> {
    pipe(enc, dev, "zaya1_qk")?;
    let hd = raw.widths.1 / N_KV;
    let heads = raw.widths.0 / hd;
    let [p0, p1] = w.taps;
    bind(
        enc,
        &[p0, p1, w.bias, raw.q, raw.k, w.temperature, q, k],
        &[
            u(heads),
            u(N_KV),
            u(hd),
            f((hd as f32).sqrt()),
            f(1.0 / (heads / N_KV) as f32),
        ],
    );
    let rows = raw.n * (heads + N_KV);
    dispatch_counted(enc, size(rows, 1), size(row_threads(hd), 1));
    Ok(())
}

/// `zaya1_shift` of `len` floats of rows as wide as the router, `handed` the
/// rows of the layer before and their weight.
pub(crate) fn encode_shift(
    enc: &Enc,
    dev: &Dev,
    [r, bias]: [At<'_>; 2],
    handed: Option<[At<'_>; 2]>,
    len: usize,
    d: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "zaya1_shift")?;
    // Without a state the kernel reads neither.
    let [state, eda] = handed.unwrap_or([bias, bias]);
    let consts = [u(len), u(d), u(usize::from(handed.is_some()))];
    bind(enc, &[r, bias, state, eda], &consts);
    elementwise(enc, len);
    Ok(())
}

pub(crate) fn encode_gelu(
    enc: &Enc,
    dev: &Dev,
    [h, bias]: [At<'_>; 2],
    len: usize,
    d: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "zaya1_gelu")?;
    bind(enc, &[h, bias], &[u(len), u(d)]);
    elementwise(enc, len);
    Ok(())
}

/// Where `zaya1_pick` leaves a token's choice.
pub(crate) struct Picked<'b> {
    /// The best expert, also of a token that skips it.
    pub ids: At<'b>,
    /// Its probability, 0 where it is skipped.
    pub weights: At<'b>,
    /// The expert that counts, or the number of experts for none.
    pub ran: At<'b>,
}

/// `zaya1_pick` over `n` tokens' logits of `experts + 1` classes. Equal
/// scores go as ggml-metal's argsort leaves them: it fuses `build_moe_ffn`'s
/// own selection alone, and this is not that.
pub(crate) fn encode_pick(
    enc: &Enc,
    dev: &Dev,
    [logits, bias]: [At<'_>; 2],
    to: Picked<'_>,
    n: usize,
    experts: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "zaya1_pick")?;
    bind(
        enc,
        &[logits, bias, to.ids, to.weights, to.ran],
        &[u(experts), u(n)],
    );
    // SAFETY: a length in bytes, a multiple of 16, of the memory the kernel
    // keeps a score a class in.
    unsafe {
        enc.setThreadgroupMemoryLength_atIndex(((experts + 1) * 4).next_multiple_of(16), 0);
    }
    bind_ties(enc, argsort_ties(dev), experts, 7)?;
    dispatch_counted(enc, size(n, 1), size(32, 1));
    Ok(())
}

/// `zaya1_join`: a sublayer's `hs` joined to the stream `x`, by the scales
/// of both and a bias.
pub(crate) fn encode_join(
    enc: &Enc,
    dev: &Dev,
    [hs, x]: [At<'_>; 2],
    [s_hs, s_x, bias]: [At<'_>; 3],
    len: usize,
    d: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "zaya1_join")?;
    bind(enc, &[hs, x, s_hs, s_x, bias], &[u(len), u(d)]);
    elementwise(enc, len);
    Ok(())
}
