//! The Inkling 2 ops no other Metal kernel in this crate computes, as
//! ggml-metal computes the graph's ops at the pin (`ee467158`).
//!
//! Each kernel names the `inkling2.cpp` lines and the ggml ops it
//! stands for; the host twin each is tested against is the engine's
//! own body in `frink_models::models::inkling2::graph` (the tests here
//! restate it as a scalar reference, `super::tests`).
//!
//! | kernel          | upstream                                                  |
//! |-----------------|-----------------------------------------------------------|
//! | `ink_mix`       | `mix` (`:174-206`): `rms_norm` of each state, `mul_mat`, `soft_max_ext`, `mul_mat` |
//! | `ink_conv`      | `convolve` (`:208-260`): `ssm_conv`, the dynamic taps' `mul`/`add`, `add`, `scale` |
//! | `ink_clip`      | `clip` (`:164-172`): `mul`, `l2_norm`, `scale`, and `mul(tau)` |
//! | `ink_rel_table` | `mul_mat(pad(attn_rel_bias), Rcur)` minus the sink logit (`:374-379`) |
//! | `ink_route`     | `build_moe_ffn`'s sigmoid gating, `exp_probs_b`, `argsort_top_k`, `sum_rows`, `div`, `scale` |
//! | `ink_situ`      | `LLM_FFN_SITU` (`llama-graph.cpp:2683-2697`) on the merged gate/up |
//! | `ink_moe_sum`   | the weighted experts summed in selection order            |
//! | `ink_pair`      | `concat` of `cur` and the message, `control`'s input     |
//! | `ink_control`   | `control` (`:262-273`) after its three products           |
//! | `ink_add`       | the residual `add` (`:397-403`, `:436`)                   |

use frink_quant::tie_order::TieOrder;
use std::ptr::NonNull;

use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder};

use crate::dispatch::dispatch_counted;
use crate::glu::{situ_betas, situ_msl};
use crate::gpu::{ensure_pipeline, MetalError};

/// The most states one depth mix reads (`ink_mix`'s threadgroup arrays).
pub(crate) const MAX_MIX_STATES: usize = 64;

/// The widest short convolution (`shortconv.l_cache`, which the loader
/// bounds to `2..=64`, `inkling2.cpp:40`).
pub(crate) const MAX_CONV: usize = 64;

/// The most experts one token selects (`ink_route` searches its own
/// output for the ones already taken).
pub(crate) const MAX_TOP_K: usize = 64;

pub(crate) const INKLING_KERNEL_SRC: &str = concat!(
    situ_msl!(),
    crate::score_order::score_key_msl!(),
    r#"
#define INK_MAX_STATES 64
#define INK_MAX_CONV 64

// The sum of `v` over the threadgroup, returned to every thread. `red`
// holds one float per simdgroup.
static inline float ink_tg_sum(float v, threadgroup float* red, uint lane, uint sg, uint n_sg) {
    v = simd_sum(v);
    if (lane == 0u) {
        red[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float t = lane < n_sg ? red[lane] : 0.0f;
    t = simd_sum(t);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return t;
}

// `mix`: query `at.x` of token `at.y` (one threadgroup each) against the
// states, each an activation of `pool` (`[n_tok][n]`) named by `rows` in the graph's order `[b_n-1, ..., b_0,
// cur]`. Each state is RMS-normed with no weight (`ggml_rms_norm`:
// `x * 1/sqrt(sum(x^2)/n + eps)`), scored against the query, the scores
// softmaxed under `scale` (`ggml_soft_max_ext`), and the normed states
// summed under them.
kernel void ink_mix(
    device const float* pool [[buffer(0)]],
    constant uint* rows [[buffer(1)]],
    device const float* query [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant uint& n_s [[buffer(5)]],
    constant float& scale [[buffer(6)]],
    constant float& eps [[buffer(7)]],
    constant uint& n_tok [[buffer(8)]],
    constant uint& first [[buffer(9)]],
    uint2 at [[threadgroup_position_in_grid]],
    uint2 grid [[threadgroups_per_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint2 threads [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]
) {
    threadgroup float red[32];
    threadgroup float inv[INK_MAX_STATES];
    threadgroup float p[INK_MAX_STATES];
    device const float* qv = query + (size_t)at.x * n;
    const uint tg = threads.x;
    const uint t = first + at.y;
    for (uint s = 0u; s < n_s; ++s) {
        device const float* x = pool + ((size_t)rows[s] * n_tok + t) * n;
        float ss = 0.0f;
        for (uint i = tid; i < n; i += tg) {
            ss += x[i] * x[i];
        }
        ss = ink_tg_sum(ss, red, lane, sg, n_sg);
        const float sc = 1.0f / sqrt(ss / float(n) + eps);
        float d = 0.0f;
        for (uint i = tid; i < n; i += tg) {
            d += (x[i] * sc) * qv[i];
        }
        d = ink_tg_sum(d, red, lane, sg, n_sg);
        if (tid == 0u) {
            inv[s] = sc;
            p[s] = d * scale;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float m = -INFINITY;
        for (uint s = 0u; s < n_s; ++s) {
            m = max(m, p[s]);
        }
        float sum = 0.0f;
        for (uint s = 0u; s < n_s; ++s) {
            p[s] = exp(p[s] - m);
            sum += p[s];
        }
        const float r = 1.0f / sum;
        for (uint s = 0u; s < n_s; ++s) {
            p[s] *= r;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    device float* o = out + ((size_t)at.x * grid.y + at.y) * n;
    for (uint i = tid; i < n; i += tg) {
        float acc = 0.0f;
        for (uint s = 0u; s < n_s; ++s) {
            acc += p[s] * (pool[((size_t)rows[s] * n_tok + t) * n + i] * inv[s]);
        }
        o[i] = acc;
    }
}

// `convolve`, one thread a channel: `ggml_ssm_conv` over the window (the
// `n_conv - 1` inputs in `hist`, oldest first, then `cur`), on a full
// layer the input-dependent taps of the channel's head one `add` per
// lag in lag order (lag 0 the current input), the residual, and the
// scale. The state keeps the last `n_conv - 1` inputs. A thread takes its
// channel through the `rows` tokens in order, carrying the window.
kernel void ink_conv(
    device const float* cur [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* hist [[buffer(2)]],
    device const float* dyn [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& c_len [[buffer(5)]],
    constant uint& n_conv [[buffer(6)]],
    constant uint& per_head [[buffer(7)]],
    constant float& scale [[buffer(8)]],
    constant uint& rows [[buffer(9)]],
    uint c [[thread_position_in_grid]]
) {
    if (c >= c_len) return;
    const uint h = n_conv - 1u;
    float x[INK_MAX_CONV];
    for (uint i = 0u; i < h; ++i) {
        x[i] = hist[i * c_len + c];
    }
    const uint n_taps = per_head != 0u ? (c_len / per_head) * n_conv : 0u;
    for (uint t = 0u; t < rows; ++t) {
        const float xc = cur[(size_t)t * c_len + c];
        x[h] = xc;
        float acc = 0.0f;
        for (uint i = 0u; i < n_conv; ++i) {
            acc += x[i] * w[c * n_conv + i];
        }
        if (per_head != 0u) {
            device const float* taps = dyn + (size_t)t * n_taps + (c / per_head) * n_conv;
            for (uint lag = 0u; lag < n_conv; ++lag) {
                acc += x[h - lag] * taps[lag];
            }
        }
        for (uint i = 0u; i < h; ++i) {
            x[i] = x[i + 1u];
        }
        out[(size_t)t * c_len + c] = (xc + acc) * scale;
    }
    for (uint i = 0u; i < h; ++i) {
        hist[i * c_len + c] = x[i];
    }
}

// `clip`, one threadgroup a row of `width`, `heads` of them a token: the optional per-channel
// scale (`ggml_mul`), `ggml_l2_norm` with eps `t` (`x / max(|x|, t)`),
// `ggml_scale` by `t`, then the log position scale `tau` (1 where the
// layer takes none: `x * 1` is `x`).
kernel void ink_clip(
    device float* x [[buffer(0)]],
    device const float* s [[buffer(1)]],
    constant uint& width [[buffer(2)]],
    constant uint& has_s [[buffer(3)]],
    constant float& t [[buffer(4)]],
    constant uint& heads [[buffer(5)]],
    constant float* taus [[buffer(6)]],
    uint r [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]
) {
    threadgroup float red[32];
    device float* xr = x + (size_t)r * width;
    device const float* sr = s + (size_t)(r % heads) * width;
    const float tau = taus[r / heads];
    float ss = 0.0f;
    for (uint i = tid; i < width; i += tg) {
        const float v = has_s != 0u ? xr[i] * sr[i] : xr[i];
        ss += v * v;
    }
    ss = ink_tg_sum(ss, red, lane, sg, n_sg);
    const float sc = 1.0f / max(sqrt(ss), t);
    for (uint i = tid; i < width; i += tg) {
        const float v = has_s != 0u ? xr[i] * sr[i] : xr[i];
        xr[i] = ((v * sc) * t) * tau;
    }
}

// The relative-bias table of every head, `[n_head, extent + 1]`: row
// `b < extent` is `attn_rel_bias[b] . r_h`, the padded row `extent` is
// zero (`ggml_pad`), and the sink logit of the head comes off every row
// (`bias - sinks`). Thread (b, h), the heads of every token in turn. Where
// ggml-metal multiplies in the GEMM, `rows` is that product, `[h][extent]`.
kernel void ink_rel_table(
    device const float* rows [[buffer(0)]],
    device const float* r [[buffer(1)]],
    device const float* sinks [[buffer(2)]],
    device float* table [[buffer(3)]],
    constant uint& extent [[buffer(4)]],
    constant uint& n_rel [[buffer(5)]],
    constant uint& multiplied [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]]
) {
    const uint b = gid.x;
    const uint h = gid.y;
    if (b > extent) return;
    float acc = 0.0f;
    if (b < extent && multiplied != 0u) {
        acc = rows[(size_t)h * extent + b];
    } else if (b < extent) {
        device const float* row = rows + (size_t)b * n_rel;
        device const float* rh = r + (size_t)h * n_rel;
        for (uint j = 0u; j < n_rel; ++j) {
            acc += row[j] * rh[j];
        }
    }
    table[(size_t)h * (extent + 1u) + b] = acc - sinks[h];
}

// The router after its product (`build_moe_ffn`, sigmoid gating): the
// probabilities `sigmoid(logits)`, the selection `probs + exp_probs_b`,
// its top `k` (of equals the lower expert, or with a `block` the one
// `moe_sorted_top` has first, and a NaN before all, so that it reaches the
// logits), the selected probabilities normalised by their sum plus `1e-20`
// and scaled by `w_scale` unless it is 0 or 1. One thread a token but for
// the sort: 128 experts by 8 is a thousand compares.
kernel void ink_route(
    device const float* all_logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device int* all_ids [[buffer(2)]],
    device float* all_w [[buffer(3)]],
    constant uint& n [[buffer(4)]],
    constant uint& k [[buffer(5)]],
    constant uint& has_bias [[buffer(6)]],
    constant float& w_scale [[buffer(7)]],
    constant uint& block [[buffer(8)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    threadgroup float* scores [[threadgroup(0)]],
    threadgroup uint* order [[threadgroup(1)]]
) {
    device const float* logits = all_logits + (size_t)t * n;
    device int* ids = all_ids + (size_t)t * k;
    device float* w = all_w + (size_t)t * k;
    if (block != 0u) {
        for (uint e = tid; e < n; e += 32u) {
            const float p = 1.0f / (1.0f + exp(-logits[e]));
            scores[e] = has_bias != 0u ? p + bias[e] : p;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        moe_sorted_top(scores, order, n, k, block, tid, ids);
    }
    if (tid != 0u) return;
    for (uint j = 0u; j < k; ++j) {
        if (block != 0u) {
            w[j] = 1.0f / (1.0f + exp(-logits[ids[j]]));
            continue;
        }
        int best_e = -1;
        uint best = 0u;
        for (uint e = 0u; e < n; ++e) {
            bool taken = false;
            for (uint i = 0u; i < j; ++i) {
                taken = taken || ids[i] == int(e);
            }
            if (taken) continue;
            const float p = 1.0f / (1.0f + exp(-logits[e]));
            const float v = has_bias != 0u ? p + bias[e] : p;
            const uint key = moe_score_key(as_type<uint>(v));
            if (key > best) {
                best = key;
                best_e = int(e);
            }
        }
        ids[j] = best_e;
        w[j] = 1.0f / (1.0f + exp(-logits[best_e]));
    }
    float sum = 0.0f;
    for (uint j = 0u; j < k; ++j) {
        sum += w[j];
    }
    sum = sum + 1e-20f;
    for (uint j = 0u; j < k; ++j) {
        float v = w[j] / sum;
        if (w_scale != 0.0f && w_scale != 1.0f) {
            v *= w_scale;
        }
        w[j] = v;
    }
}

// `situ` over the merged gate/up of `k` slots, `[k, 2 n_ff]` (gate rows
// first): `beta*tanh(gate/beta)*sigmoid(gate) * lb*tanh(up/lb)`, each
// scale a multiply by the reciprocal as `ggml_scale` applies it; `lb`
// of 0 leaves `up` linear.
kernel void ink_situ(
    device const float* gu [[buffer(0)]],
    device float* act [[buffer(1)]],
    constant uint& n_ff [[buffer(2)]],
    constant uint& total [[buffer(3)]],
    constant float4& betas [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= total) return;
    const uint slot = i / n_ff;
    const uint j = i - slot * n_ff;
    const size_t at = (size_t)slot * 2u * n_ff + j;
    act[i] = situ(gu[at], gu[at + n_ff], betas);
}

// The selected experts' outputs `[k, n]` of each token weighted and
// summed in selection order.
kernel void ink_moe_sum(
    device const float* eo [[buffer(0)]],
    device const float* w [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& k [[buffer(4)]],
    constant uint& total [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= total) return;
    const size_t slot = (size_t)(i / n) * k;
    const uint c = i % n;
    float acc = eo[slot * n + c] * w[slot];
    for (uint j = 1u; j < k; ++j) {
        acc += eo[(slot + j) * n + c] * w[slot + j];
    }
    out[i] = acc;
}

// `control`'s last line: `(cur - tanh(forget)*cur) + tanh(gain)*message`.
kernel void ink_control(
    device const float* cur [[buffer(0)]],
    device const float* msg [[buffer(1)]],
    device const float* gain [[buffer(2)]],
    device const float* forget [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    const float c = cur[i];
    out[i] = (c - precise::tanh(forget[i]) * c) + precise::tanh(gain[i]) * msg[i];
}

// `control`'s input: a token's `cur` and its message as two rows of one
// `rms_norm`, `[token][2][n]`.
kernel void ink_pair(
    device const float* cur [[buffer(0)]],
    device const float* msg [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& total [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= total) return;
    const size_t at = (size_t)(i / n) * 2u * n + i % n;
    out[at] = cur[i];
    out[at + n] = msg[i];
}

// `out = a + b`, or `out = b` when the layer starts a new residual block.
kernel void ink_add(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& has_a [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n) return;
    out[i] = has_a != 0u ? a[i] + b[i] : b[i];
}
"#
);

pub(crate) use crate::bind::At;
use crate::bind::{bind, elementwise, f, row_threads, size, u, Dev, Enc};

fn pipe(enc: &Enc, dev: &Dev, name: &'static str) -> Result<(), MetalError> {
    let p = ensure_pipeline(dev, INKLING_KERNEL_SRC, name)?;
    enc.setComputePipelineState(&p.0);
    Ok(())
}

/// The tokens a depth mix writes, of the `of` an activation holds.
#[derive(Clone, Copy)]
pub(crate) struct Tokens {
    pub(crate) first: usize,
    pub(crate) n: usize,
    pub(crate) of: usize,
}

/// `ink_mix`: `n_q` queries `[n_q, n]` against the activations `rows` of
/// `pool`, into `[n_q, tokens, n]`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_mix(
    enc: &Enc,
    dev: &Dev,
    pool: &ProtocolObject<dyn MTLBuffer>,
    rows: &[u32],
    query: At<'_>,
    out: At<'_>,
    n: usize,
    n_q: usize,
    eps: f32,
    tokens: Tokens,
) -> Result<(), MetalError> {
    if rows.is_empty() || rows.len() > MAX_MIX_STATES || n_q == 0 {
        return Err(MetalError::Unsupported("inkling depth mix state count"));
    }
    pipe(enc, dev, "ink_mix")?;
    // SAFETY: `rows` is a live slice of at most 64 `u32`s that
    // `setBytes` copies before returning; the buffers outlive the
    // command buffer.
    unsafe {
        enc.setBuffer_offset_atIndex(Some(pool), 0, 0);
        enc.setBytes_length_atIndex(
            NonNull::new(rows.as_ptr() as *mut _).unwrap(),
            std::mem::size_of_val(rows),
            1,
        );
        enc.setBuffer_offset_atIndex(Some(query.buf), query.off, 2);
        enc.setBuffer_offset_atIndex(Some(out.buf), out.off, 3);
        for (i, c) in [
            u(n),
            u(rows.len()),
            f(1.0 / (n as f32).sqrt()),
            f(eps),
            u(tokens.of),
            u(tokens.first),
        ]
        .iter()
        .enumerate()
        {
            enc.setBytes_length_atIndex(NonNull::new(c.as_ptr() as *mut _).unwrap(), 4, 4 + i);
        }
    }
    dispatch_counted(enc, size(n_q, tokens.n), size(row_threads(n).min(1024), 1));
    Ok(())
}

/// `ink_conv` over `rows` tokens of `c_len` channels. `dynamic` is the
/// per-head taps `[c_len / per_head, n_conv]` of a full layer, a token's
/// after the one before.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_conv(
    enc: &Enc,
    dev: &Dev,
    cur: At<'_>,
    weight: At<'_>,
    hist: At<'_>,
    dynamic: Option<(At<'_>, usize)>,
    out: At<'_>,
    c_len: usize,
    n_conv: usize,
    rows: usize,
) -> Result<(), MetalError> {
    if !(2..=MAX_CONV).contains(&n_conv) {
        return Err(MetalError::Unsupported("inkling conv width"));
    }
    let k = if dynamic.is_some() { 2 } else { 1 };
    let scale = 1.0 / ((k * n_conv + 1) as f32).sqrt();
    let (dyn_at, per_head) = dynamic.unwrap_or((cur, 0));
    pipe(enc, dev, "ink_conv")?;
    bind(
        enc,
        &[cur, weight, hist, dyn_at, out],
        &[u(c_len), u(n_conv), u(per_head), f(scale), u(rows)],
    );
    elementwise(enc, c_len);
    Ok(())
}

/// `ink_clip` over a token's `heads` rows of `width`, in place, for as many
/// tokens as there are `taus`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_clip(
    enc: &Enc,
    dev: &Dev,
    x: At<'_>,
    scale: Option<At<'_>>,
    heads: usize,
    width: usize,
    threshold: f32,
    taus: &[f32],
) -> Result<(), MetalError> {
    // `setBytes` takes 4 KiB.
    if taus.is_empty() || taus.len() > 1024 {
        return Err(MetalError::Unsupported("inkling batch over 1024 tokens"));
    }
    pipe(enc, dev, "ink_clip")?;
    bind(
        enc,
        &[x, scale.unwrap_or(x)],
        &[
            u(width),
            u(usize::from(scale.is_some())),
            f(threshold),
            u(heads),
        ],
    );
    // SAFETY: a live slice of at most 4 KiB that `setBytes` copies before
    // returning.
    unsafe {
        enc.setBytes_length_atIndex(
            NonNull::new(taus.as_ptr() as *mut _).unwrap(),
            std::mem::size_of_val(taus),
            6,
        );
    }
    dispatch_counted(
        enc,
        size(heads * taus.len(), 1),
        size(row_threads(width).min(256), 1),
    );
    Ok(())
}

/// `ink_rel_table`: `[heads, extent + 1]` into `table`, `heads` counting
/// every token's. `multiplied` says that `rows` is the GEMM's product.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_rel_table(
    enc: &Enc,
    dev: &Dev,
    rows: At<'_>,
    r: At<'_>,
    sinks: At<'_>,
    table: At<'_>,
    heads: usize,
    extent: usize,
    n_rel: usize,
    multiplied: bool,
) -> Result<(), MetalError> {
    pipe(enc, dev, "ink_rel_table")?;
    let consts = [u(extent), u(n_rel), u(usize::from(multiplied))];
    bind(enc, &[rows, r, sinks, table], &consts);
    dispatch_counted(enc, size((extent + 1).div_ceil(256), heads), size(256, 1));
    Ok(())
}

/// `ink_route`: the top `k` of each token's `n` router logits into `ids`
/// and `w`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_route(
    enc: &Enc,
    dev: &Dev,
    logits: At<'_>,
    bias: Option<At<'_>>,
    ids: At<'_>,
    w: At<'_>,
    n: usize,
    k: usize,
    w_scale: f32,
    ties: TieOrder,
    rows: usize,
) -> Result<(), MetalError> {
    if k == 0 || k > MAX_TOP_K || k > n {
        return Err(MetalError::Unsupported("inkling top-k"));
    }
    pipe(enc, dev, "ink_route")?;
    bind(
        enc,
        &[logits, bias.unwrap_or(logits), ids, w],
        &[u(n), u(k), u(usize::from(bias.is_some())), f(w_scale)],
    );
    crate::score_order::bind_ties(enc, ties, n, 8)?;
    let staged = match ties {
        TieOrder::LowestIndex => 4,
        TieOrder::MetalSort { .. } => n,
    };
    // SAFETY: the scores of a token, which only the sort stages.
    unsafe { enc.setThreadgroupMemoryLength_atIndex((staged * 4).next_multiple_of(16), 0) };
    dispatch_counted(enc, size(rows, 1), size(32, 1));
    Ok(())
}

/// `ink_situ` over `k` slots of the merged `[k, 2 n_ff]` gate/up.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_situ(
    enc: &Enc,
    dev: &Dev,
    gate_up: At<'_>,
    act: At<'_>,
    n_ff: usize,
    k: usize,
    beta: f32,
    linear_beta: f32,
) -> Result<(), MetalError> {
    pipe(enc, dev, "ink_situ")?;
    let betas = situ_betas(beta, linear_beta);
    bind(enc, &[gate_up, act], &[u(n_ff), u(k * n_ff)]);
    // SAFETY: a live 16-byte local `setBytes` copies before returning.
    unsafe {
        enc.setBytes_length_atIndex(NonNull::new(betas.as_ptr() as *mut _).unwrap(), 16, 4);
    }
    elementwise(enc, k * n_ff);
    Ok(())
}

/// `ink_moe_sum`: `out = sum_j w[j] * eo[j]`, a token at a time.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_moe_sum(
    enc: &Enc,
    dev: &Dev,
    eo: At<'_>,
    w: At<'_>,
    out: At<'_>,
    n: usize,
    k: usize,
    rows: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "ink_moe_sum")?;
    bind(enc, &[eo, w, out], &[u(n), u(k), u(rows * n)]);
    elementwise(enc, rows * n);
    Ok(())
}

/// `ink_pair` over `rows` tokens of `n` channels.
pub(crate) fn encode_pair(
    enc: &Enc,
    dev: &Dev,
    [cur, msg, out]: [At<'_>; 3],
    n: usize,
    rows: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "ink_pair")?;
    bind(enc, &[cur, msg, out], &[u(n), u(rows * n)]);
    elementwise(enc, rows * n);
    Ok(())
}

/// `ink_control` over `n` channels.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_control(
    enc: &Enc,
    dev: &Dev,
    cur: At<'_>,
    msg: At<'_>,
    gain: At<'_>,
    forget: At<'_>,
    out: At<'_>,
    n: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "ink_control")?;
    bind(enc, &[cur, msg, gain, forget, out], &[u(n)]);
    elementwise(enc, n);
    Ok(())
}

/// `ink_add`: `out = a + b`, or `b` alone when `a` is `None`.
pub(crate) fn encode_add(
    enc: &Enc,
    dev: &Dev,
    a: Option<At<'_>>,
    b: At<'_>,
    out: At<'_>,
    n: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "ink_add")?;
    bind(
        enc,
        &[a.unwrap_or(b), b, out],
        &[u(n), u(usize::from(a.is_some()))],
    );
    elementwise(enc, n);
    Ok(())
}
