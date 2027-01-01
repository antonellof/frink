//! The Metis 1.6 ops no other Metal kernel in this crate computes.
//!
//! Each names the lines of `metis16.cpp` it stands for (at the pin,
//! `447c7e64`). The host twin is `frink_models::models::metis16`'s body,
//! restated as a scalar reference in `super::tests`.
//!
//! A product or a sum that is an operation of its own there is rounded by itself
//! here (`rounded_msl!`), what one of ggml-metal's kernels does in one
//! expression is one here, and a row is summed in its order (`row_order_msl!`).
//!
//! | kernel          | upstream                                                     |
//! |-----------------|--------------------------------------------------------------|
//! | `metis_mean`    | `stream_mean`: the streams' sum by their number              |
//! | `metis_write`   | `hc_write` of `hc_read`'s `mixed` (`:180-206`)               |
//! | `metis_start`   | `:277-278`: the embedding in every stream, and its own start |
//! | `metis_qkv`     | `:304-311`: the low-rank term by its gate, and the three cuts |
//! | `metis_find`    | `:209-215`: each stream's query over the memory's entries    |
//! | `metis_blend`   | `:216-225`: what was found, through the stream's gate        |
//! | `metis_join`    | `:246-258,366-369`: products summed, a bias, `tanh` or `silu` |
//! | `metis_pick`    | `:321-356`: the experts, their weights, what they leave      |
//! | `metis_history` | `:360`: the routing history                                  |
//! | `metis_diff`    | `:366`: what the pass changed                                |
//! | `metis_cont`    | `:373-384`: the continuation                                 |

use objc2_metal::MTLComputeCommandEncoder;

use crate::bind::{bind, elementwise, f, row_threads, size, u, At, Dev, Enc};
use crate::dispatch::dispatch_counted;
use crate::gpu::{ensure_pipeline, MetalError};
use crate::score_order::{argsort_ties, bind_ties, score_key_msl};

const METIS16_KERNEL_SRC: &str = concat!(
    score_key_msl!(),
    rounded_msl!(),
    row_order_msl!(),
    r#"
static inline float metis_sigmoid(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// `key * (query + bias)` in the order of kernel_mul_mv_f32_f32_short below 32,
// and then of kernel_mul_mv_f32_f32_4: a lane takes sixteen by fours, and one
// each of what is past the last 32.
static inline float metis_asked(
    device const float* key,
    device const float* query,
    device const float* bias,
    uint m,
    uint lane
) {
    float sum = 0.0f;
    if (m < 32u) {
        for (uint c = 0u; c < m; ++c) sum += key[c] * added(query[c], bias[c]);
        return sum;
    }
    const uint whole = m % 4u == 0u ? m / 32u * 32u : 0u;
    for (uint at = lane * 16u; at < whole; at += 512u) {
        float part = 0.0f;
        for (uint i = at; i < at + 16u; i += 4u) {
            float4 x, y;
            for (uint j = 0u; j < 4u; ++j) {
                x[j] = key[i + j];
                y[j] = added(query[i + j], bias[i + j]);
            }
            part += dot(x, y);
        }
        sum += part;
    }
    for (uint c = whole + lane; c < m; c += 32u) sum += key[c] * added(query[c], bias[c]);
    return simd_sum(sum);
}

// The mean over the streams: `x` is `[n][s][d]`, `out` `[n][d]`.
kernel void metis_mean(
    device const float* x [[buffer(0)]],
    device float* out [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant uint& s [[buffer(3)]],
    constant uint& d [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * d) return;
    device const float* at = x + (size_t)(i / d) * s * d + i % d;
    float sum = 0.0f;
    for (uint k = 0u; k < s; ++k) sum += at[k * d];
    out[i] = sum / float(s);
}

// Stream `dst` becomes every stream `src` times `mix[dst + s * src]`, and
// `out * write[dst]` is added to that. `table` is `[read | write | mix]`, of
// 8 streams at most. A thread owns one element of all.
kernel void metis_write(
    device float* x [[buffer(0)]],
    device const float* out [[buffer(1)]],
    device const float* table [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& s [[buffer(4)]],
    constant uint& d [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * d) return;
    device float* at = x + (size_t)(i / d) * s * d + i % d;
    float was[8];
    for (uint k = 0u; k < s; ++k) was[k] = at[k * d];
    for (uint dst = 0u; dst < s; ++dst) {
        float mixed = 0.0f;
        for (uint src = 0u; src < s; ++src) mixed += table[(2u + src) * s + dst] * was[src];
        at[dst * d] = added(mixed, rounded(table[s + dst], out[i]));
    }
}

// `x` is `[n][s][d]`, `emb` `[n][d]`, `starts` `[s][d]`.
kernel void metis_start(
    device const float* emb [[buffer(0)]],
    device const float* starts [[buffer(1)]],
    device float* x [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& s [[buffer(4)]],
    constant uint& d [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * s * d) return;
    const uint at = i % (s * d);
    x[i] = emb[(size_t)(i / (s * d)) * d + at % d] + starts[at];
}

kernel void metis_qkv(
    device const float* fused [[buffer(0)]],
    device const float* low [[buffer(1)]],
    device float* q [[buffer(2)]],
    device float* k [[buffer(3)]],
    device float* v [[buffer(4)]],
    constant uint& n [[buffer(5)]],
    constant uint& nq [[buffer(6)]],
    constant uint& nk [[buffer(7)]],
    constant float& gate [[buffer(8)]],
    uint i [[thread_position_in_grid]]
) {
    const uint width = nq + 2u * nk;
    if (i >= n * width) return;
    const size_t t = i / width;
    const uint c = i % width;
    const float x = added(fused[i], rounded(low[i], gate));
    if (c < nq) {
        q[t * nq + c] = x;
    } else if (c < nq + nk) {
        k[t * nk + (c - nq)] = x;
    } else {
        v[t * nk + (c - nq - nk)] = x;
    }
}

// One threadgroup of one simdgroup a (token, stream). `keys` and `values`
// are `[n][stride][m]`, of which the first `held` entries are there.
kernel void metis_find(
    device const float* q [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* keys [[buffer(2)]],
    device const float* values [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& s [[buffer(5)]],
    constant uint& m [[buffer(6)]],
    constant uint& stride [[buffer(7)]],
    constant uint& held [[buffer(8)]],
    constant float& scale [[buffer(9)]],
    uint row [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    threadgroup float* share [[threadgroup(0)]]
) {
    const size_t bank = (size_t)(row / s) * stride * m;
    device const float* query = q + (size_t)row * m;
    float most = -INFINITY;
    for (uint e = 0u; e < held; ++e) {
        device const float* key = keys + bank + (size_t)e * m;
        const float score = metis_asked(key, query, bias, m, lane);
        most = max(most, score * scale);
        if (lane == 0u) share[e] = score;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float part = 1.0f / softmax_sum(share, held, scale, most, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < held; e += 32u) share[e] = rounded(softmax_term(share[e], scale, most, held), part);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint c = lane; c < m; c += 32u) {
        float sum = 0.0f;
        for (uint e = 0u; e < held; ++e) {
            sum += values[bank + (size_t)e * m + c] * share[e];
        }
        out[(size_t)row * m + c] = sum;
    }
}

// One threadgroup a (token, stream): `found += bias`, and
// `x += found * sigmoid(sum(x * gate) + gate_b)`, the sum by fours as
// kernel_sum_rows_f32_f32_4 has it, or by one where `d` is no multiple.
kernel void metis_blend(
    device float* x [[buffer(0)]],
    device float* found [[buffer(1)]],
    device const float* bias [[buffer(2)]],
    device const float* gate [[buffer(3)]],
    device const float* gate_b [[buffer(4)]],
    constant uint& s [[buffer(5)]],
    constant uint& d [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]
) {
    threadgroup float4 part[32];
    const uint stream = row % s;
    device float* at = x + (size_t)row * d;
    device float* add = found + (size_t)row * d;
    device const float* w = gate + (size_t)stream * d;
    const uint wide = d % 4u == 0u ? 4u : 1u;
    float4 sum = 0.0f;
    for (uint i = tid; i < d / wide; i += tg) {
        float4 x = 0.0f;
        for (uint j = 0u; j < wide; ++j) x[j] = rounded(at[i * wide + j], w[i * wide + j]);
        sum += x;
    }
    sum = simd_sum(sum);
    if (lane == 0u) part[sg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    sum = simd_sum(lane < n_sg ? part[lane] : float4(0.0f));
    const float open = metis_sigmoid(added(sum[0] + sum[1] + sum[2] + sum[3], gate_b[stream]));
    for (uint c = tid; c < d; c += tg) {
        const float v = added(add[c], bias[c]);
        add[c] = v;
        at[c] = added(at[c], rounded(v, open));
    }
}

// `out[t][c] = act(a + b + c + d + bias)`, of the four those whose bit
// `has` holds, each `[n][w]`. A row of `out` is `stride` floats.
kernel void metis_join(
    device const float* a [[buffer(0)]],
    device const float* b [[buffer(1)]],
    device const float* c [[buffer(2)]],
    device const float* d [[buffer(3)]],
    device const float* bias [[buffer(4)]],
    device float* out [[buffer(5)]],
    constant uint& n [[buffer(6)]],
    constant uint& w [[buffer(7)]],
    constant uint& stride [[buffer(8)]],
    constant uint& has [[buffer(9)]],
    constant uint& act [[buffer(10)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * w) return;
    float x = a[i];
    if ((has & 2u) != 0u) x = added(x, b[i]);
    if ((has & 4u) != 0u) x = added(x, c[i]);
    if ((has & 8u) != 0u) x = added(x, d[i]);
    x = added(x, bias[i % w]);
    if (act == 1u) x = precise::tanh(x);
    if (act == 2u) x = x / (1.0f + exp(-x));
    out[(size_t)(i / w) * stride + i % w] = x;
}

// One threadgroup of one simdgroup a token. `ids` are the `used` best of
// logits and `bias`, `weights` their softmax without `bias`.
// A row of `meta` is the chosen experts' `identity` rows by their weights,
// then the entropy and the largest term of the softmax over every expert, and
// one more float, which is not written.
kernel void metis_pick(
    device const float* logits [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* identity [[buffer(2)]],
    device int* ids [[buffer(3)]],
    device float* weights [[buffer(4)]],
    device float* meta [[buffer(5)]],
    constant uint& experts [[buffer(6)]],
    constant uint& used [[buffer(7)]],
    constant uint& route [[buffer(8)]],
    constant uint& block [[buffer(9)]],
    uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    threadgroup float* scores [[threadgroup(0)]],
    threadgroup uint* order [[threadgroup(1)]]
) {
    device const float* row = logits + (size_t)t * experts;
    device int* id = ids + (size_t)t * used;
    device float* weight = weights + (size_t)t * used;
    device float* left = meta + (size_t)t * (route + 3u);
    float top = -INFINITY;
    for (uint i = lane; i < experts; i += 32u) {
        scores[i] = row[i] + bias[i];
        top = max(top, row[i]);
    }
    top = simd_max(top);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    moe_sorted_top(scores, order, experts, used, block, lane, id);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    float most = -INFINITY;
    for (uint i = lane; i < used; i += 32u) {
        scores[i] = row[id[i]];
        most = max(most, scores[i]);
    }
    most = simd_max(most);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float share = 1.0f / softmax_sum(scores, used, 1.0f, most, lane);
    for (uint i = lane; i < used; i += 32u) weight[i] = rounded(exp(scores[i] - most), share);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);
    for (uint c = lane; c < route; c += 32u) {
        float sum = 0.0f;
        for (uint i = 0u; i < used; ++i) {
            sum += identity[(size_t)id[i] * route + c] * weight[i];
        }
        left[c] = sum;
    }

    const float part = 1.0f / softmax_sum(row, experts, 1.0f, top, lane);
    float best = 0.0f;
    for (uint i = lane; i < experts; i += 32u) {
        const float p = rounded(exp(row[i] - top), part);
        scores[i] = rounded(p, log(clamp(p, 1.0e-9f, 1.0f)));
        best = max(best, p);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float entropy = row_sum(scores, experts, lane);
    best = simd_max(best);
    if (lane == 0u) {
        left[route] = -entropy;
        left[route + 1u] = best;
    }
}

// `summary` is in rows of `stride`. The `first` has no history to halve.
kernel void metis_history(
    device float* history [[buffer(0)]],
    device const float* summary [[buffer(1)]],
    constant uint& n [[buffer(2)]],
    constant uint& w [[buffer(3)]],
    constant uint& stride [[buffer(4)]],
    constant uint& first [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    if (i >= n * w) return;
    const float now = summary[(size_t)(i / w) * stride + i % w] * 0.5f;
    history[i] = first != 0u ? now : history[i] * 0.5f + now;
}

kernel void metis_diff(
    device const float* now [[buffer(0)]],
    device const float* before [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& len [[buffer(3)]],
    uint i [[thread_position_in_grid]]
) {
    if (i < len) out[i] = now[i] - before[i];
}

// One threadgroup a token. The squares are summed as `metis_blend` sums.
kernel void metis_cont(
    device const float* logit [[buffer(0)]],
    device const float* bias [[buffer(1)]],
    device const float* state [[buffer(2)]],
    device const float* diff [[buffer(3)]],
    device float* out [[buffer(4)]],
    constant uint& d [[buffer(5)]],
    constant float& limit [[buffer(6)]],
    uint t [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint n_sg [[simdgroups_per_threadgroup]]
) {
    threadgroup float4 part[2][32];
    const uint wide = d % 4u == 0u ? 4u : 1u;
    float rms[2];
    for (uint of = 0u; of < 2u; ++of) {
        device const float* row = (of == 0u ? state : diff) + (size_t)t * d;
        float4 sum = 0.0f;
        for (uint i = tid; i < d / wide; i += tg) {
            float4 x = 0.0f;
            for (uint j = 0u; j < wide; ++j) x[j] = rounded(row[i * wide + j], row[i * wide + j]);
            sum += x;
        }
        sum = simd_sum(sum);
        if (lane == 0u) part[of][sg] = sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        sum = simd_sum(lane < n_sg ? part[of][lane] : float4(0.0f));
        rms[of] = sqrt((sum[0] + sum[1] + sum[2] + sum[3]) / float(d));
    }
    if (tid != 0u) return;
    const float moved = precise::tanh(rms[1] / max(rms[0], 1.0e-6f));
    const float x = added(added(logit[t], bias[0]), added(moved, -0.5f));
    out[t] = metis_sigmoid(clamp(x, -limit, limit));
}
"#
);

fn pipe(enc: &Enc, dev: &Dev, name: &'static str) -> Result<(), MetalError> {
    let p = ensure_pipeline(dev, METIS16_KERNEL_SRC, name)?;
    enc.setComputePipelineState(&p.0);
    Ok(())
}

/// Room for `floats` in the threadgroup's memory 0.
fn room(enc: &Enc, floats: usize) {
    // SAFETY: a length in bytes, a multiple of 16.
    unsafe {
        enc.setThreadgroupMemoryLength_atIndex((floats * 4).next_multiple_of(16), 0);
    }
}

/// `[x, out]` of `n` tokens, `shape` the streams and their width.
pub(super) fn encode_mean(
    enc: &Enc,
    dev: &Dev,
    bufs: [At<'_>; 2],
    n: usize,
    (s, d): (usize, usize),
) -> Result<(), MetalError> {
    pipe(enc, dev, "metis_mean")?;
    bind(enc, &bufs, &[u(n), u(s), u(d)]);
    elementwise(enc, n * d);
    Ok(())
}

/// `[x, out, table]`, `table` one pass' `[read | write | mix]`. Of
/// [`MOST_STREAMS`](crate::streams::MOST_STREAMS) at most, which the run checks.
pub(super) fn encode_write(
    enc: &Enc,
    dev: &Dev,
    bufs: [At<'_>; 3],
    n: usize,
    (s, d): (usize, usize),
) -> Result<(), MetalError> {
    pipe(enc, dev, "metis_write")?;
    bind(enc, &bufs, &[u(n), u(s), u(d)]);
    elementwise(enc, n * d);
    Ok(())
}

/// `metis_start` over `n` tokens of `(streams, channels)`.
pub(crate) fn encode_start(
    enc: &Enc,
    dev: &Dev,
    [emb, starts, x]: [At<'_>; 3],
    n: usize,
    (s, d): (usize, usize),
) -> Result<(), MetalError> {
    pipe(enc, dev, "metis_start")?;
    bind(enc, &[emb, starts, x], &[u(n), u(s), u(d)]);
    elementwise(enc, n * s * d);
    Ok(())
}

/// `metis_qkv`: `fused + low * gate` cut into rows of `nq`, `nk` and `nk`.
pub(crate) fn encode_qkv(
    enc: &Enc,
    dev: &Dev,
    [fused, low]: [At<'_>; 2],
    [q, k, v]: [At<'_>; 3],
    n: usize,
    (nq, nk): (usize, usize),
    gate: f32,
) -> Result<(), MetalError> {
    pipe(enc, dev, "metis_qkv")?;
    let consts = [u(n), u(nq), u(nk), f(gate)];
    bind(enc, &[fused, low, q, k, v], &consts);
    elementwise(enc, n * (nq + 2 * nk));
    Ok(())
}

/// The entries of a batch's tokens, `[n][room][width]` keys and values.
#[derive(Clone, Copy)]
pub(crate) struct Bank<'b> {
    pub keys: At<'b>,
    pub values: At<'b>,
    pub width: usize,
    pub room: usize,
    /// Entries a token has.
    pub held: usize,
}

/// `metis_find`: what each of `n` tokens' `s` queries, `bias` still to be
/// added, finds among the entries.
pub(crate) fn encode_find(
    enc: &Enc,
    dev: &Dev,
    [q, bias, out]: [At<'_>; 3],
    bank: Bank<'_>,
    n: usize,
    s: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "metis_find")?;
    let m = bank.width;
    let scale = f(1.0 / (m as f32).sqrt());
    bind(
        enc,
        &[q, bias, bank.keys, bank.values, out],
        &[u(s), u(m), u(bank.room), u(bank.held), scale],
    );
    room(enc, bank.held);
    dispatch_counted(enc, size(n * s, 1), size(32, 1));
    Ok(())
}

/// `metis_blend`: the streams `x` and what each found, `[n][s][d]` both,
/// with the bias of the one and the gate and its bias of the other.
pub(crate) fn encode_blend(
    enc: &Enc,
    dev: &Dev,
    [x, found]: [At<'_>; 2],
    [bias, gate, gate_b]: [At<'_>; 3],
    n: usize,
    (s, d): (usize, usize),
) -> Result<(), MetalError> {
    pipe(enc, dev, "metis_blend")?;
    bind(enc, &[x, found, bias, gate, gate_b], &[u(s), u(d)]);
    dispatch_counted(enc, size(n * s, 1), size(row_threads(d), 1));
    Ok(())
}

/// What a sum of products goes through.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) enum Act {
    None,
    Tanh,
    Silu,
}

/// `metis_join`: `n` rows of `w`, `terms` summed with `bias` and through
/// `act`, into rows of `out` that are `stride` apart.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_join(
    enc: &Enc,
    dev: &Dev,
    terms: [Option<At<'_>>; 4],
    bias: At<'_>,
    (out, stride): (At<'_>, usize),
    n: usize,
    w: usize,
    act: Act,
) -> Result<(), MetalError> {
    let first = terms[0].ok_or(MetalError::Unsupported("a sum without its first term"))?;
    pipe(enc, dev, "metis_join")?;
    let has = (0..4).filter(|i| terms[*i].is_some()).map(|i| 1usize << i);
    // The kernel does not read a term that is not there.
    let [a, b, c, d] = terms.map(|t| t.unwrap_or(first));
    let act = match act {
        Act::None => 0,
        Act::Tanh => 1,
        Act::Silu => 2,
    };
    let consts = [u(n), u(w), u(stride), u(has.sum()), u(act)];
    bind(enc, &[a, b, c, d, bias, out], &consts);
    elementwise(enc, n * w);
    Ok(())
}

/// What `metis_pick` reads beside the logits.
pub(crate) struct Choice<'b> {
    pub selection_bias: At<'b>,
    /// `[experts][route]`.
    pub identity: At<'b>,
    pub experts: usize,
    pub used: usize,
    pub route: usize,
}

/// `metis_pick` over `n` tokens' logits: into `[ids, weights, meta]`. Equal
/// scores go as ggml-metal's argsort leaves them: it fuses `build_moe_ffn`'s
/// own selection alone, and this one is made outside it.
pub(crate) fn encode_pick(
    enc: &Enc,
    dev: &Dev,
    logits: At<'_>,
    by: Choice<'_>,
    [ids, weights, meta]: [At<'_>; 3],
    n: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "metis_pick")?;
    let from = [logits, by.selection_bias, by.identity];
    bind(
        enc,
        &[&from[..], &[ids, weights, meta]].concat(),
        &[u(by.experts), u(by.used), u(by.route)],
    );
    room(enc, by.experts);
    bind_ties(enc, argsort_ties(dev), by.experts, 9)?;
    dispatch_counted(enc, size(n, 1), size(32, 1));
    Ok(())
}

/// `metis_history` by `n` summaries of `w`, in rows of `stride`.
pub(crate) fn encode_history(
    enc: &Enc,
    dev: &Dev,
    history: At<'_>,
    (summary, stride): (At<'_>, usize),
    n: usize,
    w: usize,
    first: bool,
) -> Result<(), MetalError> {
    pipe(enc, dev, "metis_history")?;
    let consts = [u(n), u(w), u(stride), u(usize::from(first))];
    bind(enc, &[history, summary], &consts);
    elementwise(enc, n * w);
    Ok(())
}

/// `metis_diff`: `now - before` over `len` floats.
pub(crate) fn encode_diff(
    enc: &Enc,
    dev: &Dev,
    [now, before, out]: [At<'_>; 3],
    len: usize,
) -> Result<(), MetalError> {
    pipe(enc, dev, "metis_diff")?;
    bind(enc, &[now, before, out], &[u(len)]);
    elementwise(enc, len);
    Ok(())
}

/// `metis_cont` over `n` tokens' logits, each held within `limit`, with the
/// rows of `state` and `diff`, `[n][d]`.
pub(crate) fn encode_cont(
    enc: &Enc,
    dev: &Dev,
    [logit, bias, state, diff, out]: [At<'_>; 5],
    n: usize,
    d: usize,
    limit: f32,
) -> Result<(), MetalError> {
    pipe(enc, dev, "metis_cont")?;
    bind(enc, &[logit, bias, state, diff, out], &[u(d), f(limit)]);
    dispatch_counted(enc, size(n, 1), size(row_threads(d), 1));
    Ok(())
}
