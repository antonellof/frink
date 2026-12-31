//! MSL for one-row decode attention and the narrow prefill kernels.

use super::score::score_msl;

pub(super) const GQA_DECODE_KERNEL_SRC: &str = concat!(
    score_msl!(),
    r#"
// Online-softmax GQA decode (B=1, full causal).
// One threadgroup per query head. V accumulators stay register-local
// through the seq scan (float4 dots/axpy when head_dim % 4 == 0); each
// simdgroup reduces via simd_shuffle_xor, then N_SG partials merge in a
// compact TG footprint O(nsg * head_dim) instead of O(tg * head_dim).
// `tg` must be a multiple of 32 (host enforces). head_dim <= 256.

inline float online_rescale(float m_old, float m_new) {
    // exp(m_old - m_new); 0 when m_old is -inf (empty / inactive partial).
    return (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
}

kernel void gqa_decode(
    device const float* q [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& n_heads [[buffer(4)]],
    constant uint& n_kv_heads [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant uint& seq_len [[buffer(7)]],
    constant uint& kv_start [[buffer(8)]],
    constant ScoreArgs& score_args [[buffer(9)]],
    device const float* sinks [[buffer(10)]],
    constant uint& has_sinks [[buffer(11)]],
    uint h [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg [[threads_per_threadgroup]],
    threadgroup float* shared [[threadgroup(0)]]
) {
    if (h >= n_heads || seq_len == 0u) return;

    constexpr uint MAX_D = 256u;
    constexpr uint NW = 32u;
    const uint nsg = tg / NW;
    const uint tiisg = tid % NW;
    const uint sgitg = tid / NW;

    // Compact layout after per-SG reduce: m[nsg] | s[nsg] | acc[nsg * head_dim]
    threadgroup float* m_sh = shared;
    threadgroup float* s_sh = shared + nsg;
    threadgroup float* acc_base = shared + 2u * nsg;

    uint group_size = n_heads / max(n_kv_heads, 1u);
    uint kv_h = h / max(group_size, 1u);
    const float scale = score_args.scale;
    const float softcap = score_args.softcap;
    device const float* q_h = q + h * head_dim;

    float m = -INFINITY;
    float s = 0.0f;
    float my_acc[MAX_D];
    for (uint d = 0; d < head_dim; d++) {
        my_acc[d] = 0.0f;
    }

    const bool vec4 = (head_dim & 3u) == 0u;
    // kv_start > 0 = sliding-window attention: only positions
    // [kv_start, seq_len) are visible (Gemma-style SWA).
    for (uint t = kv_start + tid; t < seq_len; t += tg) {
        device const half* k_t =
            k_cache + (t * n_kv_heads + kv_h) * head_dim;
        float dot = 0.0f;
        if (vec4) {
            float4 acc4 = float4(0.0f);
            for (uint d = 0; d < head_dim; d += 4u) {
                acc4 += load_query(
                    float4(q_h[d], q_h[d + 1u], q_h[d + 2u], q_h[d + 3u]), score_args)
                    * float4(
                        float(k_t[d]), float(k_t[d + 1u]), float(k_t[d + 2u]), float(k_t[d + 3u]));
            }
            dot = acc4[0] + acc4[1] + acc4[2] + acc4[3];
        } else {
            for (uint d = 0; d < head_dim; d++) {
                dot += load_query(q_h[d], score_args) * float(k_t[d]);
            }
        }
        float score = dot * scale;
        if (softcap > 0.0f) {
            score = softcap * tanh(score / softcap);
        }
        float m2 = max(m, score);
        float a = online_rescale(m, m2);
        float b = exp(score - m2);
        s = s * a + b;
        device const half* v_t =
            v_cache + (t * n_kv_heads + kv_h) * head_dim;
        if (vec4) {
            for (uint d = 0; d < head_dim; d += 4u) {
                my_acc[d] = my_acc[d] * a + b * float(v_t[d]);
                my_acc[d + 1u] = my_acc[d + 1u] * a + b * float(v_t[d + 1u]);
                my_acc[d + 2u] = my_acc[d + 2u] * a + b * float(v_t[d + 2u]);
                my_acc[d + 3u] = my_acc[d + 3u] * a + b * float(v_t[d + 3u]);
            }
        } else {
            for (uint d = 0; d < head_dim; d++) {
                my_acc[d] = my_acc[d] * a + b * float(v_t[d]);
            }
        }
        m = m2;
    }

    // Intra-simdgroup butterfly reduce (no TG traffic).
    for (ushort offset = ushort(NW >> 1); offset > 0u; offset >>= 1) {
        float m_o = simd_shuffle_xor(m, offset);
        float s_o = simd_shuffle_xor(s, offset);
        float m_new = max(m, m_o);
        float a = online_rescale(m, m_new);
        float a_o = online_rescale(m_o, m_new);
        s = s * a + s_o * a_o;
        for (uint d = 0; d < head_dim; d++) {
            float ao = simd_shuffle_xor(my_acc[d], offset);
            my_acc[d] = my_acc[d] * a + ao * a_o;
        }
        m = m_new;
    }

    if (tiisg == 0u) {
        m_sh[sgitg] = m;
        s_sh[sgitg] = s;
        threadgroup float* slot = acc_base + sgitg * head_dim;
        for (uint d = 0; d < head_dim; d++) {
            slot[d] = my_acc[d];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Cross-SG tree reduce over nsg << tg partials.
    for (uint stride = nsg >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            uint other = tid + stride;
            float m1 = m_sh[tid];
            float m2 = m_sh[other];
            float s1 = s_sh[tid];
            float s2 = s_sh[other];
            float m_new = max(m1, m2);
            float a1 = online_rescale(m1, m_new);
            float a2 = online_rescale(m2, m_new);
            m_sh[tid] = m_new;
            s_sh[tid] = s1 * a1 + s2 * a2;
            threadgroup float* acc1 = acc_base + tid * head_dim;
            threadgroup float* acc2 = acc_base + other * head_dim;
            for (uint d = 0; d < head_dim; d++) {
                acc1[d] = acc1[d] * a1 + acc2[d] * a2;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Attention sink: see the FA-vec kernels.
    float S_f = s_sh[0];
    float a_f = 1.0f;
    if (has_sinks != 0u) {
        const float s_k = sinks[h];
        const float M_f = max(m_sh[0], s_k);
        a_f = (m_sh[0] == -INFINITY) ? 0.0f : exp(m_sh[0] - M_f);
        S_f = S_f * a_f + exp(s_k - M_f);
    }
    float inv_s = (S_f == 0.0f) ? 0.0f : (a_f / S_f);
    threadgroup float* acc0 = acc_base;
    for (uint d = tid; d < head_dim; d += tg) {
        out[h * head_dim + d] = acc0[d] * inv_s;
    }
}
"#
);

/// FA-vec multi-query causal prefill for head_dim **64 / 96 / 128**, f16
/// KV, C=32. One TG per `(head, query_token)`; same tile/merge as decode
/// FA-vec, but each query `qi` attends only over `[0 ..= kv_prefix_len + qi]`.
///
/// One body, three entry points. Only 128 existed before, which meant
/// every d=64 model (SmolLM2, TinyLlama, Llama-3.2-1B, Qwen2.5-0.5B) ran
/// the legacy `gqa_prefill` kernel instead. That kernel keeps a
/// *per-thread* accumulator in threadgroup memory — `tg * head_dim`
/// floats, ~27 KB at 108 threads — which caps occupancy at roughly one
/// threadgroup per core. This one needs `D + nsg*(C+D)` floats, 3.3 KB at
/// d=64. Profiling SmolLM2 metal `pp512` put 62% of prefill inside that
/// legacy kernel's `waitUntilCompleted`.
///
/// `D4 = D/4` is how many float4 lanes carry the query and the output.
/// At d=128 that is exactly the 32-lane simdgroup; at d=64 and d=96 it is
/// fewer, so the lanes above `D4` sit out the dot product and the
/// accumulator updates. They still participate in `simd_sum`/`simd_max`,
/// which is what makes the masking safe rather than merely lucky.
macro_rules! gqa_prefill_fa_vec_src {
    ($name:literal, $d:literal) => {
        concat!(
            score_msl!(),
            r#"
kernel void "#,
            $name,
            r#"(
    device const float* q [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& n_heads [[buffer(4)]],
    constant uint& n_kv_heads [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant uint& n_q [[buffer(7)]],
    constant uint& kv_prefix_len [[buffer(8)]],
    constant ScoreArgs& score_args [[buffer(9)]],
    device const float* sinks [[buffer(10)]],
    constant uint& has_sinks [[buffer(11)]],
    constant uint& window [[buffer(12)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid_tg [[thread_position_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]],
    threadgroup float* shared [[threadgroup(0)]]
) {
    constexpr uint D = "#,
            $d,
            r#"u;
    constexpr uint D4 = D / 4u;
    constexpr uint C = 32u;
    constexpr uint NW = 32u;
    constexpr uint SG_F = C + D;

    uint h = tgpig.x;
    uint qi = tgpig.y;
    if (h >= n_heads || qi >= n_q || head_dim != D) return;

    uint causal_len = kv_prefix_len + qi + 1u;
    if (causal_len == 0u) return;
    // Sliding window (`window > 0`): llama `is_masked_swa`, STANDARD, masks
    // key p when (kv_prefix_len + qi) - p >= window, so the first visible
    // key is causal_len - window. Chunks start on a C boundary below it.
    const uint kv_lo = (window > 0u && causal_len > window) ? causal_len - window : 0u;
    const uint kv_lo_c = (kv_lo / C) * C;

    uint tid = tid_tg.x;
    uint tg = tg_size.x;
    const uint tiisg = tid % NW;
    const uint sgitg = tid / NW;
    const uint nsg = tg / NW;
    const bool own = tiisg < D4;

    threadgroup float4* sq4 = (threadgroup float4*)shared;
    threadgroup float* ss = shared + D + sgitg * SG_F;
    threadgroup float4* so4 = (threadgroup float4*)(ss + C);

    uint group_size = n_heads / max(n_kv_heads, 1u);
    uint kv_h = h / max(group_size, 1u);
    const float scale = score_args.scale;
    const float softcap = score_args.softcap;

    device const float4* q4 = (device const float4*)(q + (qi * n_heads + h) * D);
    for (uint i = tid; i < D4; i += tg) {
        sq4[i] = load_query(q4[i], score_args);
    }
    if (own) {
        so4[tiisg] = float4(0.0f);
    }
    ss[tiisg] = 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float S = 0.0f;
    float M = -INFINITY;

    for (uint ic0 = sgitg; ; ic0 += nsg) {
        uint ic = kv_lo_c + ic0 * C;
        if (ic >= causal_len) break;
        uint chunk = min(C, causal_len - ic);

        float scores[C];
        for (uint cc = 0; cc < C; cc++) {
            scores[cc] = -INFINITY;
        }
        // Keys below the window keep -INFINITY: P = 0, no P·V share.
        for (uint cc = (ic < kv_lo) ? kv_lo - ic : 0u; cc < chunk; cc++) {
            device const half4* k4 =
                (device const half4*)(k_cache + ((ic + cc) * n_kv_heads + kv_h) * D);
            float partial = own ? dot(sq4[tiisg], float4(k4[tiisg])) : 0.0f;
            float sc = simd_sum(partial) * scale;
            if (softcap > 0.0f) {
                sc = softcap * tanh(sc / softcap);
            }
            scores[cc] = sc;
        }

        float s_lane = (tiisg < chunk) ? scores[tiisg] : -INFINITY;
        float M2 = simd_max(max(M, s_lane));
        float ms = (M == -INFINITY) ? 0.0f : exp(M - M2);
        float vs = (s_lane == -INFINITY) ? 0.0f : exp(s_lane - M2);
        S = S * ms + simd_sum(vs);
        ss[tiisg] = vs;
        if (own) {
            so4[tiisg] *= ms;
        }
        M = M2;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (own) {
            float4 lo = float4(0.0f);
            for (uint cc = 0; cc < chunk; cc++) {
                device const half4* v4 =
                    (device const half4*)(v_cache + ((ic + cc) * n_kv_heads + kv_h) * D);
                lo += float4(v4[tiisg]) * ss[cc];
            }
            so4[tiisg] += lo;
        }
    }

    if (tiisg == 0u) {
        ss[0] = S;
        ss[1] = M;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = nsg >> 1; r > 0u; r >>= 1) {
        if (sgitg < r) {
            threadgroup float* ss0 = shared + D + sgitg * SG_F;
            threadgroup float* ss1 = shared + D + (sgitg + r) * SG_F;
            threadgroup float4* so0 = (threadgroup float4*)(ss0 + C);
            threadgroup float4* so1 = (threadgroup float4*)(ss1 + C);
            float S0 = ss0[0];
            float S1 = ss1[0];
            float M0 = ss0[1];
            float M1 = ss1[1];
            float Mn = max(M0, M1);
            float a0 = (M0 == -INFINITY) ? 0.0f : exp(M0 - Mn);
            float a1 = (M1 == -INFINITY) ? 0.0f : exp(M1 - Mn);
            if (tiisg == 0u) {
                ss0[0] = S0 * a0 + S1 * a1;
                ss0[1] = Mn;
            }
            if (own) {
                so0[tiisg] = so0[tiisg] * a0 + so1[tiisg] * a1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sgitg == 0u && own) {
        threadgroup float* ss0 = shared + D;
        threadgroup float4* so0 = (threadgroup float4*)(ss0 + C);
        // gpt-oss's attention sink: one more logit in the denominator
        // with no value, so it only rescales (llama `fa_vec_common`).
        float S_f = ss0[0];
        float a_f = 1.0f;
        if (has_sinks != 0u) {
            const float s_k = sinks[h];
            const float M_f = max(ss0[1], s_k);
            a_f = (ss0[1] == -INFINITY) ? 0.0f : exp(ss0[1] - M_f);
            S_f = S_f * a_f + exp(s_k - M_f);
        }
        float inv = (S_f == 0.0f) ? 0.0f : (a_f / S_f);
        device float4* out4 = (device float4*)(out + (qi * n_heads + h) * D);
        out4[tiisg] = so0[tiisg] * inv;
    }
}
"#
        )
    };
}

pub(super) const GQA_PREFILL_FA_VEC_KERNEL_SRC: &str =
    gqa_prefill_fa_vec_src!("gqa_prefill_fa_vec", "128");
pub(super) const GQA_PREFILL_FA_VEC_D64_KERNEL_SRC: &str =
    gqa_prefill_fa_vec_src!("gqa_prefill_fa_vec_d64", "64");
pub(super) const GQA_PREFILL_FA_VEC_D96_KERNEL_SRC: &str =
    gqa_prefill_fa_vec_src!("gqa_prefill_fa_vec_d96", "96");

/// llama `kernel_flash_attn_ext` for d=64, ported with **real 8×8 simdgroup
/// MMA** on both Q·Kᵀ and P·V (`ggml-metal.metal`, `kernel_flash_attn_ext_impl`
/// — Q·Kᵀ at :6693-6729, P·V at :6841-6910; d=64 instantiation at :7126).
///
/// Shape is llama's: QN=8 queries and C=64 keys per threadgroup, NSG=4
/// simdgroups, `ss[QN][2C]` scores, `so[QN][64]` accumulator. Its scalar
/// predecessor (deleted with the switch that selected it) had the same
/// *tiling* but computed
/// scores with one `dot`+`simd_sum` per (query,key) inside a single simdgroup
/// with 16 of 32 lanes live — 16 of 128 threads doing arithmetic. Here all
/// four simdgroups run MMA over disjoint 8-key column blocks of `ss`, and P·V
/// runs over disjoint 8-wide column blocks of `so`.
///
/// Two things differ from llama and are load-bearing:
///
/// 1. **Where scale/softcap/mask are applied.** llama has an explicit mask
///    tensor and folds `scale`/`softcap`/`mask` into the online-softmax loop.
///    The predecessor kernel had to fold them into the *score* loop instead,
///    because an earlier version ran them as a separate all-simdgroups pass
///    over shared `ss` slots: a read-modify-write with four readers and four
///    writers and no barrier between them, which double-softcapped whichever
///    slots lost the race (see the comment on the scalar kernel). MMA scores
///    are written by `simdgroup_store`, so that fold is no longer possible —
///    they move back into the softmax loop, which is safe for the reason
///    llama's is: there each `ss` slot has exactly **one** owner
///    (`j = jj*NSG + sgitg` picks disjoint rows per simdgroup, `tiisg` picks
///    disjoint `float2` columns per lane), so the RMW has a single writer.
///    Any future edit must preserve that ownership, not the `sgitg == 0` guard
///    it replaces.
///
/// 2. **Tail handling.** `simdgroup_load` reads a full 8 rows of K/V, so the
///    last partial group of a cache whose length is not a multiple of 8 would
///    read past the end of the buffer. llama pre-pads its KV cache; Frink's
///    is exactly `kv_prefix_len + n_q` rows, so instead the ≤7 leftover rows
///    are staged once into a zero-filled `kpad`/`vpad` tile in threadgroup
///    memory and the MMA reads that. Groups entirely past the cache are
///    skipped: the causal mask forces their `ss` columns to `-INFINITY`
///    (`ic + cc >= kv_valid >= clen`), hence P = 0, hence no P·V contribution.
///
/// Parameterised over the head dim: every shape constant below is derived from
/// `D`, so the same body serves d=64, d=128 and d=256.
///
/// The three places that touch the `so` accumulator row-wise — zero-init,
/// the online-softmax rescale, and the epilogue — walk it with llama's lane
/// loop `for (i = tiisg; i < D4; i += NW)` (`ggml-metal.metal:6529-6535`,
/// `:6826-6838`, `:7024-7034`). Below `D4 <= NW` that loop runs exactly one
/// iteration on exactly the lanes the previous `own = tiisg < D4` guard
/// selected, with the same index, so d=64 and d=128 are unchanged; at d=256
/// (`D4 == 64`) it is what lets one lane carry two `float4` columns.
///
/// Remaining shape constraints: `D % 16 == 0`, because the Q·Kᵀ loop walks the
/// head 16 columns at a time as a pair of 8×8 MMAs; `(D/8) % NSG == 0`, so the
/// P·V output blocks partition evenly across simdgroups; and threadgroup
/// memory `(2·QN·D + QN·SH)·4 + 4·8·D` bytes, which is 28 KiB at d=256 and so
/// the last width that fits Apple's 32 KiB limit at this tiling.
macro_rules! gqa_prefill_fa_ext_mma_src {
    ($name:literal, $d:literal) => {
        concat!(
            score_msl!(),
            r#"
kernel void "#,
            $name,
            r#"(
    device const float* q [[buffer(0)]],
    device const half* k_cache [[buffer(1)]],
    device const half* v_cache [[buffer(2)]],
    device float* out [[buffer(3)]],
    constant uint& n_heads [[buffer(4)]],
    constant uint& n_kv_heads [[buffer(5)]],
    constant uint& head_dim [[buffer(6)]],
    constant uint& n_q [[buffer(7)]],
    constant uint& kv_prefix_len [[buffer(8)]],
    constant ScoreArgs& score_args [[buffer(9)]],
    device const float* sinks [[buffer(10)]],
    constant uint& has_sinks [[buffer(11)]],
    constant uint& window [[buffer(12)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    ushort tiisg [[thread_index_in_simdgroup]],
    ushort sgitg [[simdgroup_index_in_threadgroup]],
    threadgroup float* shared [[threadgroup(0)]]
) {
    constexpr uint D = "#,
            $d,
            r#"u;          // DK == DV == PV
    constexpr uint D4 = D / 4u;      // output float4 columns == owning lanes
    constexpr uint D8 = D / 8u;      // D / 8: 8-wide MMA steps along the head
    constexpr uint QN = 8u;          // queries per threadgroup
    constexpr uint C = 64u;          // keys per threadgroup chunk
    constexpr uint NW = 32u;
    constexpr uint NSG = 4u;
    constexpr uint NQ = QN / NSG;    // softmax rows per simdgroup
    constexpr uint SH = 2u * C;      // ss row stride
    constexpr uint CB = C / 8u;      // 8-key blocks per chunk
    constexpr uint NC = CB / NSG;    // score blocks per simdgroup
    constexpr uint NO = D8 / NSG;    // output column blocks per simdgroup

    const uint h = tgpig.x;
    const uint qi0 = tgpig.y * QN;
    if (h >= n_heads || qi0 >= n_q || head_dim != D) return;

    const uint group_size = n_heads / max(n_kv_heads, 1u);
    const uint kv_h = h / max(group_size, 1u);
    const uint kv_stride = n_kv_heads * D;
    const float scale = score_args.scale;
    const float softcap = score_args.softcap;
    const uint n_local = min(QN, n_q - qi0);

    // sq[QN,D] f32 | so[QN,D] f32 | ss[QN,SH] f32 | kpad[8,D] f16 | vpad[8,D] f16
    threadgroup float* sq = shared;
    threadgroup float* so = shared + QN * D;
    threadgroup float* ss = shared + 2u * QN * D;
    threadgroup half* kpad = (threadgroup half*)(shared + 2u * QN * D + QN * SH);
    threadgroup half* vpad = kpad + 8u * D;

    // Rows of K/V that physically exist, and the 8-row-aligned prefix of them
    // that `simdgroup_load` may read straight out of device memory.
    const uint kv_valid = kv_prefix_len + n_q;
    const uint kv_full = (kv_valid / 8u) * 8u;
    const uint kv_rem = kv_valid - kv_full;

    for (uint j = 0u; j < QN; j++) {
        const uint gqi = qi0 + j;
        threadgroup float4* sq4 = (threadgroup float4*)(sq + j * D);
        if (gqi < n_q) {
            device const float4* q4 =
                (device const float4*)(q + (gqi * n_heads + h) * D);
            for (uint i = tiisg; i < D4; i += NW) sq4[i] = load_query(q4[i], score_args);
        } else {
            // Zero query rows: their MMA scores are 0, the softmax skips them,
            // and nothing reads their `so` rows back out.
            for (uint i = tiisg; i < D4; i += NW) sq4[i] = float4(0.0f);
        }
        threadgroup float4* so4 = (threadgroup float4*)(so + j * D);
        for (uint i = tiisg; i < D4; i += NW) so4[i] = float4(0.0f);
    }

    if (kv_rem > 0u) {
        const uint tid = uint(sgitg) * NW + uint(tiisg);
        for (uint idx = tid; idx < 8u * D; idx += NSG * NW) {
            const uint r = idx / D;
            const uint c = idx - r * D;
            half kk = (half)0.0f;
            half vv = (half)0.0f;
            if (r < kv_rem) {
                const uint base = (kv_full + r) * kv_stride + kv_h * D + c;
                kk = k_cache[base];
                vv = v_cache[base];
            }
            kpad[idx] = kk;
            vpad[idx] = vv;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float S[NQ];
    float M[NQ];
    for (uint jj = 0u; jj < NQ; jj++) {
        S[jj] = 0.0f;
        M[jj] = -INFINITY;
    }

    uint max_causal = 0u;
    for (uint j = 0u; j < n_local; j++) {
        max_causal = max(max_causal, kv_prefix_len + qi0 + j + 1u);
    }
    if (max_causal == 0u) return;
    // Sliding window (`window > 0`, llama `is_masked_swa` STANDARD): row j
    // sees keys [clen - window, clen). The tile's first query has the
    // lowest bound, so chunks start on the C boundary below it.
    const uint clen0 = kv_prefix_len + qi0 + 1u;
    const uint ic_start =
        (window > 0u && clen0 > window) ? ((clen0 - window) / C) * C : 0u;

    for (uint ic0 = 0u; ; ic0++) {
        const uint ic = ic_start + ic0 * C;
        if (ic >= max_causal) break;

        // Q·Kᵀ — 8x8 MMA. Simdgroup `sgitg` owns key blocks
        // {sgitg, sgitg + NSG}, i.e. ss columns [8g, 8g+8): disjoint, so
        // `simdgroup_store` is a single writer per slot.
        for (uint cb = 0u; cb < NC; cb++) {
            const uint g = uint(sgitg) + cb * NSG;
            const uint key0 = ic + 8u * g;
            simdgroup_float8x8 mqk = make_filled_simdgroup_matrix<float, 8>(0.0f);
            if (key0 + 8u <= kv_full) {
                device const half* pk = k_cache + key0 * kv_stride + kv_h * D;
                for (uint i = 0u; i < D8 / 2u; i++) {
                    simdgroup_float8x8 mq0, mq1;
                    simdgroup_half8x8 mk0, mk1;
                    simdgroup_load(mq0, sq + 16u * i, D);
                    simdgroup_load(mq1, sq + 16u * i + 8u, D);
                    // transpose: [key,dim] -> [dim,key]
                    simdgroup_load(mk0, pk + 16u * i, kv_stride, 0, true);
                    simdgroup_load(mk1, pk + 16u * i + 8u, kv_stride, 0, true);
                    simdgroup_multiply_accumulate(mqk, mq0, mk0, mqk);
                    simdgroup_multiply_accumulate(mqk, mq1, mk1, mqk);
                }
            } else if (key0 == kv_full && kv_rem > 0u) {
                threadgroup const half* pk = kpad;
                for (uint i = 0u; i < D8 / 2u; i++) {
                    simdgroup_float8x8 mq0, mq1;
                    simdgroup_half8x8 mk0, mk1;
                    simdgroup_load(mq0, sq + 16u * i, D);
                    simdgroup_load(mq1, sq + 16u * i + 8u, D);
                    simdgroup_load(mk0, pk + 16u * i, D, 0, true);
                    simdgroup_load(mk1, pk + 16u * i + 8u, D, 0, true);
                    simdgroup_multiply_accumulate(mqk, mq0, mk0, mqk);
                    simdgroup_multiply_accumulate(mqk, mq1, mk1, mqk);
                }
            } else {
                // Entirely past the cache: every column here is masked below.
                continue;
            }
            simdgroup_store(mqk, ss + 8u * g, SH, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax. Single-writer per ss slot: row j is owned by one
        // simdgroup, column pair `tiisg` by one lane. scale/softcap/causal
        // mask are applied here, on a value read once and written once.
        for (uint jj = 0u; jj < NQ; jj++) {
            const uint j = jj * NSG + sgitg;
            if (j >= n_local) continue;
            threadgroup float2* ss2 = (threadgroup float2*)(ss + j * SH);
            float2 s2 = ss2[tiisg] * scale;
            if (softcap > 0.0f) s2 = softcap * tanh(s2 / softcap);
            const uint clen = kv_prefix_len + qi0 + j + 1u;
            const uint lo = (window > 0u && clen > window) ? clen - window : 0u;
            const uint c0 = ic + 2u * uint(tiisg);
            // `cc >= chunk` is subsumed: it implies ic+cc >= max_causal >= clen.
            if (c0 >= clen || c0 < lo) s2[0] = -INFINITY;
            if (c0 + 1u >= clen || c0 + 1u < lo) s2[1] = -INFINITY;

            const float m = M[jj];
            M[jj] = simd_max(max(m, max(s2[0], s2[1])));
            const float ms = (m == -INFINITY) ? 0.0f : exp(m - M[jj]);
            const float2 vs2 = float2(
                (s2[0] == -INFINITY) ? 0.0f : exp(s2[0] - M[jj]),
                (s2[1] == -INFINITY) ? 0.0f : exp(s2[1] - M[jj])
            );
            S[jj] = S[jj] * ms + simd_sum(vs2[0] + vs2[1]);
            ss2[tiisg] = vs2;

            threadgroup float4* so4 = (threadgroup float4*)(so + j * D);
            for (uint i = tiisg; i < D4; i += NW) so4[i] *= ms;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O += P·V — 8x8 MMA. Simdgroup `sgitg` owns output columns
        // {8*sgitg + 8*NSG*ii}, disjoint across simdgroups; every simdgroup
        // walks all CB key blocks.
        {
            simdgroup_float8x8 lo[NO];
            for (uint ii = 0u; ii < NO; ii++) {
                simdgroup_load(lo[ii], so + 8u * sgitg + 8u * NSG * ii, D, 0, false);
            }
            for (uint cc = 0u; cc < CB; cc++) {
                const uint key0 = ic + 8u * cc;
                const bool fullblk = (key0 + 8u <= kv_full);
                const bool padblk = (key0 == kv_full) && (kv_rem > 0u);
                if (!fullblk && !padblk) continue;
                simdgroup_float8x8 vs;
                simdgroup_load(vs, ss + 8u * cc, SH, 0, false);
                if (fullblk) {
                    device const half* pv =
                        v_cache + key0 * kv_stride + kv_h * D + 8u * sgitg;
                    for (uint ii = 0u; ii < NO; ii++) {
                        simdgroup_half8x8 mv;
                        simdgroup_load(mv, pv + 8u * NSG * ii, kv_stride, 0, false);
                        simdgroup_multiply_accumulate(lo[ii], vs, mv, lo[ii]);
                    }
                } else {
                    threadgroup const half* pv = vpad + 8u * sgitg;
                    for (uint ii = 0u; ii < NO; ii++) {
                        simdgroup_half8x8 mv;
                        simdgroup_load(mv, pv + 8u * NSG * ii, D, 0, false);
                        simdgroup_multiply_accumulate(lo[ii], vs, mv, lo[ii]);
                    }
                }
            }
            for (uint ii = 0u; ii < NO; ii++) {
                simdgroup_store(lo[ii], so + 8u * sgitg + 8u * NSG * ii, D, 0, false);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Each SG writes its NQ queries (no cross-SG KV reduce — llama layout).
    for (uint jj = 0u; jj < NQ; jj++) {
        const uint j = jj * NSG + sgitg;
        if (j >= n_local) continue;
        // Attention sink: see the FA-vec kernels.
        float S_f = S[jj];
        float a_f = 1.0f;
        if (has_sinks != 0u) {
            const float s_k = sinks[h];
            const float M_f = max(M[jj], s_k);
            a_f = (M[jj] == -INFINITY) ? 0.0f : exp(M[jj] - M_f);
            S_f = S_f * a_f + exp(s_k - M_f);
        }
        const float inv = (S_f == 0.0f) ? 0.0f : (a_f / S_f);
        device float4* out4 =
            (device float4*)(out + ((qi0 + j) * n_heads + h) * D);
        threadgroup float4* so4 = (threadgroup float4*)(so + j * D);
        for (uint i = tiisg; i < D4; i += NW) out4[i] = so4[i] * inv;
    }
}
"#
        )
    };
}

pub(super) const GQA_PREFILL_FA_EXT_MMA_D64_KERNEL_SRC: &str =
    gqa_prefill_fa_ext_mma_src!("gqa_prefill_fa_ext_mma_d64", "64");
/// Qwen3-0.6B / Phi-4-mini / Mistral shape: head_dim 128. There is no scalar
/// `fa_ext` predecessor at this width (that kernel is d=64-only), so the A/B
/// reference for both correctness and timing is `gqa_prefill_fa_vec`.
pub(super) const GQA_PREFILL_FA_EXT_MMA_D128_KERNEL_SRC: &str =
    gqa_prefill_fa_ext_mma_src!("gqa_prefill_fa_ext_mma_d128", "128");
/// Gemma-2 / Gemma-3 shape: head_dim 256, the width the `own`-guarded epilogue
/// could not reach. `D4 == 64` means each lane carries two `float4` output
/// columns and `NO == 8` accumulator matrices per simdgroup; threadgroup memory
/// is 28 KiB. Like d=128 there is no scalar `fa_ext` at this width, so the A/B
/// reference for correctness and timing is `gqa_prefill_fa_vec_d256`.
pub(super) const GQA_PREFILL_FA_EXT_MMA_D256_KERNEL_SRC: &str =
    gqa_prefill_fa_ext_mma_src!("gqa_prefill_fa_ext_mma_d256", "256");
