//! MSL for the wide-head and the plain prefill kernels.

use super::score::score_msl;

/// FA-vec prefill for the wide heads: `D4 = D/4` float4 columns over 32
/// lanes, so each lane owns `NL = D4/32` of them, two at d=256
/// (Gemma-2/3) and four at d=512 (Gemma-4's full-attention layers).
/// Every lane-owned column is walked with the same `l < NL` loop, so no
/// width can drop part of a head (this kernel was once cloned from the
/// d=128 one, where one float4 per lane is right, and at d=256 kept only
/// the first 128 dims).
macro_rules! gqa_prefill_fa_vec_wide_src {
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
    constexpr uint NL = D4 / NW;
    constexpr uint SG_F = C + D;

    uint h = tgpig.x;
    uint qi = tgpig.y;
    if (h >= n_heads || qi >= n_q || head_dim != D) return;

    uint causal_len = kv_prefix_len + qi + 1u;
    if (causal_len == 0u) return;
    // Sliding window: see `gqa_prefill_fa_vec`.
    const uint kv_lo = (window > 0u && causal_len > window) ? causal_len - window : 0u;
    const uint kv_lo_c = (kv_lo / C) * C;

    uint tid = tid_tg.x;
    uint tg = tg_size.x;
    const uint tiisg = tid % NW;
    const uint sgitg = tid / NW;
    const uint nsg = tg / NW;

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
    for (uint l = 0u; l < NL; l++) {
        so4[tiisg + l * NW] = float4(0.0f);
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
            float partial = 0.0f;
            for (uint l = 0u; l < NL; l++) {
                partial += dot(sq4[tiisg + l * NW], float4(k4[tiisg + l * NW]));
            }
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
        for (uint l = 0u; l < NL; l++) {
            so4[tiisg + l * NW] *= ms;
        }
        M = M2;
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float4 lo[NL];
        for (uint l = 0u; l < NL; l++) {
            lo[l] = float4(0.0f);
        }
        for (uint cc = 0; cc < chunk; cc++) {
            device const half4* v4 =
                (device const half4*)(v_cache + ((ic + cc) * n_kv_heads + kv_h) * D);
            for (uint l = 0u; l < NL; l++) {
                lo[l] += float4(v4[tiisg + l * NW]) * ss[cc];
            }
        }
        for (uint l = 0u; l < NL; l++) {
            so4[tiisg + l * NW] += lo[l];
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
            for (uint l = 0u; l < NL; l++) {
                so0[tiisg + l * NW] = so0[tiisg + l * NW] * a0 + so1[tiisg + l * NW] * a1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (sgitg == 0u) {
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
        for (uint l = 0u; l < NL; l++) {
            out4[tiisg + l * NW] = so0[tiisg + l * NW] * inv;
        }
    }
}
"#
        )
    };
}

pub(super) const GQA_PREFILL_FA_VEC_D256_KERNEL_SRC: &str =
    gqa_prefill_fa_vec_wide_src!("gqa_prefill_fa_vec_d256", "256");
/// Gemma-4's full-attention layers.
pub(super) const GQA_PREFILL_FA_VEC_D512_KERNEL_SRC: &str =
    gqa_prefill_fa_vec_wide_src!("gqa_prefill_fa_vec_d512", "512");

// Multi-token causal GQA prefill: one threadgroup per (query token, head).
// Query `qi` at absolute cache index `kv_prefix_len + qi` attends over
// K/V[0 ..= kv_prefix_len + qi] (inclusive), matching host
// `causal_gqa_attention` per position after the batch KV append.
// Used when FA-vec is off or head_dim lacks a specialized prefill kernel.
pub(super) const GQA_PREFILL_KERNEL_SRC: &str = concat!(
    score_msl!(),
    r#"
inline float online_rescale_prefill(float m_old, float m_new) {
    return (m_old == -INFINITY) ? 0.0f : exp(m_old - m_new);
}

kernel void gqa_prefill(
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
    device const uint2* visible [[buffer(13)]],
    constant uint& has_visible [[buffer(14)]],
    device const uint* kept [[buffer(15)]],
    constant uint4& blocks [[buffer(16)]],
    device const half* more_rows [[buffer(17)]],
    constant uint3& more [[buffer(18)]],
    uint2 tgpig [[threadgroup_position_in_grid]],
    uint2 tid_tg [[thread_position_in_threadgroup]],
    uint2 tg_size [[threads_per_threadgroup]],
    threadgroup float* shared [[threadgroup(0)]]
) {
    uint h = tgpig.x;
    uint qi = tgpig.y;
    if (h >= n_heads || qi >= n_q) return;

    // Metal requires all thread-index attrs to share scalar vs vector shape.
    uint tid = tid_tg.x;
    uint tg = tg_size.x;
    uint causal_len = kv_prefix_len + qi + 1u;
    if (causal_len == 0u) return;
    // Sliding window: the first key this query sees.
    uint kv_lo = (window > 0u && causal_len > window) ? causal_len - window : 0u;
    // Keys `[visible[qi].x, visible[qi].y)` in place of the causal range
    // (`AttnMask::visible`): a vision tower's full or windowed attention.
    if (has_visible != 0u) {
        kv_lo = visible[qi].x;
        causal_len = visible[qi].y;
    }
    // The kept blocks' keys and then those of the blocks after the scored
    // ones, in place of all of them (`AttnMask::blocks`). `z` is what
    // `Own::beyond` adds: with it the block a query is in may be a scored
    // one, and its keys past the query are not read. `w` is 1 where each K/V
    // head has blocks of its own.
    const uint finished = blocks.x > 0u ? (causal_len + blocks.z) / blocks.y : 0u;
    const bool choose = blocks.x > 0u && finished > blocks.x;
    const uint picked = blocks.x * blocks.y;
    const uint tail = min(finished * blocks.y, causal_len);
    const uint n_own = choose ? picked + causal_len - tail : causal_len;
    // Then rows of a second store, K and V both (`AttnMask::more`): the
    // ones finished at or before this query, or those chosen among them.
    const uint seen = more.x > 0u ? (more.z + qi + 1u) / more.x : 0u;
    const bool pick = more.y > 0u && seen > more.y;
    const uint n_keys = n_own + (pick ? more.y : seen);

    threadgroup float* m_sh = shared;
    threadgroup float* s_sh = shared + tg;
    threadgroup float* acc_base = shared + 2u * tg;
    threadgroup float* my_acc = acc_base + tid * head_dim;

    uint group_size = n_heads / max(n_kv_heads, 1u);
    uint kv_h = h / max(group_size, 1u);
    device const uint* chosen =
        kept + (blocks.w != 0u ? qi * n_kv_heads + kv_h : qi) * blocks.x;
    const float scale = score_args.scale;
    const float softcap = score_args.softcap;
    device const float* q_h = q + (qi * n_heads + h) * head_dim;

    float m = -INFINITY;
    float s = 0.0f;
    for (uint d = 0; d < head_dim; d++) {
        my_acc[d] = 0.0f;
    }

    for (uint i = kv_lo + tid; i < n_keys; i += tg) {
        uint t = i;
        if (choose) {
            t = i < picked ? chosen[i / blocks.y] * blocks.y + i % blocks.y
                           : tail + (i - picked);
            if (t >= causal_len) continue;
        }
        const bool second = i >= n_own;
        if (second) {
            t = pick ? kept[qi * more.y + (i - n_own)] : i - n_own;
        }
        device const half* k_t =
            (second ? more_rows : k_cache) + (t * n_kv_heads + kv_h) * head_dim;
        float dot = 0.0f;
        for (uint d = 0; d < head_dim; d++) {
            dot += load_query(q_h[d], score_args) * float(k_t[d]);
        }
        float score = dot * scale;
        if (softcap > 0.0f) {
            score = softcap * tanh(score / softcap);
        }
        float m2 = max(m, score);
        float a = online_rescale_prefill(m, m2);
        float b = exp(score - m2);
        s = s * a + b;
        device const half* v_t =
            (second ? more_rows : v_cache) + (t * n_kv_heads + kv_h) * head_dim;
        for (uint d = 0; d < head_dim; d++) {
            my_acc[d] = my_acc[d] * a + b * float(v_t[d]);
        }
        m = m2;
    }

    m_sh[tid] = m;
    s_sh[tid] = s;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tg >> 1; stride > 0u; stride >>= 1) {
        if (tid < stride) {
            uint other = tid + stride;
            float m1 = m_sh[tid];
            float m2 = m_sh[other];
            float s1 = s_sh[tid];
            float s2 = s_sh[other];
            float m_new = max(m1, m2);
            float a1 = online_rescale_prefill(m1, m_new);
            float a2 = online_rescale_prefill(m2, m_new);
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
    device float* out_h = out + (qi * n_heads + h) * head_dim;
    for (uint d = tid; d < head_dim; d += tg) {
        out_h[d] = acc0[d] * inv_s;
    }
}
"#
);
