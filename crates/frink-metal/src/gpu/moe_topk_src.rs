//! MSL for the packed Q4_0 mixture-of-experts step.

/// OLMoE decode specialization: all selected Q4_0 experts share one
/// activation. Gate+up and SiLU are computed for every `(expert,row)` in
/// one dispatch; weighted down projections are reduced in a second dispatch.
/// Metal exposes 31 buffer slots, enough for 8 gate + 8 up tensors plus
/// activation/output/shape arguments (OLMoE top-k is 8).
pub(super) const Q4_0_MOE_TOPK_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float q4_0_half_dot(
    device const uchar* block,
    float sumy,
    thread const float* yl,
    uint il
) {
    const float d = float(*(device const half*)block);
    device const ushort* qs = (device const ushort*)block + 1u + il / 2u;
    float4 acc = float4(0.0f);
    for (uint i = 0u; i < 8u; i += 2u) {
        const ushort q = qs[i / 2u];
        acc[0] += yl[i] * float(q & 0x000Fu);
        acc[1] += yl[i + 1u] * float(q & 0x0F00u);
        acc[2] += yl[i + 8u] * float(q & 0x00F0u);
        acc[3] += yl[i + 9u] * float(q & 0xF000u);
    }
    return d * (sumy * -8.0f + acc[0] + acc[1] + acc[2] + acc[3]);
}

inline float q4_0_load_y(
    device const float* yb,
    thread float* yl
) {
    float sumy = 0.0f;
    for (uint i = 0u; i < 8u; i += 2u) {
        sumy += yb[i] + yb[i + 1u] + yb[i + 16u] + yb[i + 17u];
        yl[i] = yb[i];
        yl[i + 1u] = yb[i + 1u] / 256.0f;
        yl[i + 8u] = yb[i + 16u] / 16.0f;
        yl[i + 9u] = yb[i + 17u] / 4096.0f;
    }
    return sumy;
}

kernel void q4_0_moe_gate_up(
    device const uchar* wg0 [[buffer(0)]],
    device const uchar* wg1 [[buffer(1)]],
    device const uchar* wg2 [[buffer(2)]],
    device const uchar* wg3 [[buffer(3)]],
    device const uchar* wg4 [[buffer(4)]],
    device const uchar* wg5 [[buffer(5)]],
    device const uchar* wg6 [[buffer(6)]],
    device const uchar* wg7 [[buffer(7)]],
    device const uchar* wu0 [[buffer(8)]],
    device const uchar* wu1 [[buffer(9)]],
    device const uchar* wu2 [[buffer(10)]],
    device const uchar* wu3 [[buffer(11)]],
    device const uchar* wu4 [[buffer(12)]],
    device const uchar* wu5 [[buffer(13)]],
    device const uchar* wu6 [[buffer(14)]],
    device const uchar* wu7 [[buffer(15)]],
    device const float* x [[buffer(16)]],
    device float* act [[buffer(17)]],
    constant uint& row_bytes [[buffer(18)]],
    constant uint& n_blocks [[buffer(19)]],
    constant uint& ffn_rows [[buffer(20)]],
    constant uint& n_experts [[buffer(21)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NR = 4u;
    constexpr uint NSG = 2u;
    constexpr uint ROWS_PER_TG = NR * NSG;
    const uint row_groups = (ffn_rows + ROWS_PER_TG - 1u) / ROWS_PER_TG;
    const uint expert = tgpig / row_groups;
    const uint group = tgpig - expert * row_groups;
    const uint first_row = (group * NSG + sg) * NR;
    if (expert >= n_experts) return;

    device const uchar* wg = wg0;
    device const uchar* wu = wu0;
    switch (expert) {
        case 1: wg = wg1; wu = wu1; break;
        case 2: wg = wg2; wu = wu2; break;
        case 3: wg = wg3; wu = wu3; break;
        case 4: wg = wg4; wu = wu4; break;
        case 5: wg = wg5; wu = wu5; break;
        case 6: wg = wg6; wu = wu6; break;
        case 7: wg = wg7; wu = wu7; break;
        default: break;
    }
    float ga[NR] = { 0.0f };
    float ua[NR] = { 0.0f };
    const uint ix = lane / 2u;
    const uint il = (lane % 2u) * 8u;
    device const float* yb = x + ix * 32u + il;
    for (uint b = ix; b < n_blocks; b += 16u) {
        float yl[16];
        const float sumy = q4_0_load_y(yb, yl);
        for (uint rr = 0u; rr < NR; ++rr) {
            const uint row = first_row + rr;
            if (row >= ffn_rows) continue;
            device const uchar* gb = wg + (size_t)row * row_bytes + (size_t)b * 18u;
            device const uchar* ub = wu + (size_t)row * row_bytes + (size_t)b * 18u;
            ga[rr] += q4_0_half_dot(gb, sumy, yl, il);
            ua[rr] += q4_0_half_dot(ub, sumy, yl, il);
        }
        yb += 16u * 32u;
    }

    for (uint rr = 0u; rr < NR; ++rr) {
        const uint row = first_row + rr;
        const float g = simd_sum(ga[rr]);
        const float u = simd_sum(ua[rr]);
        if (lane == 0u && row < ffn_rows) {
            act[(size_t)expert * ffn_rows + row] =
                (g / (1.0f + exp(-g))) * u;
        }
    }
}

kernel void q4_0_moe_down(
    device const uchar* wd0 [[buffer(0)]],
    device const uchar* wd1 [[buffer(1)]],
    device const uchar* wd2 [[buffer(2)]],
    device const uchar* wd3 [[buffer(3)]],
    device const uchar* wd4 [[buffer(4)]],
    device const uchar* wd5 [[buffer(5)]],
    device const uchar* wd6 [[buffer(6)]],
    device const uchar* wd7 [[buffer(7)]],
    device const float* act [[buffer(8)]],
    device float* expert_out [[buffer(9)]],
    constant uint& row_bytes [[buffer(10)]],
    constant uint& n_blocks [[buffer(11)]],
    constant uint& hidden_rows [[buffer(12)]],
    constant uint& ffn_rows [[buffer(13)]],
    constant uint& n_experts [[buffer(14)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NR = 4u;
    constexpr uint NSG = 2u;
    constexpr uint ROWS_PER_TG = NR * NSG;
    const uint row_groups = (hidden_rows + ROWS_PER_TG - 1u) / ROWS_PER_TG;
    const uint expert = tgpig / row_groups;
    const uint group = tgpig - expert * row_groups;
    const uint first_row = (group * NSG + sg) * NR;
    if (expert >= n_experts) return;

    device const uchar* wd = wd0;
    switch (expert) {
        case 1: wd = wd1; break;
        case 2: wd = wd2; break;
        case 3: wd = wd3; break;
        case 4: wd = wd4; break;
        case 5: wd = wd5; break;
        case 6: wd = wd6; break;
        case 7: wd = wd7; break;
        default: break;
    }
    device const float* xa = act + (size_t)expert * ffn_rows;
    float acc[NR] = { 0.0f };
    const uint ix = lane / 2u;
    const uint il = (lane % 2u) * 8u;
    device const float* yb = xa + ix * 32u + il;
    for (uint b = ix; b < n_blocks; b += 16u) {
        float yl[16];
        const float sumy = q4_0_load_y(yb, yl);
        for (uint rr = 0u; rr < NR; ++rr) {
            const uint row = first_row + rr;
            if (row >= hidden_rows) continue;
            device const uchar* block =
                wd + (size_t)row * row_bytes + (size_t)b * 18u;
            acc[rr] += q4_0_half_dot(block, sumy, yl, il);
        }
        yb += 16u * 32u;
    }

    for (uint rr = 0u; rr < NR; ++rr) {
        const uint row = first_row + rr;
        const float sum = simd_sum(acc[rr]);
        if (lane == 0u && row < hidden_rows) {
            expert_out[(size_t)expert * hidden_rows + row] = sum;
        }
    }
}

/// Weighted sum over top-k expert outs. `n_tokens==1` is decode; prefill
/// uses `n_tokens=T` with `[T,K]` route / `[T,K,H]` expert_out / `[T,H]` out.
kernel void moe_weighted_sum(
    device const float* expert_out [[buffer(0)]],
    device const float* route [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& hidden_rows [[buffer(3)]],
    constant uint& n_experts [[buffer(4)]],
    constant uint& n_tokens [[buffer(5)]],
    uint i [[thread_position_in_grid]]
) {
    const uint n = n_tokens * hidden_rows;
    if (i >= n) return;
    const uint token = i / hidden_rows;
    const uint dim = i - token * hidden_rows;
    float sum = 0.0f;
    const uint base_e = token * n_experts;
    for (uint e = 0u; e < n_experts; ++e) {
        sum += route[base_e + e]
            * expert_out[((size_t)base_e + e) * hidden_rows + dim];
    }
    out[(size_t)token * hidden_rows + dim] = sum;
}

/// Decode: `h += weighted_sum(expert_out, route)` — fuses MoE combine +
/// residual (llama graph `ggml_add` after down). Prefill keeps plain sum.
///
/// `BIAS` folds gpt-oss's `down` expert bias in first (`ggml_add_id`,
/// then the routing weight): the biased value is rounded to f32 before
/// it is scaled, exactly as when `moe_add_id` stored it, so the fused
/// kernel's sums are the unfused pair's bit for bit.
template <bool BIAS>
static inline void moe_weighted_sum_residual_impl(
    device const float* expert_out,
    device const float* route,
    device float* h,
    uint hidden_rows,
    uint n_experts,
    device const int* ids,
    device const float* bias,
    uint i
) {
    if (i >= hidden_rows) return;
    float sum = 0.0f;
    for (uint e = 0u; e < n_experts; ++e) {
        float v = expert_out[(size_t)e * hidden_rows + i];
        if (BIAS) {
            v = v + bias[(size_t)uint(ids[e]) * hidden_rows + i];
        }
        sum += route[e] * v;
    }
    h[i] += sum;
}

kernel void moe_weighted_sum_residual(
    device const float* expert_out [[buffer(0)]],
    device const float* route [[buffer(1)]],
    device float* h [[buffer(2)]],
    constant uint& hidden_rows [[buffer(3)]],
    constant uint& n_experts [[buffer(4)]],
    uint i [[thread_position_in_grid]]
) {
    moe_weighted_sum_residual_impl<false>(
        expert_out, route, h, hidden_rows, n_experts, nullptr, nullptr, i);
}

kernel void moe_weighted_sum_residual_add_id(
    device const float* expert_out [[buffer(0)]],
    device const float* route [[buffer(1)]],
    device float* h [[buffer(2)]],
    constant uint& hidden_rows [[buffer(3)]],
    constant uint& n_experts [[buffer(4)]],
    device const int* ids [[buffer(5)]],
    device const float* bias [[buffer(6)]],
    uint i [[thread_position_in_grid]]
) {
    moe_weighted_sum_residual_impl<true>(
        expert_out, route, h, hidden_rows, n_experts, ids, bias, i);
}

/// llama.cpp `mul_mv_id` style: packed Q4_0 plane, `ids[slot]` selects
/// expert. Prefill: `n_tokens>1`, slots = `n_tokens * top_k`, `x` strided.
/// One weight stream per dispatch (gate / up / down) — fused gate+up hurt
/// occupancy vs sequential matvecs (OLMoE Metal gap vs llama).
kernel void q4_0_moe_matvec_id(
    device const uchar* w_all [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const int* ids [[buffer(3)]],
    constant uint& row_bytes [[buffer(4)]],
    constant uint& n_blocks [[buffer(5)]],
    constant uint& n_rows [[buffer(6)]],
    constant uint& top_k [[buffer(7)]],
    constant uint& expert_stride [[buffer(8)]],
    constant uint& n_tokens [[buffer(9)]],
    constant uint& x_stride [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    // llama.cpp Q4_0 mul_mv: NR0=4, NSG=2. (NSG=4 tried for dense — regress.)
    constexpr uint NR = 4u;
    constexpr uint NSG = 2u;
    // llama.cpp grid: (row_groups, 1, n_slots) × (32, NSG, 1)
    const uint group = tgpig.x;
    const uint slot = tgpig.z;
    const uint first_row = (group * NSG + sg) * NR;
    const uint n_slots = n_tokens * top_k;
    if (slot >= n_slots) return;
    const uint token = slot / top_k;
    const uint eid = uint(ids[slot]);
    device const uchar* w = w_all + (size_t)eid * expert_stride;
    float acc[NR] = { 0.0f };
    device const uchar* ax[NR];
    for (uint rr = 0u; rr < NR; ++rr) {
        // Match llama mul_vec: always bind a row ptr (clamp) so the hot
        // loop stays branch-free; discard OOB rows only at the write.
        const uint row = min(first_row + rr, n_rows > 0u ? n_rows - 1u : 0u);
        ax[rr] = w + (size_t)row * row_bytes;
    }
    const uint ix = lane / 2u;
    const uint il = (lane % 2u) * 8u;
    device const float* yb = x + (size_t)token * x_stride + ix * 32u + il;
    for (uint b = ix; b < n_blocks; b += 16u) {
        float yl[16];
        const float sumy = q4_0_load_y(yb, yl);
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < NR; ++rr) {
            acc[rr] += q4_0_half_dot(ax[rr] + (size_t)b * 18u, sumy, yl, il);
        }
        yb += 16u * 32u;
    }
    for (uint rr = 0u; rr < NR; ++rr) {
        const uint row = first_row + rr;
        const float sum = simd_sum(acc[rr]);
        if (lane == 0u && row < n_rows) {
            out[(size_t)slot * n_rows + row] = sum;
        }
    }
}

kernel void q4_0_moe_down_id(
    device const uchar* down_all [[buffer(0)]],
    device const float* act [[buffer(1)]],
    device float* expert_out [[buffer(2)]],
    device const int* ids [[buffer(3)]],
    constant uint& row_bytes [[buffer(4)]],
    constant uint& n_blocks [[buffer(5)]],
    constant uint& hidden_rows [[buffer(6)]],
    constant uint& ffn_rows [[buffer(7)]],
    constant uint& top_k [[buffer(8)]],
    constant uint& expert_stride [[buffer(9)]],
    constant uint& n_tokens [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NR = 4u;
    constexpr uint NSG = 2u;
    const uint group = tgpig.x;
    const uint slot = tgpig.z;
    const uint first_row = (group * NSG + sg) * NR;
    const uint n_slots = n_tokens * top_k;
    if (slot >= n_slots) return;
    const uint eid = uint(ids[slot]);
    device const uchar* wd = down_all + (size_t)eid * expert_stride;
    device const float* xa = act + (size_t)slot * ffn_rows;
    float acc[NR] = { 0.0f };
    device const uchar* ax[NR];
    for (uint rr = 0u; rr < NR; ++rr) {
        const uint row = min(first_row + rr, hidden_rows > 0u ? hidden_rows - 1u : 0u);
        ax[rr] = wd + (size_t)row * row_bytes;
    }
    const uint ix = lane / 2u;
    const uint il = (lane % 2u) * 8u;
    device const float* yb = xa + ix * 32u + il;
    for (uint b = ix; b < n_blocks; b += 16u) {
        float yl[16];
        const float sumy = q4_0_load_y(yb, yl);
        #pragma clang loop unroll(full)
        for (uint rr = 0u; rr < NR; ++rr) {
            acc[rr] += q4_0_half_dot(ax[rr] + (size_t)b * 18u, sumy, yl, il);
        }
        yb += 16u * 32u;
    }
    for (uint rr = 0u; rr < NR; ++rr) {
        const uint row = first_row + rr;
        const float sum = simd_sum(acc[rr]);
        if (lane == 0u && row < hidden_rows) {
            expert_out[(size_t)slot * hidden_rows + row] = sum;
        }
    }
}

/// Fused down × top-k + weighted sum (llama decode: one op writes MoE out).
/// Grid depth = `n_tokens` (not n_slots) — loops experts in-kernel.
kernel void q4_0_moe_down_id_sum(
    device const uchar* down_all [[buffer(0)]],
    device const float* act [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const int* ids [[buffer(3)]],
    device const float* route [[buffer(4)]],
    constant uint& row_bytes [[buffer(5)]],
    constant uint& n_blocks [[buffer(6)]],
    constant uint& hidden_rows [[buffer(7)]],
    constant uint& ffn_rows [[buffer(8)]],
    constant uint& top_k [[buffer(9)]],
    constant uint& expert_stride [[buffer(10)]],
    constant uint& n_tokens [[buffer(11)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NR = 4u;
    constexpr uint NSG = 2u;
    const uint group = tgpig.x;
    const uint token = tgpig.z;
    const uint first_row = (group * NSG + sg) * NR;
    if (token >= n_tokens) return;
    float acc[NR] = { 0.0f };
    for (uint k = 0u; k < top_k; ++k) {
        const uint slot = token * top_k + k;
        const uint eid = uint(ids[slot]);
        const float rw = route[slot];
        device const uchar* wd = down_all + (size_t)eid * expert_stride;
        device const float* xa = act + (size_t)slot * ffn_rows;
        float partial[NR] = { 0.0f };
        device const uchar* ax[NR];
        for (uint rr = 0u; rr < NR; ++rr) {
            const uint row = min(first_row + rr, hidden_rows > 0u ? hidden_rows - 1u : 0u);
            ax[rr] = wd + (size_t)row * row_bytes;
        }
        const uint ix = lane / 2u;
        const uint il = (lane % 2u) * 8u;
        device const float* yb = xa + ix * 32u + il;
        for (uint b = ix; b < n_blocks; b += 16u) {
            float yl[16];
            const float sumy = q4_0_load_y(yb, yl);
            #pragma clang loop unroll(full)
            for (uint rr = 0u; rr < NR; ++rr) {
                partial[rr] += q4_0_half_dot(ax[rr] + (size_t)b * 18u, sumy, yl, il);
            }
            yb += 16u * 32u;
        }
        for (uint rr = 0u; rr < NR; ++rr) {
            acc[rr] += rw * simd_sum(partial[rr]);
        }
    }
    for (uint rr = 0u; rr < NR; ++rr) {
        const uint row = first_row + rr;
        if (lane == 0u && row < hidden_rows) {
            out[(size_t)token * hidden_rows + row] = acc[rr];
        }
    }
}

/// llama `kernel_mul_mm_id_map0`: per-expert token/slot lists from routing
/// ids `[n_tokens, top_k]`. One thread per expert.
template<short ne20>
static inline void moe_mm_id_map0_impl(
    device const int* src2,
    device uint* htpe,
    device int* hids,
    uint n_tokens,
    ushort tpitg,
    ushort ntg,
    threadgroup ushort* shmem,
    threadgroup uint* cnt
) {
    const short ide = short(tpitg);
    uint32_t n_all = 0;
    device int* ids_i32 = hids + ide * n_tokens;

    for (uint i21 = 0; i21 < n_tokens; i21 += ntg) {
        if (i21 + tpitg < n_tokens) {
            device const int* row = src2 + (i21 + tpitg) * ne20;
            threadgroup ushort* sids = shmem + tpitg * ne20;
#pragma clang loop unroll(full)
            for (short i20 = 0; i20 < ne20; i20++) {
                sids[i20] = ushort(row[i20]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (short t = 0; t < short(ntg); t++) {
            if (i21 + uint(t) >= n_tokens) {
                break;
            }
            threadgroup const ushort* sids = shmem + uint(t) * ne20;
            short sel = 0;
#pragma clang loop unroll(full)
            for (short i20 = 0; i20 < ne20; i20++) {
                sel += (sids[i20] == ushort(ide)) * (i20 + 1);
            }
            ids_i32[n_all] = int((i21 + uint(t)) * uint(ne20) + uint(sel - 1));
            n_all += sel > 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    cnt[ide] = n_all;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // One descriptor per 32-entry tile with work, expert by expert:
    // `mm_id_tiles` is the host twin and the test holds them equal.
    if (tpitg == 0) {
        uint tile = 0;
        for (ushort e = 0; e < ntg; ++e) {
            const uint n = cnt[e];
            for (uint k = 0; k < n; k += 32u) {
                htpe[1 + 3 * tile] = e;
                htpe[1 + 3 * tile + 1] = k;
                htpe[1 + 3 * tile + 2] = min(n - k, 32u);
                tile++;
            }
        }
        htpe[0] = tile;
    }
}

kernel void moe_mm_id_map0_ne20_2(
    device const int* src2 [[buffer(0)]],
    device uint* htpe [[buffer(1)]],
    device int* hids [[buffer(2)]],
    constant uint& n_tokens [[buffer(3)]],
    ushort tpitg [[thread_position_in_threadgroup]],
    ushort ntg [[threads_per_threadgroup]],
    threadgroup ushort* shmem [[threadgroup(0)]],
    threadgroup uint* cnt [[threadgroup(1)]]
) { moe_mm_id_map0_impl<2>(src2, htpe, hids, n_tokens, tpitg, ntg, shmem, cnt); }

kernel void moe_mm_id_map0_ne20_4(
    device const int* src2 [[buffer(0)]],
    device uint* htpe [[buffer(1)]],
    device int* hids [[buffer(2)]],
    constant uint& n_tokens [[buffer(3)]],
    ushort tpitg [[thread_position_in_threadgroup]],
    ushort ntg [[threads_per_threadgroup]],
    threadgroup ushort* shmem [[threadgroup(0)]],
    threadgroup uint* cnt [[threadgroup(1)]]
) { moe_mm_id_map0_impl<4>(src2, htpe, hids, n_tokens, tpitg, ntg, shmem, cnt); }

kernel void moe_mm_id_map0_ne20_6(
    device const int* src2 [[buffer(0)]],
    device uint* htpe [[buffer(1)]],
    device int* hids [[buffer(2)]],
    constant uint& n_tokens [[buffer(3)]],
    ushort tpitg [[thread_position_in_threadgroup]],
    ushort ntg [[threads_per_threadgroup]],
    threadgroup ushort* shmem [[threadgroup(0)]],
    threadgroup uint* cnt [[threadgroup(1)]]
) { moe_mm_id_map0_impl<6>(src2, htpe, hids, n_tokens, tpitg, ntg, shmem, cnt); }

kernel void moe_mm_id_map0_ne20_8(
    device const int* src2 [[buffer(0)]],
    device uint* htpe [[buffer(1)]],
    device int* hids [[buffer(2)]],
    constant uint& n_tokens [[buffer(3)]],
    ushort tpitg [[thread_position_in_threadgroup]],
    ushort ntg [[threads_per_threadgroup]],
    threadgroup ushort* shmem [[threadgroup(0)]],
    threadgroup uint* cnt [[threadgroup(1)]]
) { moe_mm_id_map0_impl<8>(src2, htpe, hids, n_tokens, tpitg, ntg, shmem, cnt); }

// Qwen3-Next's ten of 512.
kernel void moe_mm_id_map0_ne20_10(
    device const int* src2 [[buffer(0)]],
    device uint* htpe [[buffer(1)]],
    device int* hids [[buffer(2)]],
    constant uint& n_tokens [[buffer(3)]],
    ushort tpitg [[thread_position_in_threadgroup]],
    ushort ntg [[threads_per_threadgroup]],
    threadgroup ushort* shmem [[threadgroup(0)]],
    threadgroup uint* cnt [[threadgroup(1)]]
) { moe_mm_id_map0_impl<10>(src2, htpe, hids, n_tokens, tpitg, ntg, shmem, cnt); }

/// Gather rows for `mul_mm_id` host map0: `dst[i*dst_stride+j] =
/// src[ids[i]*src_stride+j]`. One threadgroup per batch row.
kernel void moe_gather_rows(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const int* ids [[buffer(2)]],
    constant uint& batch_size [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& src_stride [[buffer(5)]],
    constant uint& dst_stride [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= batch_size) {
        return;
    }
    const uint id = uint(ids[row]);
    device const float* srow = src + (size_t)id * src_stride;
    device float* drow = dst + (size_t)row * dst_stride;
    for (uint j = tid; j < cols; j += tg_size) {
        drow[j] = srow[j];
    }
}

/// Scatter rows after batched GEMM: `dst[ids[i]*dst_stride+j] =
/// src[i*src_stride+j]`.
kernel void moe_scatter_rows(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    device const int* ids [[buffer(2)]],
    constant uint& batch_size [[buffer(3)]],
    constant uint& cols [[buffer(4)]],
    constant uint& src_stride [[buffer(5)]],
    constant uint& dst_stride [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]]
) {
    if (row >= batch_size) {
        return;
    }
    const uint id = uint(ids[row]);
    device const float* srow = src + (size_t)row * src_stride;
    device float* drow = dst + (size_t)id * dst_stride;
    for (uint j = tid; j < cols; j += tg_size) {
        drow[j] = srow[j];
    }
}

/// Prefill router GEMM with **F32** weights (`ffn_gate_inp` ships F32 in
/// every MoE GGUF we load): `out[t*n_experts + e] = dot(w[e], x[t])`.
/// Kept in f32 end to end: the top-k selection below is sensitive to
/// near-ties, so this is the one prefill GEMM that does not go through
/// the f16 activation plane.
///
/// One simdgroup per `RT` tokens x `RE` experts. Each lane keeps one
/// accumulator per pair and walks `i = lane, lane + 32, ...` exactly as
/// a simdgroup per pair would, so every logit is the same sum in the
/// same order whatever the tile: `<1, 1>` is the one-pair-per-simdgroup
/// form, and `moe_router_tile_is_bit_exact` holds `<8, 8>` to it. The
/// tile only stops each weight row being read once per token (that
/// cost OLMoE about 150 us a layer at 512 tokens).
template<short RT, short RE>
static inline void moe_router_mm_f32_impl(
    device const float* w,
    device const float* x,
    device float* out,
    uint hidden,
    uint n_experts,
    uint n_tokens,
    uint2 tgpig,
    uint lane
) {
    const uint e0 = tgpig.x * RE;
    const uint t0 = tgpig.y * RT;
    device const float* wr[RE];
    device const float* xr[RT];
#pragma clang loop unroll(full)
    for (short j = 0; j < RE; ++j) {
        wr[j] = w + (size_t)min(e0 + j, n_experts - 1u) * hidden;
    }
#pragma clang loop unroll(full)
    for (short j = 0; j < RT; ++j) {
        xr[j] = x + (size_t)min(t0 + j, n_tokens - 1u) * hidden;
    }
    float acc[RT][RE];
#pragma clang loop unroll(full)
    for (short a = 0; a < RT; ++a) {
    #pragma clang loop unroll(full)
    for (short b = 0; b < RE; ++b) {
            acc[a][b] = 0.0f;
        }
    }
    for (uint i = lane; i < hidden; i += 32u) {
        float wv[RE];
    #pragma clang loop unroll(full)
    for (short b = 0; b < RE; ++b) {
            wv[b] = wr[b][i];
        }
    #pragma clang loop unroll(full)
    for (short a = 0; a < RT; ++a) {
            const float xv = xr[a][i];
        #pragma clang loop unroll(full)
    for (short b = 0; b < RE; ++b) {
                acc[a][b] += wv[b] * xv;
            }
        }
    }
#pragma clang loop unroll(full)
    for (short a = 0; a < RT; ++a) {
    #pragma clang loop unroll(full)
    for (short b = 0; b < RE; ++b) {
            const float sum = simd_sum(acc[a][b]);
            if (lane == 0u && t0 + a < n_tokens && e0 + b < n_experts) {
                out[(size_t)(t0 + a) * n_experts + e0 + b] = sum;
            }
        }
    }
}

#define FRINK_ROUTER_KERNEL(NAME, RT, RE) \
kernel void NAME( \
    device const float* w [[buffer(0)]], \
    device const float* x [[buffer(1)]], \
    device float* out [[buffer(2)]], \
    constant uint& hidden [[buffer(3)]], \
    constant uint& n_experts [[buffer(4)]], \
    constant uint& n_tokens [[buffer(5)]], \
    uint2 tgpig [[threadgroup_position_in_grid]], \
    uint lane [[thread_index_in_simdgroup]] \
) { moe_router_mm_f32_impl<RT, RE>(w, x, out, hidden, n_experts, n_tokens, tgpig, lane); }

FRINK_ROUTER_KERNEL(moe_router_mm_f32, 4, 8)
FRINK_ROUTER_KERNEL(moe_router_mm_f32_1x1, 1, 1)

// The best of the `n` scores left, the lowest index of equals, taken out
// of them. `(index, score bits)`, the same on every lane.
static inline uint2 moe_take_best(threadgroup float* scores, uint n, uint lane) {
    float best = -MAXFLOAT;
    uint best_i = lane < n ? lane : 0xffffffffu;
    for (uint i = lane; i < n; i += 32u) {
        if (scores[i] > best) {
            best = scores[i];
            best_i = i;
        }
    }
    const float m = simd_max(best);
    const uint sel = simd_min((best == m) ? best_i : 0xffffffffu);
    if (lane == 0u) {
        scores[sel] = -MAXFLOAT;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return uint2(sel, as_type<uint>(m));
}

/// Softmax over `n` logits (`n<=256`) per token, writing top-`k` ids +
/// probs. `renormalize!=0` divides selected probs by their sum (Mixtral);
/// OLMoE leaves them as global softmax mass (`renormalize==0`).
///
/// One simdgroup per token, probs in
/// threadgroup memory (`n` floats) instead of a 256-float per-thread
/// array. Writes `ids[t*k + j]` / `weights[t*k + j]`.
///
/// Tie policy: lowest expert index wins. Decode calls this with
/// `n_tokens == 1`; the single-lane kernel it replaced cost ~1.3-2.2
/// ms/tok across OLMoE's 16 layers.
///
/// `BIAS` adds gpt-oss's router bias (`ffn_gate_inp.bias`) to each logit
/// as it is read: the same f32 sum `vec_add_rows` stored, so selection
/// and weights are the unfused pair's exactly.
template <bool BIAS>
static inline void moe_topk_softmax_impl(
    device const float* logits,
    device const float* bias,
    device int* ids,
    device float* weights,
    uint n,
    uint k,
    uint renormalize,
    uint n_tokens,
    uint tg,
    uint lane,
    threadgroup float* probs
) {
    const uint t = tg;
    if (t >= n_tokens) {
        return;
    }
    device const float* row = logits + (size_t)t * n;
    // The biased logits are staged in `probs` behind a barrier, so fast
    // math cannot reassociate `(l + b) - mx`: the exp must see the
    // rounded sum `vec_add_rows` would have stored.
    if (BIAS) {
        for (uint i = lane; i < n; i += 32u) {
            probs[i] = row[i] + bias[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    auto logit = [&](uint i) { return BIAS ? probs[i] : row[i]; };

    float lmax = -INFINITY;
    for (uint i = lane; i < n; i += 32u) {
        lmax = max(lmax, logit(i));
    }
    const float mx = simd_max(lmax);

    float lsum = 0.0f;
    for (uint i = lane; i < n; i += 32u) {
        const float p = exp(logit(i) - mx);
        probs[i] = p;
        lsum += p;
    }
    const float sum = simd_sum(lsum);
    const float inv = 1.0f / sum;
    for (uint i = lane; i < n; i += 32u) {
        probs[i] *= inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint j = 0u; j < k; ++j) {
        const uint2 best = moe_take_best(probs, n, lane);
        if (lane == 0u) {
            ids[(size_t)t * k + j] = int(best.x);
            weights[(size_t)t * k + j] = as_type<float>(best.y);
        }
    }

    if (renormalize != 0u && lane == 0u) {
        float s = 0.0f;
        for (uint j = 0u; j < k; ++j) {
            s += weights[(size_t)t * k + j];
        }
        if (s > 0.0f) {
            const float invs = 1.0f / s;
            for (uint j = 0u; j < k; ++j) {
                weights[(size_t)t * k + j] *= invs;
            }
        }
    }
}

kernel void moe_topk_softmax_batch(
    device const float* logits [[buffer(0)]],
    device int* ids [[buffer(1)]],
    device float* weights [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& k [[buffer(4)]],
    constant uint& renormalize [[buffer(5)]],
    constant uint& n_tokens [[buffer(6)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    threadgroup float* probs [[threadgroup(0)]]
) {
    moe_topk_softmax_impl<false>(
        logits, logits, ids, weights, n, k, renormalize, n_tokens, tg, lane, probs);
}

kernel void moe_topk_softmax_bias_batch(
    device const float* logits [[buffer(0)]],
    device int* ids [[buffer(1)]],
    device float* weights [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& k [[buffer(4)]],
    constant uint& renormalize [[buffer(5)]],
    constant uint& n_tokens [[buffer(6)]],
    device const float* bias [[buffer(7)]],
    uint tg [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    threadgroup float* probs [[threadgroup(0)]]
) {
    moe_topk_softmax_impl<true>(
        logits, bias, ids, weights, n, k, renormalize, n_tokens, tg, lane, probs);
}

// `expert_gating_func` 2, a sigmoid, or 4, the root of a softplus; 1, a
// softmax, needs the whole row and is the caller's. The
// softplus of a far negative logit is its exponential, which `1 + e` drops.
static inline float moe_gate_score(float x, uint func) {
    if (func == 2u) return 1.0f / (1.0f + exp(-x));
    if (x > 20.0f) return sqrt(x);
    const float e = exp(x);
    return sqrt(e < 1e-2f ? e * (1.0f - e * (0.5f - e / 3.0f)) : log(1.0f + e));
}

// `build_moe_ffn` with a score an expert: the selection's bias moves which
// experts are taken and never what they weigh. With `given` they are in
// `ids` already and only weighed. `norm` is (the least the sum the weights
// are divided by is taken for, what each is then multiplied by).
kernel void moe_topk_score_batch(
    device const float* logits [[buffer(0)]],
    device int* ids [[buffer(1)]],
    device float* weights [[buffer(2)]],
    constant uint& n [[buffer(3)]],
    constant uint& k [[buffer(4)]],
    constant uint& renormalize [[buffer(5)]],
    constant uint& n_tokens [[buffer(6)]],
    device const float* bias [[buffer(7)]],
    constant uint& has_bias [[buffer(8)]],
    constant float2& norm [[buffer(9)]],
    constant uint& func [[buffer(10)]],
    constant uint& given [[buffer(11)]],
    uint t [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    threadgroup float* scores [[threadgroup(0)]]
) {
    if (t >= n_tokens) return;
    device const float* row = logits + (size_t)t * n;
    device int* id = ids + (size_t)t * k;
    device float* w = weights + (size_t)t * k;
    float most = 0.0f;
    float part = 1.0f;
    if (func == 1u) {
        float top = -INFINITY;
        for (uint i = lane; i < n; i += 32u) top = max(top, row[i]);
        most = simd_max(top);
        float all = 0.0f;
        for (uint i = lane; i < n; i += 32u) all += exp(row[i] - most);
        part = 1.0f / simd_sum(all);
    }
    auto score = [&](uint i) {
        return func == 1u ? exp(row[i] - most) * part : moe_gate_score(row[i], func);
    };
    for (uint i = lane; i < n; i += 32u) {
        const float p = score(i);
        scores[i] = has_bias != 0u ? p + bias[i] : p;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float sum = 0.0f;
    for (uint j = 0u; j < k; ++j) {
        const uint sel = given != 0u ? uint(id[j]) : moe_take_best(scores, n, lane).x;
        const float p = score(sel);
        sum += p;
        if (lane == 0u) {
            if (given == 0u) id[j] = int(sel);
            w[j] = p;
        }
    }
    if (lane == 0u) {
        float inv = 1.0f;
        if (renormalize == 1u) inv = 1.0f / max(sum, norm.x);
        if (renormalize == 2u) inv = 1.0f / (sum + norm.x);
        for (uint j = 0u; j < k; ++j) {
            w[j] = w[j] * inv * norm.y;
        }
    }
}
"#;
