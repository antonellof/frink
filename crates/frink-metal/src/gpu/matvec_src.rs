//! MSL and launches for the Q8_0, `f32`, Q5_0 and Q4_0 matvecs.

use super::*;

/// ggml-metal `kernel_mul_mv_q8_0_f32` port: `N_R0=2` rows per
/// threadgroup, `NSG=4` simdgroups (128 threads) cooperating on the
/// same two rows, each thread owning `NQ=8` contiguous int8 quants of a
/// block per pass. Same dequant identity as
/// `frink_quant::dot_q8_0_f32_scalar` (34-byte block: 2-byte f16 scale
/// plus 32 int8 values). Replaces the legacy one-TG-per-row scalar kernel,
/// which left most of the memory system idle on Q8_0-heavy models
/// (TinyLlama Q8_0 decode was ~1.5x behind llama.cpp).
///
/// Cross-simdgroup reduction goes through 8 floats of threadgroup
/// memory (2 rows x 4 simdgroups). Host dispatches `ceil(n_rows/2)`
/// threadgroups of 128 threads with 32 bytes of TG memory.
///
/// Verified: compiled by the system Metal compiler and executed on a
/// real Apple M2 Pro GPU, matching the CPU reference exactly (see
/// module docs).
pub const Q8_0_MATVEC_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void q8_0_matvec(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& row_bytes [[buffer(3)]],
    constant uint& n_blocks_per_row [[buffer(4)]],
    constant uint& n_rows [[buffer(5)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    threadgroup float* partial [[threadgroup(0)]]
) {
    constexpr short NSG = 4;
    constexpr short nr0 = 2;
    constexpr short NQ = 8;

    const int nb = int(n_blocks_per_row);
    const int first_row = int(tgpig) * nr0;

    device const uchar* row_ptr[nr0];
    for (short row = 0; row < nr0; ++row) {
        row_ptr[row] = weights + (size_t)(first_row + row) * row_bytes;
    }

    // 4 threads per block (NQ=8 quants each), 8 blocks per simdgroup
    // pass, stride NSG*NQ = 32 blocks per threadgroup pass.
    const short ix = short(tiisg) / (32 / NQ); // 0..7: block within pass
    const short il = short(tiisg) % (32 / NQ); // 0..3: quant slice

    const int ib0 = int(sgitg) * NQ + ix;

    float sumf[nr0] = {0.0f, 0.0f};
    float yl[NQ];

    device const float* yb = x + ib0 * 32 + il * NQ;

    for (int ib = ib0; ib < nb; ib += NSG * NQ) {
        #pragma clang loop unroll(full)
        for (short i = 0; i < NQ; ++i) {
            yl[i] = yb[i];
        }

        for (short row = 0; row < nr0; ++row) {
            device const uchar* block = row_ptr[row] + (size_t)ib * 34u;
            device const char* qs = (device const char*)(block + 2) + il * NQ;

            float sumq = 0.0f;
            #pragma clang loop unroll(full)
            for (short i = 0; i < NQ; ++i) {
                sumq += float(qs[i]) * yl[i];
            }

            sumf[row] += sumq * float(*(device const half*)(block));
        }

        yb += NSG * NQ * 32;
    }

    for (short row = 0; row < nr0; ++row) {
        float s = simd_sum(sumf[row]);
        if (tiisg == 0) {
            partial[row * NSG + sgitg] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0 && tiisg == 0) {
        for (short row = 0; row < nr0; ++row) {
            if (first_row + row < int(n_rows)) {
                float total = 0.0f;
                for (short sg = 0; sg < NSG; ++sg) {
                    total += partial[row * NSG + sg];
                }
                out[first_row + row] = total;
            }
        }
    }
}
"#;

/// Runs the Q8_0 matvec kernel: `weights` is `rows` rows of
/// `row_bytes`-byte Q8_0-quantized data (GGML layout), `x` is the
/// dense `[cols]` input vector, returns the `[rows]` dot-product
/// output. `row_bytes` must equal `(cols / 32) * 34`.
pub fn launch_q8_0_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_matvec(
        Q8_0_MATVEC_KERNEL_SRC,
        "q8_0_matvec",
        34,
        32,
        weights,
        x,
        rows,
        row_bytes,
    )
}

/// The source of a plain type's matvec: [`F32_MATVEC_KERNEL_SRC`] says how
/// it runs.
macro_rules! plain_matvec_src {
    ($name:literal, $weight:literal) => {
        concat!(
            r#"
#include <metal_stdlib>
using namespace metal;

kernel void "#,
            $name,
            r#"(
    device const "#,
            $weight,
            r#"* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& cols [[buffer(3)]],
    constant uint& rows [[buffer(4)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint nsg [[simdgroups_per_threadgroup]]
) {
    // ggml N_R0 for f32 x f32. NSG comes from the dispatch (<= 8).
    constexpr uint NR0 = 2u;
    constexpr uint NW = 32u;
    constexpr uint MAX_NSG = 8u;
    threadgroup float part[NR0 * MAX_NSG];

    if (rows == 0u) return;
    const uint r0 = tgpig.x * NR0;
    if (r0 >= rows) return;

    const uint tid = sg * NW + lane;
    const uint nth = nsg * NW;

    // Clamp so the hot loop is branch-free; drop OOB rows at the write.
    uint rr[NR0];
    for (uint r = 0u; r < NR0; ++r) {
        rr[r] = min(r0 + r, rows - 1u);
    }

    // kernel_mul_mv_*_short: one thread a row, in order.
    if (cols < NW) {
        if (tid >= NR0 || r0 + tid >= rows) return;
        float sum = 0.0f;
        for (uint i = 0u; i < cols; ++i) {
            sum += float(weights[(size_t)(r0 + tid) * cols + i]) * x[i];
        }
        out[r0 + tid] = sum;
        return;
    }

    float sumf[NR0] = { 0.0f };
    for (uint i = tid; i < cols; i += nth) {
        const float xv = x[i];
        for (uint r = 0u; r < NR0; ++r) {
            sumf[r] += weights[(size_t)rr[r] * cols + i] * xv;
        }
    }

    for (uint r = 0u; r < NR0; ++r) {
        const float s = simd_sum(sumf[r]);
        if (lane == 0u) {
            part[r * MAX_NSG + sg] = s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < NR0) {
        float tot = 0.0f;
        for (uint g = 0u; g < nsg; ++g) {
            tot += part[lane * MAX_NSG + g];
        }
        if (r0 + lane < rows) {
            out[r0 + lane] = tot;
        }
    }
}
"#
        )
    };
}

/// CUDA-kernel-equivalent MSL source for a fused Q4_0 dequant+dot
/// kernel: same one-threadgroup-per-row / threadgroup-reduction
/// structure as `Q8_0_MATVEC_KERNEL_SRC`, but unpacking Q4_0's 18-byte
/// blocks (2-byte `half` scale + 16 bytes of packed 4-bit nibbles, low
/// nibble = element `i`, high nibble = element `i+16`, both biased by
/// -8) to mirror `frink_quant::dot_q4_0_f32_scalar`'s exact math and
/// Dense f32 matvec (every MoE GGUF ships the router `ffn_gate_inp` as
/// F32, so this is on the decode hot path 16-plus times per token).
///
/// ggml-metal `kernel_mul_mv_t_t_impl<float, float>` port: `NR0 = 2`
/// output rows per threadgroup, `NSG` simdgroups splitting the reduction
/// axis between them, per-lane partials folded by `simd_sum` and then
/// across simdgroups through threadgroup memory
/// (`helper_mv_reduce_and_write`). Consecutive lanes read consecutive
/// columns, so every load coalesces.
///
/// It replaces a one-thread-per-row kernel, which for a `64 x 2048`
/// router meant the entire GEMM ran as a *single* 64-thread threadgroup
/// on one GPU core with each lane striding its own 8 KB row: ~1.1-1.8
/// ms/tok on OLMoE (see the MoE decode diagnosis in
/// `4dc195e5:docs/plans/llama-cpp-parity-push.md`).
///
/// Host dispatches `ceil(rows/2)` threadgroups of `32 * nsg` threads.
pub const F32_MATVEC_KERNEL_SRC: &str = plain_matvec_src!("f32_matvec", "float");

/// The same over half rows, widened as they are read
/// (`kernel_mul_mv_f16_f32`).
pub const F16_MATVEC_KERNEL_SRC: &str = plain_matvec_src!("f16_matvec", "half");

/// ggml-metal `kernel_mul_mv_q4_0_f32` / `mul_vec_q_n_f32_impl` port:
/// `N_R0=4` rows per simdgroup, `NSG=2` simdgroups (64 threads → 8 rows
/// per TG). Same half-block `yl` packing and nibble dequant as the MoE
/// `*_id` kernels / `frink_quant::dot_q4_0_f32_scalar`. Replaces the
/// legacy one-TG-per-row scalar kernel — OLMoE Q/K/V/O + embd/lm_head
/// all go through this path.
///
/// Host dispatches `ceil(n_rows/8)` threadgroups of 64 threads.
///
/// Verified: see `launch_q4_0_matvec_matches_cpu_reference`.
/// Q5_0 matrix-vector product.
///
/// Q5_0 has had a Metal simdgroup GEMM (`q5_0_mul_mm_sg`) for some time,
/// so a Q5_0 checkpoint ran its PREFILL on the GPU while every DECODE
/// step fell back to the CPU for want of this kernel -- the half of the
/// run that dominates wall-clock for an interactive session.
///
/// Deliberately written straight rather than in the nibble-packed style
/// of `Q4_0_MATVEC_KERNEL_SRC`. That kernel folds the `/256`, `/16` and
/// `/4096` scaling into the activation so it can mask four nibbles out
/// of one `ushort` at once; Q5_0's fifth bit lives in a separate 32-bit
/// `qh` field indexed differently for the low and high halves, so the
/// same trick needs two more shift chains and is much easier to get
/// subtly wrong. The dequantisation here is `ggml`'s reference form.
///
/// One block per lane, 32 lanes striding the row: simpler than Q4_0's
/// half-block split and correct for any block count, including rows
/// whose block count is not a multiple of the simdgroup width.
pub const Q5_0_MATVEC_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float q5_0_mv_dot(device const uchar* block, thread const float* yl) {
    const float d = float(*(device const half*)block);
    const uint qh = uint(block[2]) | (uint(block[3]) << 8)
        | (uint(block[4]) << 16) | (uint(block[5]) << 24);
    device const uchar* qs = block + 6;
    float acc = 0.0f;
    for (uint j = 0u; j < 16u; ++j) {
        // ggml `dequantize_row_q5_0`: the low half takes bit `j` of qh
        // shifted up into position 4, the high half takes bit `j + 16`
        // shifted down into it.
        const uint xh_0 = ((qh >> j) << 4) & 0x10u;
        const uint xh_1 = (qh >> (j + 12u)) & 0x10u;
        const int x0 = int((uint(qs[j]) & 0x0Fu) | xh_0) - 16;
        const int x1 = int((uint(qs[j]) >> 4) | xh_1) - 16;
        acc += yl[j] * float(x0) + yl[j + 16u] * float(x1);
    }
    return d * acc;
}

kernel void q5_0_matvec(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& row_bytes [[buffer(3)]],
    constant uint& n_blocks_per_row [[buffer(4)]],
    constant uint& n_rows [[buffer(5)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NR = 4u;
    constexpr uint NSG = 2u;
    const uint first_row = (tgpig * NSG + sg) * NR;
    if (first_row >= n_rows) return;

    float acc[NR] = { 0.0f };
    for (uint b = lane; b < n_blocks_per_row; b += 32u) {
        float yl[32];
        device const float* yb = x + b * 32u;
        for (uint i = 0u; i < 32u; ++i) {
            yl[i] = yb[i];
        }
        for (uint rr = 0u; rr < NR; ++rr) {
            const uint row = first_row + rr;
            if (row >= n_rows) continue;
            device const uchar* block =
                weights + (size_t)row * row_bytes + (size_t)b * 22u;
            acc[rr] += q5_0_mv_dot(block, yl);
        }
    }
    for (uint rr = 0u; rr < NR; ++rr) {
        const uint row = first_row + rr;
        const float sum = simd_sum(acc[rr]);
        if (lane == 0u && row < n_rows) {
            out[row] = sum;
        }
    }
}
"#;

/// llama.cpp `mul_mv_id` slot-parallel MoE matvec for Q5_0 packed planes.
pub const Q5_0_MOE_MATVEC_ID_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float q5_0_mv_dot(device const uchar* block, thread const float* yl) {
    const float d = float(*(device const half*)block);
    const uint qh = uint(block[2]) | (uint(block[3]) << 8)
        | (uint(block[4]) << 16) | (uint(block[5]) << 24);
    device const uchar* qs = block + 6;
    float acc = 0.0f;
    for (uint j = 0u; j < 16u; ++j) {
        const uint xh_0 = ((qh >> j) << 4) & 0x10u;
        const uint xh_1 = (qh >> (j + 12u)) & 0x10u;
        const int x0 = int((uint(qs[j]) & 0x0Fu) | xh_0) - 16;
        const int x1 = int((uint(qs[j]) >> 4) | xh_1) - 16;
        acc += yl[j] * float(x0) + yl[j + 16u] * float(x1);
    }
    return d * acc;
}

kernel void q5_0_moe_matvec_id(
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
    constexpr uint NR = 4u;
    constexpr uint NSG = 2u;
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
        const uint row = min(first_row + rr, n_rows > 0u ? n_rows - 1u : 0u);
        ax[rr] = w + (size_t)row * row_bytes;
    }
    for (uint b = lane; b < n_blocks; b += 32u) {
        float yl[32];
        device const float* yb = x + (size_t)token * x_stride + b * 32u;
        for (uint i = 0u; i < 32u; ++i) {
            yl[i] = yb[i];
        }
        for (uint rr = 0u; rr < NR; ++rr) {
            const uint row = first_row + rr;
            if (row >= n_rows) continue;
            acc[rr] += q5_0_mv_dot(ax[rr] + (size_t)b * 22u, yl);
        }
    }
    for (uint rr = 0u; rr < NR; ++rr) {
        const uint row = first_row + rr;
        const float sum = simd_sum(acc[rr]);
        if (lane == 0u && row < n_rows) {
            out[(size_t)slot * n_rows + row] = sum;
        }
    }
}

kernel void q5_0_moe_down_id(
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
    for (uint b = lane; b < n_blocks; b += 32u) {
        float yl[32];
        device const float* yb = xa + b * 32u;
        for (uint i = 0u; i < 32u; ++i) {
            yl[i] = yb[i];
        }
        for (uint rr = 0u; rr < NR; ++rr) {
            const uint row = first_row + rr;
            if (row >= hidden_rows) continue;
            acc[rr] += q5_0_mv_dot(ax[rr] + (size_t)b * 22u, yl);
        }
    }
    for (uint rr = 0u; rr < NR; ++rr) {
        const uint row = first_row + rr;
        const float sum = simd_sum(acc[rr]);
        if (lane == 0u && row < hidden_rows) {
            expert_out[(size_t)slot * hidden_rows + row] = sum;
        }
    }
}
"#;

pub const Q4_0_MATVEC_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline float q4_0_mv_half_dot(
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

kernel void q4_0_matvec(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& row_bytes [[buffer(3)]],
    constant uint& n_blocks_per_row [[buffer(4)]],
    constant uint& n_rows [[buffer(5)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]
) {
    constexpr uint NR = 4u;
    constexpr uint NSG = 2u;
    const uint first_row = (tgpig * NSG + sg) * NR;
    if (first_row >= n_rows) return;

    float acc[NR] = { 0.0f };
    const uint ix = lane / 2u;
    const uint il = (lane % 2u) * 8u;
    device const float* yb = x + ix * 32u + il;
    for (uint b = ix; b < n_blocks_per_row; b += 16u) {
        float yl[16];
        float sumy = 0.0f;
        for (uint i = 0u; i < 8u; i += 2u) {
            sumy += yb[i] + yb[i + 1u] + yb[i + 16u] + yb[i + 17u];
            yl[i] = yb[i];
            yl[i + 1u] = yb[i + 1u] / 256.0f;
            yl[i + 8u] = yb[i + 16u] / 16.0f;
            yl[i + 9u] = yb[i + 17u] / 4096.0f;
        }
        for (uint rr = 0u; rr < NR; ++rr) {
            const uint row = first_row + rr;
            if (row >= n_rows) continue;
            device const uchar* block =
                weights + (size_t)row * row_bytes + (size_t)b * 18u;
            acc[rr] += q4_0_mv_half_dot(block, sumy, yl, il);
        }
        yb += 16u * 32u;
    }
    for (uint rr = 0u; rr < NR; ++rr) {
        const uint row = first_row + rr;
        const float sum = simd_sum(acc[rr]);
        if (lane == 0u && row < n_rows) {
            out[row] = sum;
        }
    }
}
"#;
