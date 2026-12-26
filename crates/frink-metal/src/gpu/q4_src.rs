//! Q4_0 and Q4_K: the MSL, the first launches, and the by-id matvecs.

use super::*;

/// Launches the Q4_0 matvec kernel. Verified on a real Apple M2 Pro GPU
/// -- see `Q4_0_MATVEC_KERNEL_SRC`'s doc comment.
pub fn launch_q4_0_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_matvec(
        Q4_0_MATVEC_KERNEL_SRC,
        "q4_0_matvec",
        18,
        32,
        weights,
        x,
        rows,
        row_bytes,
    )
}

/// Q4_0 multi-activation matmul (prefill weight-reuse path).
///
/// Correctness-first: same dequant as [`Q4_0_MATVEC_KERNEL_SRC`]
/// (`scale * (nibble - 8)`), one threadgroup per weight row, threads
/// stride over Q4_0 blocks and accumulate into a small batch tile
/// (`NB=8`) before a simd_sum reduce. Not ggml-metal's simdgroup
/// `mul_mm` tile (that scaffold returned zeros on M2 — kept out until
/// indexing matches). Host flattens `x_batch` as `[batch, cols]`,
/// returns `[batch, rows]`.
pub const Q4_0_MUL_MM_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void q4_0_mul_mm(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& row_bytes [[buffer(3)]],
    constant uint& n_blocks_per_row [[buffer(4)]],
    constant uint& n_rows [[buffer(5)]],
    constant uint& batch_size [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    threadgroup float* partial [[threadgroup(0)]]
) {
    if (row >= n_rows) {
        return;
    }
    constexpr short NB = 8;
    const int cols = int(n_blocks_per_row) * 32;
    device const uchar* row_ptr = weights + (size_t)row * row_bytes;

    for (int bt = 0; bt < int(batch_size); bt += NB) {
        float acc[8];
        for (short b = 0; b < NB; ++b) {
            acc[b] = 0.0f;
        }
        for (uint blk = tid; blk < n_blocks_per_row; blk += tg_size) {
            device const uchar* block = row_ptr + blk * 18u;
            const float scale = float(*(device const half*)block);
            const uint base = blk * 32u;
            for (short b = 0; b < NB; ++b) {
                const int batch_idx = bt + b;
                if (batch_idx >= int(batch_size)) {
                    break;
                }
                device const float* xb = x + (size_t)batch_idx * cols + base;
                float block_acc = 0.0f;
                for (uint i = 0; i < 16u; i++) {
                    const uchar byte = block[2 + i];
                    const int lo = (int)(byte & 0x0Fu) - 8;
                    const int hi = (int)((byte >> 4) & 0x0Fu) - 8;
                    block_acc += float(lo) * xb[i];
                    block_acc += float(hi) * xb[i + 16];
                }
                acc[b] += block_acc * scale;
            }
        }
        for (short b = 0; b < NB; ++b) {
            const int batch_idx = bt + b;
            if (batch_idx >= int(batch_size)) {
                break;
            }
            partial[tid] = acc[b];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float s = simd_sum(acc[b]);
            if ((tid & 31u) == 0u) {
                partial[tid / 32u] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float total = 0.0f;
                const uint nsg = (tg_size + 31u) / 32u;
                for (uint i = 0u; i < nsg; i++) {
                    total += partial[i];
                }
                out[(size_t)batch_idx * n_rows + row] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
"#;

/// Launches Q4_0 multi-activation matmul (see [`Q4_0_MUL_MM_KERNEL_SRC`]).
///
/// Dequant matches [`Q4_0_MATVEC_KERNEL_SRC`]. `x_batch` is `[batch, cols]`;
/// returns `[batch, rows]`.
pub fn launch_q4_0_mul_mm(
    weights: &[u8],
    x_batch: &[f32],
    rows: usize,
    row_bytes: usize,
    batch_size: usize,
) -> Result<Vec<f32>, MetalError> {
    if batch_size == 0 {
        return Ok(Vec::new());
    }
    let n_blocks_per_row = row_bytes / 18;
    let cols = n_blocks_per_row * 32;
    assert_eq!(weights.len(), rows * row_bytes);
    assert_eq!(x_batch.len(), batch_size * cols);

    let shared = shared_metal()?;
    let device = &shared.device;
    let queue = &shared.queue;

    let mut x_owned = x_batch.to_vec();
    let x_buf = unsafe {
        device.newBufferWithBytes_length_options(
            NonNull::new(x_owned.as_mut_ptr() as *mut _).unwrap(),
            x_owned.len() * 4,
            MTLResourceOptions::StorageModeShared,
        )
    }
    .ok_or(MetalError::BufferAllocFailed)?;

    let weights_buf = resident_weight_buffer(device, weights)?;
    let out_elems = batch_size * rows;
    let out_scratch = borrow_scratch(device, out_elems * 4, MTLResourceOptions::StorageModeShared)?;
    let out_buf = out_scratch.get();

    let cmd_buf = queue.commandBuffer().ok_or(MetalError::CommandFailed)?;
    let enc = cmd_buf
        .computeCommandEncoder()
        .ok_or(MetalError::CommandFailed)?;

    encode_q4_0_mul_mm(
        &enc,
        device,
        &weights_buf,
        &x_buf,
        out_buf,
        row_bytes,
        n_blocks_per_row,
        rows,
        batch_size,
    )?;
    enc.endEncoding();
    cmd_buf.commit();
    crate::dispatch::wait_counted(&cmd_buf);

    let out_ptr = out_buf.contents();
    let out_slice =
        unsafe { std::slice::from_raw_parts(out_ptr.as_ptr() as *const f32, out_elems) };
    Ok(out_slice.to_vec())
}

/// Encode one `q4_0_mul_mm` dispatch (caller owns encoder barriers).
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_q4_0_mul_mm(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    weights_buf: &ResidentWeightBuffer,
    x_buf: &ProtocolObject<dyn MTLBuffer>,
    out_buf: &ProtocolObject<dyn MTLBuffer>,
    row_bytes: usize,
    n_blocks_per_row: usize,
    rows: usize,
    batch_size: usize,
) -> Result<(), MetalError> {
    let pipeline = ensure_pipeline(device, Q4_0_MUL_MM_KERNEL_SRC, "q4_0_mul_mm")?;
    let tg = 64u32;
    unsafe {
        enc.setComputePipelineState(&pipeline.0);
        enc.setBuffer_offset_atIndex(Some(&weights_buf.buffer), weights_buf.weight_offset, 0);
        enc.setBuffer_offset_atIndex(Some(x_buf), 0, 1);
        enc.setBuffer_offset_atIndex(Some(out_buf), 0, 2);
        let mut row_bytes_u32 = row_bytes as u32;
        enc.setBytes_length_atIndex(
            NonNull::new(&mut row_bytes_u32 as *mut u32 as *mut _).unwrap(),
            4,
            3,
        );
        let mut n_blocks_u32 = n_blocks_per_row as u32;
        enc.setBytes_length_atIndex(
            NonNull::new(&mut n_blocks_u32 as *mut u32 as *mut _).unwrap(),
            4,
            4,
        );
        let mut n_rows_u32 = rows as u32;
        enc.setBytes_length_atIndex(
            NonNull::new(&mut n_rows_u32 as *mut u32 as *mut _).unwrap(),
            4,
            5,
        );
        let mut batch_u32 = batch_size as u32;
        enc.setBytes_length_atIndex(
            NonNull::new(&mut batch_u32 as *mut u32 as *mut _).unwrap(),
            4,
            6,
        );
        enc.setThreadgroupMemoryLength_atIndex((tg as usize) * 4, 0);
    }

    dispatch_counted(
        enc,
        MTLSize {
            width: rows,
            height: 1,
            depth: 1,
        },
        MTLSize {
            width: tg as usize,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

/// ggml-metal `kernel_mul_mv_q4_K_f32` port: `N_R0=2` rows per simdgroup,
/// `NSG=2` simdgroups per TG (4 rows / 64 threads). Register-local `yl`/`yh`
/// activation packs (no shared-`x` tile) with masked nibble dots — same
/// dequant identity as `frink_quant::dot_q4_k_f32_scalar`. Host dispatches
/// `ceil(n_rows/4)` threadgroups of 64 threads.
///
/// Verified: compiled by the system Metal compiler and executed on a
/// real Apple M2 Pro GPU, matching the CPU reference exactly (see
/// `launch_q4_k_matvec_matches_cpu_reference`).
pub const Q4_K_MATVEC_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void q4_k_matvec(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& row_bytes [[buffer(3)]],
    constant uint& n_blocks_per_row [[buffer(4)]],
    constant uint& n_rows [[buffer(5)]],
    uint tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    constexpr short NSG = 2;
    constexpr short nr0 = 2;
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const short ix = tiisg / 8;  // 0...3
    const short it = tiisg % 8;  // 0...7
    const short iq = it / 4;     // 0 or 1
    const short ir = it % 4;     // 0...3

    const int first_row = int(tgpig * NSG + sgitg) * nr0;
    const int nb = int(n_blocks_per_row);

    float yl[16];
    float yh[16];
    float sumf[2] = {0.0f, 0.0f};

    device const float* y4 = x + ix * 256 + 64 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = float4(0.0f);

        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i + 0];
            sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i + 32];
            sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128];
            sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160];
            sumy[3] += yh[i + 8];
        }

        device const uchar* block0 =
            weights + (size_t)first_row * row_bytes + (size_t)ib * 144u;
        device const uint16_t* sc =
            (device const uint16_t*)(block0 + 4) + iq;
        device const uint16_t* q1 =
            (device const uint16_t*)(block0 + 16) + 16 * iq + 4 * ir;
        device const half* dh = (device const half*)(block0);

        uint16_t sc16[4];
        thread const uint8_t* sc8 = (thread const uint8_t*)sc16;

        for (short row = 0; row < nr0; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            device const uint16_t* q2 = q1 + 32;

            float4 acc1 = float4(0.0f);
            float4 acc2 = float4(0.0f);

            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2 * i + 0] * float(q1[i] & 0x000F);
                acc1[1] += yl[2 * i + 1] * float(q1[i] & 0x0F00);
                acc1[2] += yl[2 * i + 8] * float(q1[i] & 0x00F0);
                acc1[3] += yl[2 * i + 9] * float(q1[i] & 0xF000);
                acc2[0] += yh[2 * i + 0] * float(q2[i] & 0x000F);
                acc2[1] += yh[2 * i + 1] * float(q2[i] & 0x0F00);
                acc2[2] += yh[2 * i + 8] * float(q2[i] & 0x00F0);
                acc2[3] += yh[2 * i + 9] * float(q2[i] & 0xF000);
            }

            sumf[row] += float(dh[0])
                    * ((acc1[0] + (1.0f / 256.0f) * acc1[1]) * float(sc8[0])
                        + (acc1[2] + (1.0f / 256.0f) * acc1[3]) * float(sc8[1])
                            * (1.0f / 16.0f)
                        + (acc2[0] + (1.0f / 256.0f) * acc2[1]) * float(sc8[4])
                        + (acc2[2] + (1.0f / 256.0f) * acc2[3]) * float(sc8[5])
                            * (1.0f / 16.0f))
                - float(dh[1])
                    * (sumy[0] * float(sc8[2]) + sumy[1] * float(sc8[3])
                        + sumy[2] * float(sc8[6]) + sumy[3] * float(sc8[7]));

            q1 += row_bytes / 2;
            sc += row_bytes / 2;
            dh += row_bytes / 2;
        }

        y4 += 4 * 256;
    }

    for (int row = 0; row < nr0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < int(n_rows)) {
            out[first_row + row] = sum_all;
        }
    }
}
"#;

/// llama.cpp `mul_mv_id` slot-parallel MoE matvec for Q4_K packed planes.
pub const Q4_K_MOE_MATVEC_ID_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void q4_k_moe_matvec_id(
    device const uchar* w_all [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const int* ids [[buffer(3)]],
    constant uint& row_bytes [[buffer(4)]],
    constant uint& n_blocks_per_row [[buffer(5)]],
    constant uint& n_rows [[buffer(6)]],
    constant uint& top_k [[buffer(7)]],
    constant uint& expert_stride [[buffer(8)]],
    constant uint& n_tokens [[buffer(9)]],
    constant uint& x_stride [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    constexpr short NSG = 2;
    constexpr short nr0 = 2;
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const uint slot = tgpig.z;
    const uint n_slots = n_tokens * top_k;
    if (slot >= n_slots) return;
    const uint token = slot / top_k;
    const uint eid = uint(ids[slot]);
    device const uchar* weights = w_all + (size_t)eid * expert_stride;

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;

    const int first_row = int(tgpig.x * NSG + sgitg) * nr0;
    const int nb = int(n_blocks_per_row);

    float yl[16];
    float yh[16];
    float sumf[2] = {0.0f, 0.0f};

    device const float* y4 = x + (size_t)token * x_stride + ix * 256 + 64 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = float4(0.0f);

        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i + 0];
            sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i + 32];
            sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128];
            sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160];
            sumy[3] += yh[i + 8];
        }

        device const uchar* block0 =
            weights + (size_t)first_row * row_bytes + (size_t)ib * 144u;
        device const uint16_t* sc =
            (device const uint16_t*)(block0 + 4) + iq;
        device const uint16_t* q1 =
            (device const uint16_t*)(block0 + 16) + 16 * iq + 4 * ir;
        device const half* dh = (device const half*)(block0);

        uint16_t sc16[4];
        thread const uint8_t* sc8 = (thread const uint8_t*)sc16;

        for (short row = 0; row < nr0; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            device const uint16_t* q2 = q1 + 32;

            float4 acc1 = float4(0.0f);
            float4 acc2 = float4(0.0f);

            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2 * i + 0] * float(q1[i] & 0x000F);
                acc1[1] += yl[2 * i + 1] * float(q1[i] & 0x0F00);
                acc1[2] += yl[2 * i + 8] * float(q1[i] & 0x00F0);
                acc1[3] += yl[2 * i + 9] * float(q1[i] & 0xF000);
                acc2[0] += yh[2 * i + 0] * float(q2[i] & 0x000F);
                acc2[1] += yh[2 * i + 1] * float(q2[i] & 0x0F00);
                acc2[2] += yh[2 * i + 8] * float(q2[i] & 0x00F0);
                acc2[3] += yh[2 * i + 9] * float(q2[i] & 0xF000);
            }

            sumf[row] += float(dh[0])
                    * ((acc1[0] + (1.0f / 256.0f) * acc1[1]) * float(sc8[0])
                        + (acc1[2] + (1.0f / 256.0f) * acc1[3]) * float(sc8[1])
                            * (1.0f / 16.0f)
                        + (acc2[0] + (1.0f / 256.0f) * acc2[1]) * float(sc8[4])
                        + (acc2[2] + (1.0f / 256.0f) * acc2[3]) * float(sc8[5])
                            * (1.0f / 16.0f))
                - float(dh[1])
                    * (sumy[0] * float(sc8[2]) + sumy[1] * float(sc8[3])
                        + sumy[2] * float(sc8[6]) + sumy[3] * float(sc8[7]));

            q1 += row_bytes / 2;
            sc += row_bytes / 2;
            dh += row_bytes / 2;
        }

        y4 += 4 * 256;
    }

    for (int row = 0; row < nr0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < int(n_rows)) {
            out[(size_t)slot * n_rows + first_row + row] = sum_all;
        }
    }
}

kernel void q4_k_moe_down_id(
    device const uchar* down_all [[buffer(0)]],
    device const float* act [[buffer(1)]],
    device float* expert_out [[buffer(2)]],
    device const int* ids [[buffer(3)]],
    constant uint& row_bytes [[buffer(4)]],
    constant uint& n_blocks_per_row [[buffer(5)]],
    constant uint& hidden_rows [[buffer(6)]],
    constant uint& ffn_rows [[buffer(7)]],
    constant uint& top_k [[buffer(8)]],
    constant uint& expert_stride [[buffer(9)]],
    constant uint& n_tokens [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]]
) {
    constexpr short NSG = 2;
    constexpr short nr0 = 2;
    constexpr uint16_t kmask1 = 0x3f3f;
    constexpr uint16_t kmask2 = 0x0f0f;
    constexpr uint16_t kmask3 = 0xc0c0;

    const uint slot = tgpig.z;
    const uint n_slots = n_tokens * top_k;
    if (slot >= n_slots) return;
    const uint eid = uint(ids[slot]);
    device const uchar* weights = down_all + (size_t)eid * expert_stride;
    device const float* xa = act + (size_t)slot * ffn_rows;

    const short ix = tiisg / 8;
    const short it = tiisg % 8;
    const short iq = it / 4;
    const short ir = it % 4;

    const int first_row = int(tgpig.x * NSG + sgitg) * nr0;
    const int nb = int(n_blocks_per_row);

    float yl[16];
    float yh[16];
    float sumf[2] = {0.0f, 0.0f};

    device const float* y4 = xa + ix * 256 + 64 * iq + 8 * ir;

    for (int ib = ix; ib < nb; ib += 4) {
        float4 sumy = float4(0.0f);

        #pragma clang loop unroll(full)
        for (short i = 0; i < 8; ++i) {
            yl[i + 0] = y4[i + 0];
            sumy[0] += yl[i + 0];
            yl[i + 8] = y4[i + 32];
            sumy[1] += yl[i + 8];
            yh[i + 0] = y4[i + 128];
            sumy[2] += yh[i + 0];
            yh[i + 8] = y4[i + 160];
            sumy[3] += yh[i + 8];
        }

        device const uchar* block0 =
            weights + (size_t)first_row * row_bytes + (size_t)ib * 144u;
        device const uint16_t* sc =
            (device const uint16_t*)(block0 + 4) + iq;
        device const uint16_t* q1 =
            (device const uint16_t*)(block0 + 16) + 16 * iq + 4 * ir;
        device const half* dh = (device const half*)(block0);

        uint16_t sc16[4];
        thread const uint8_t* sc8 = (thread const uint8_t*)sc16;

        for (short row = 0; row < nr0; row++) {
            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

            device const uint16_t* q2 = q1 + 32;

            float4 acc1 = float4(0.0f);
            float4 acc2 = float4(0.0f);

            #pragma clang loop unroll(full)
            for (short i = 0; i < 4; ++i) {
                acc1[0] += yl[2 * i + 0] * float(q1[i] & 0x000F);
                acc1[1] += yl[2 * i + 1] * float(q1[i] & 0x0F00);
                acc1[2] += yl[2 * i + 8] * float(q1[i] & 0x00F0);
                acc1[3] += yl[2 * i + 9] * float(q1[i] & 0xF000);
                acc2[0] += yh[2 * i + 0] * float(q2[i] & 0x000F);
                acc2[1] += yh[2 * i + 1] * float(q2[i] & 0x0F00);
                acc2[2] += yh[2 * i + 8] * float(q2[i] & 0x00F0);
                acc2[3] += yh[2 * i + 9] * float(q2[i] & 0xF000);
            }

            sumf[row] += float(dh[0])
                    * ((acc1[0] + (1.0f / 256.0f) * acc1[1]) * float(sc8[0])
                        + (acc1[2] + (1.0f / 256.0f) * acc1[3]) * float(sc8[1])
                            * (1.0f / 16.0f)
                        + (acc2[0] + (1.0f / 256.0f) * acc2[1]) * float(sc8[4])
                        + (acc2[2] + (1.0f / 256.0f) * acc2[3]) * float(sc8[5])
                            * (1.0f / 16.0f))
                - float(dh[1])
                    * (sumy[0] * float(sc8[2]) + sumy[1] * float(sc8[3])
                        + sumy[2] * float(sc8[6]) + sumy[3] * float(sc8[7]));

            q1 += row_bytes / 2;
            sc += row_bytes / 2;
            dh += row_bytes / 2;
        }

        y4 += 4 * 256;
    }

    for (int row = 0; row < nr0; ++row) {
        float sum_all = simd_sum(sumf[row]);
        if (tiisg == 0 && first_row + row < int(hidden_rows)) {
            expert_out[(size_t)slot * hidden_rows + first_row + row] = sum_all;
        }
    }
}
"#;

/// llama.cpp `mul_mv_id` slot-parallel MoE matvec for Q8_0 packed planes.
pub const Q8_0_MOE_MATVEC_ID_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

kernel void q8_0_moe_matvec_id(
    device const uchar* w_all [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    device const int* ids [[buffer(3)]],
    constant uint& row_bytes [[buffer(4)]],
    constant uint& n_blocks_per_row [[buffer(5)]],
    constant uint& n_rows [[buffer(6)]],
    constant uint& top_k [[buffer(7)]],
    constant uint& expert_stride [[buffer(8)]],
    constant uint& n_tokens [[buffer(9)]],
    constant uint& x_stride [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    threadgroup float* partial [[threadgroup(0)]]
) {
    constexpr short NSG = 4;
    constexpr short nr0 = 2;
    constexpr short NQ = 8;

    const uint slot = tgpig.z;
    const uint n_slots = n_tokens * top_k;
    if (slot >= n_slots) return;
    const uint token = slot / top_k;
    const uint eid = uint(ids[slot]);
    device const uchar* weights = w_all + (size_t)eid * expert_stride;

    const int nb = int(n_blocks_per_row);
    const int first_row = int(tgpig.x) * nr0;

    device const uchar* row_ptr[nr0];
    for (short row = 0; row < nr0; ++row) {
        row_ptr[row] = weights + (size_t)(first_row + row) * row_bytes;
    }

    const short ix = short(tiisg) / (32 / NQ);
    const short il = short(tiisg) % (32 / NQ);

    const int ib0 = int(sgitg) * NQ + ix;

    float sumf[nr0] = {0.0f, 0.0f};
    float yl[NQ];

    device const float* yb = x + (size_t)token * x_stride + ib0 * 32 + il * NQ;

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
                out[(size_t)slot * n_rows + first_row + row] = total;
            }
        }
    }
}

kernel void q8_0_moe_down_id(
    device const uchar* down_all [[buffer(0)]],
    device const float* act [[buffer(1)]],
    device float* expert_out [[buffer(2)]],
    device const int* ids [[buffer(3)]],
    constant uint& row_bytes [[buffer(4)]],
    constant uint& n_blocks_per_row [[buffer(5)]],
    constant uint& hidden_rows [[buffer(6)]],
    constant uint& ffn_rows [[buffer(7)]],
    constant uint& top_k [[buffer(8)]],
    constant uint& expert_stride [[buffer(9)]],
    constant uint& n_tokens [[buffer(10)]],
    uint3 tgpig [[threadgroup_position_in_grid]],
    uint tiisg [[thread_index_in_simdgroup]],
    uint sgitg [[simdgroup_index_in_threadgroup]],
    threadgroup float* partial [[threadgroup(0)]]
) {
    constexpr short NSG = 4;
    constexpr short nr0 = 2;
    constexpr short NQ = 8;

    const uint slot = tgpig.z;
    const uint n_slots = n_tokens * top_k;
    if (slot >= n_slots) return;
    const uint eid = uint(ids[slot]);
    device const uchar* weights = down_all + (size_t)eid * expert_stride;
    device const float* xa = act + (size_t)slot * ffn_rows;

    const int nb = int(n_blocks_per_row);
    const int first_row = int(tgpig.x) * nr0;

    device const uchar* row_ptr[nr0];
    for (short row = 0; row < nr0; ++row) {
        row_ptr[row] = weights + (size_t)(first_row + row) * row_bytes;
    }

    const short ix = short(tiisg) / (32 / NQ);
    const short il = short(tiisg) % (32 / NQ);

    const int ib0 = int(sgitg) * NQ + ix;

    float sumf[nr0] = {0.0f, 0.0f};
    float yl[NQ];

    device const float* yb = xa + ib0 * 32 + il * NQ;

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
            if (first_row + row < int(hidden_rows)) {
                float total = 0.0f;
                for (short sg = 0; sg < NSG; ++sg) {
                    total += partial[row * NSG + sg];
                }
                expert_out[(size_t)slot * hidden_rows + first_row + row] = total;
            }
        }
    }
}
"#;

/// Launches the Q4_K matvec kernel. Verified on a real Apple M2 Pro GPU
/// -- see `Q4_K_MATVEC_KERNEL_SRC`'s doc comment.
pub fn launch_q4_k_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_matvec(
        Q4_K_MATVEC_KERNEL_SRC,
        "q4_k_matvec",
        144,
        256,
        weights,
        x,
        rows,
        row_bytes,
    )
}

/// Q4_K multi-activation matmul (prefill weight-reuse path).
///
/// Correctness-first, same shape as [`Q4_0_MUL_MM_KERNEL_SRC`]: one
/// threadgroup per weight row, threads stride over the row's Q4_K blocks
/// and accumulate an `NB`-wide batch tile before a `simd_sum` reduce, so
/// each row's quantized bytes are read once and reused across the batch.
/// The per-block dequant is the exact `frink_quant::dot_q4_k_f32_scalar`
/// identity (6-bit packed scales/mins via `q4_k_scale_min`), so results
/// match [`Q4_K_MATVEC_KERNEL_SRC`]. This is deliberately *not*
/// ggml-metal's `simdgroup_matrix` tile -- that scaffold produced wrong
/// dequant on M2, so it is kept out until its indexing is proven.
///
/// Host flattens `x_batch` as `[batch, cols]`; returns `[batch, rows]`.
pub const Q4_K_MUL_MM_KERNEL_SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;

inline uchar2 q4_k_scale_min(uint j, device const uchar* scales) {
    if (j < 4u) {
        return uchar2(scales[j] & 63u, scales[j + 4u] & 63u);
    }
    return uchar2(
        (scales[j + 4u] & 0x0Fu) | ((scales[j - 4u] >> 6u) << 4u),
        (scales[j + 4u] >> 4u) | ((scales[j] >> 6u) << 4u));
}

kernel void q4_k_mul_mm(
    device const uchar* weights [[buffer(0)]],
    device const float* x [[buffer(1)]],
    device float* out [[buffer(2)]],
    constant uint& row_bytes [[buffer(3)]],
    constant uint& n_blocks_per_row [[buffer(4)]],
    constant uint& n_rows [[buffer(5)]],
    constant uint& batch_size [[buffer(6)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    threadgroup float* partial [[threadgroup(0)]]
) {
    if (row >= n_rows) {
        return;
    }
    constexpr short NB = 8;
    const int cols = int(n_blocks_per_row) * 256;
    device const uchar* row_ptr = weights + (size_t)row * row_bytes;

    for (int bt = 0; bt < int(batch_size); bt += NB) {
        float acc[8];
        for (short b = 0; b < NB; ++b) {
            acc[b] = 0.0f;
        }
        for (uint blk = tid; blk < n_blocks_per_row; blk += tg_size) {
            device const uchar* block = row_ptr + (size_t)blk * 144u;
            const float d = float(*(device const half*)block);
            const float dmin = float(*(device const half*)(block + 2));
            device const uchar* scales = block + 4;
            device const uchar* qs = block + 16;
            const uint base = blk * 256u;
            for (short b = 0; b < NB; ++b) {
                const int batch_idx = bt + b;
                if (batch_idx >= int(batch_size)) {
                    break;
                }
                device const float* xb = x + (size_t)batch_idx * cols + base;
                float block_acc = 0.0f;
                uint q_off = 0u;
                uint xoff = 0u;
                for (short is = 0; is < 8; is += 2) {
                    const uchar2 sm1 = q4_k_scale_min(uint(is), scales);
                    const uchar2 sm2 = q4_k_scale_min(uint(is) + 1u, scales);
                    const float d1 = d * float(sm1.x);
                    const float min1 = dmin * float(sm1.y);
                    const float d2 = d * float(sm2.x);
                    const float min2 = dmin * float(sm2.y);
                    for (short l = 0; l < 32; ++l) {
                        block_acc += (d1 * float(qs[q_off + l] & 0x0Fu) - min1) * xb[xoff + l];
                    }
                    for (short l = 0; l < 32; ++l) {
                        block_acc += (d2 * float(qs[q_off + l] >> 4) - min2) * xb[xoff + 32 + l];
                    }
                    q_off += 32u;
                    xoff += 64u;
                }
                acc[b] += block_acc;
            }
        }
        for (short b = 0; b < NB; ++b) {
            const int batch_idx = bt + b;
            if (batch_idx >= int(batch_size)) {
                break;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float s = simd_sum(acc[b]);
            if ((tid & 31u) == 0u) {
                partial[tid / 32u] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float total = 0.0f;
                const uint nsg = (tg_size + 31u) / 32u;
                for (uint i = 0u; i < nsg; i++) {
                    total += partial[i];
                }
                out[(size_t)batch_idx * n_rows + row] = total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
"#;
