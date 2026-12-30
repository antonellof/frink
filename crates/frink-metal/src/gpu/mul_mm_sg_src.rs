//! The MSL body of the simdgroup-matrix `mul_mm`.

/// The rest of the GEMM unit: the tile bodies and their entry points.
pub(super) const K_QUANT_MUL_MM_SG_KERNEL_BODY: &str = r#"
// The work tile `tile` of a `mul_mm_id` grid, from the descriptors
// `moe_mm_id_map0` (or `mm_id_tiles` on the host) wrote: `tpe[0]` tiles,
// then per tile (expert, first entry in the expert's id slice, entries).
// The grid is sized by `mm_id_max_tiles`, so the tail has no work (llama
// `kernel_mul_mm_id`'s `htpe`). `[r1, neh1)` is the tile's entry range.
static inline bool mm_id_tile(
    device const uint* tpe, uint tile, thread uint& im, thread int& r1, thread int& neh1
) {
    if (tile >= tpe[0]) {
        return false;
    }
    im = tpe[1 + 3 * tile];
    r1 = int(tpe[1 + 3 * tile + 1]);
    neh1 = r1 + int(tpe[1 + 3 * tile + 2]);
    return true;
}

#ifndef FRINK_METAL_HAS_TENSOR
template<typename DQ, bool BC_OUT>
static inline void mul_mm_sg_impl(
    device const uchar* src0,
    device const float* src1,
    device float* dst,
    uint n_rows,
    uint n_cols,
    uint batch,
    uint row_bytes,
    threadgroup char* shmem,
    uint3 tgpig,
    ushort tiitg,
    ushort sgitg
) {
    threadgroup half* sa = (threadgroup half*)(shmem);
    threadgroup half* sb = (threadgroup half*)(shmem + 4096);

    constexpr short NR0 = 64;
    constexpr short NR1 = 32;
    constexpr short NK  = 32;
    constexpr short NL0 = NK / 16;   // 2 threads cover one row's 32 k-values
    constexpr short NL1 = NK / 8;    // 4 threads cover one token's 32 k-values
    constexpr short NL  = DQ::NL;    // 16-value sub-blocks per super-block

    const int r0 = int(tgpig.y) * NR0;
    const int r1 = int(tgpig.x) * NR1;

    const short nr0 = (int(n_rows) - r0 < NR0) ? short(int(n_rows) - r0) : NR0;
    const short nr1 = (int(batch)  - r1 < NR1) ? short(int(batch)  - r1) : NR1;

    // Clamp instead of branching: an out-of-range lane re-reads a valid
    // row and its result is discarded at the store. Keeps the hot loop
    // uniform, exactly as llama does.
    const short lr0 = (short(tiitg) / NL0) < nr0 ? (short(tiitg) / NL0) : nr0 - 1;
    const short lr1 = (short(tiitg) / NL1) < nr1 ? (short(tiitg) / NL1) : nr1 - 1;
    const short il0 = short(tiitg) % NL0;

    short il = il0;
    device const uchar* x = src0 + (size_t)row_bytes * (r0 + lr0);

    const short iy = 8 * (short(tiitg) % NL1);
    device const float* y = src1 + (size_t)(r1 + lr1) * n_cols + iy;

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (uint loop_k = 0; loop_k < n_cols; loop_k += NK) {
        float4x4 temp_a;
        DQ::get(x, il, temp_a);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Scatter the 16 dequantized values into the 8x8-tile-major
        // layout `simdgroup_load` expects.
#pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            const short sx = 2 * il0 + i / 8;
            const short sy = (short(tiitg) / NL0) / 8;
            const short lx = (short(tiitg) / NL0) % 8;
            const short ly = i % 8;
            const short ib = 8 * sx + sy;
            *(sa + 64 * ib + 8 * ly + lx) = half(temp_a[i / 4][i % 4]);
        }

        {
            const short sx = short(tiitg) % NL1;
            const short sy = (short(tiitg) / NL1) / 8;
            const short ly = (short(tiitg) / NL1) % 8;
            const short ib = 4 * sx + sy;
            // One 8-wide vector load + convert + store, not 8 scalar
            // round trips. This is llama's non-bounds-checked B-tile
            // path (`*(threadgroup S1_2x4 *)(sb + ...) = (S1_2x4)(*(device
            // T1_2x4 *) y)`); the scalar loop it replaces was costing
            // 8 loads and 8 stores per thread per K step. Both sides are
            // 32-byte aligned: `iy` is a multiple of 8 floats and every
            // real tensor's column count is a multiple of 8.
            *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =
                half2x4(*(device const float2x4*)y);
        }

        // Advance two 16-value sub-blocks; step to the next super-block
        // when they wrap. For a 32-element format (NL == 2) `il` never
        // moves and every iteration steps a block, which is correct:
        // one block is exactly NK there.
        il = (il + 2 < NL) ? il + 2 : il % 2;
        if (il < 2) {
            x += DQ::BLOCK_BYTES;
        }
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);

#pragma clang loop unroll(full)
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            }
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }

    // BC_OUT=false is compiled only for dispatches whose dst tile grid is
    // exact (n_rows % 64 == 0 && batch % 32 == 0). Dropping the staging
    // branch drops the threadgroup allocation from 8192 to 4096+2048 =
    // 6144 bytes, which is what buys the extra resident threadgroup per
    // core. llama picks the same two pipelines: ggml-metal-device.cpp
    // `res.smem = bc_out ? 8192 : (4096 + 2048)`.
    if (!BC_OUT || (r0 + NR0 <= int(n_rows) && r1 + NR1 <= int(batch))) {
        device float* C = dst
            + (r0 + 32 * (sgitg & 1))
            + (size_t)(r1 + 16 * (sgitg >> 1)) * n_rows;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (size_t)n_rows * (i / 4), n_rows, 0, false);
        }
    } else if (BC_OUT) {
        // Partial tile: stage through threadgroup memory and copy only
        // the rows/columns that exist, so we never write past the matrix.
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* temp = ((threadgroup float*)shmem)
            + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            for (short j = short(tiitg); j < nr1; j += NR1) {
                device float* D = dst + r0 + (size_t)(r1 + j) * n_rows;
                threadgroup const float* C = ((threadgroup float*)shmem) + j * NR0;
                // float4 for the aligned bulk, scalars for the tail --
                // llama does the same. The edge tile is copied by a
                // single simdgroup, so a scalar loop here serializes the
                // whole dispatch behind it.
                device float4* D4 = (device float4*)D;
                threadgroup const float4* C4 = (threadgroup const float4*)C;
                short i = 0;
                for (; i < nr0 / 4; i++) {
                    D4[i] = C4[i];
                }
                for (i *= 4; i < nr0; i++) {
                    D[i] = C[i];
                }
            }
        }
    }
}

// Same tile/simdgroup body as mul_mm_sg_impl but src1 is half (llama
// kernel_mul_mm_*_f16). Cuts activation bandwidth ~2× on dense prefill.
template<typename DQ, bool BC_OUT>
static inline void mul_mm_sg_impl_f16(
    device const uchar* src0,
    device const half* src1,
    device float* dst,
    uint n_rows,
    uint n_cols,
    uint batch,
    uint row_bytes,
    threadgroup char* shmem,
    uint3 tgpig,
    ushort tiitg,
    ushort sgitg
) {
    threadgroup half* sa = (threadgroup half*)(shmem);
    threadgroup half* sb = (threadgroup half*)(shmem + 4096);

    constexpr short NR0 = 64;
    constexpr short NR1 = 32;
    constexpr short NK  = 32;
    constexpr short NL0 = NK / 16;
    constexpr short NL1 = NK / 8;
    constexpr short NL  = DQ::NL;

    const int r0 = int(tgpig.y) * NR0;
    const int r1 = int(tgpig.x) * NR1;

    const short nr0 = (int(n_rows) - r0 < NR0) ? short(int(n_rows) - r0) : NR0;
    const short nr1 = (int(batch)  - r1 < NR1) ? short(int(batch)  - r1) : NR1;

    const short lr0 = (short(tiitg) / NL0) < nr0 ? (short(tiitg) / NL0) : nr0 - 1;
    const short lr1 = (short(tiitg) / NL1) < nr1 ? (short(tiitg) / NL1) : nr1 - 1;
    const short il0 = short(tiitg) % NL0;

    short il = il0;
    device const uchar* x = src0 + (size_t)row_bytes * (r0 + lr0);

    const short iy = 8 * (short(tiitg) % NL1);
    device const half* y = src1 + (size_t)(r1 + lr1) * n_cols + iy;

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (uint loop_k = 0; loop_k < n_cols; loop_k += NK) {
        float4x4 temp_a;
        DQ::get(x, il, temp_a);

        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            const short sx = 2 * il0 + i / 8;
            const short sy = (short(tiitg) / NL0) / 8;
            const short lx = (short(tiitg) / NL0) % 8;
            const short ly = i % 8;
            const short ib = 8 * sx + sy;
            *(sa + 64 * ib + 8 * ly + lx) = half(temp_a[i / 4][i % 4]);
        }

        {
            const short sx = short(tiitg) % NL1;
            const short sy = (short(tiitg) / NL1) / 8;
            const short ly = (short(tiitg) / NL1) % 8;
            const short ib = 4 * sx + sy;
            *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =
                *(device const half2x4*)y;
        }

        il = (il + 2 < NL) ? il + 2 : il % 2;
        if (il < 2) {
            x += DQ::BLOCK_BYTES;
        }
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);

#pragma clang loop unroll(full)
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            }
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }

    // BC_OUT=false is compiled only for dispatches whose dst tile grid is
    // exact (n_rows % 64 == 0 && batch % 32 == 0). Dropping the staging
    // branch drops the threadgroup allocation from 8192 to 4096+2048 =
    // 6144 bytes, which is what buys the extra resident threadgroup per
    // core. llama picks the same two pipelines: ggml-metal-device.cpp
    // `res.smem = bc_out ? 8192 : (4096 + 2048)`.
    if (!BC_OUT || (r0 + NR0 <= int(n_rows) && r1 + NR1 <= int(batch))) {
        device float* C = dst
            + (r0 + 32 * (sgitg & 1))
            + (size_t)(r1 + 16 * (sgitg >> 1)) * n_rows;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], C + 8 * (i % 4) + 8 * (size_t)n_rows * (i / 4), n_rows, 0, false);
        }
    } else if (BC_OUT) {
        threadgroup_barrier(mem_flags::mem_threadgroup);
        threadgroup float* temp = ((threadgroup float*)shmem)
            + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
        for (short i = 0; i < 8; i++) {
            simdgroup_store(mc[i], temp + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sgitg == 0) {
            for (short j = short(tiitg); j < nr1; j += NR1) {
                device float* D = dst + r0 + (size_t)(r1 + j) * n_rows;
                threadgroup const float* C = ((threadgroup float*)shmem) + j * NR0;
                device float4* D4 = (device float4*)D;
                threadgroup const float4* C4 = (threadgroup const float4*)C;
                short i = 0;
                for (; i < nr0 / 4; i++) {
                    D4[i] = C4[i];
                }
                for (i *= 4; i < nr0; i++) {
                    D[i] = C[i];
                }
            }
        }
    }
}



// llama `kernel_mul_mm_id`: simdgroup GEMM with indexed src1 rows and
// scattered dst rows (MoE prefill). One threadgroup per (work tile, 64
// rows), the tile read from `tpe` by `mm_id_tile`; `ids[im*ids_stride +
// j]` encodes `token*top_k + slot` for output layout `dst[id*rows + r]`.
template<typename DQ>
static inline void mul_mm_id_impl(
    device const uchar* src0,
    device const float* src1,
    device float* dst,
    device const int* ids,
    device const uint* tpe,
    uint expert_stride,
    uint n_rows,
    uint n_cols,
    uint top_k,
    uint ids_stride,
    uint row_bytes,
    uint src1_per_slot,
    threadgroup char* shmem,
    uint3 tgpig,
    ushort tiitg,
    ushort tiisg,
    ushort sgitg
) {
    threadgroup half* sa = (threadgroup half*)(shmem);
    threadgroup half* sb = (threadgroup half*)(shmem + 4096);

    constexpr short NR0 = 64;
    constexpr short NR1 = 32;
    constexpr short NK  = 32;
    constexpr short NL0 = NK / 16;
    constexpr short NL1 = NK / 8;
    constexpr short NL  = DQ::NL;

    uint im;
    int r1;
    int neh1;
    if (!mm_id_tile(tpe, tgpig.x, im, r1, neh1)) {
        return;
    }
    const int r0 = int(tgpig.y) * NR0;

    const short nr0 = (int(n_rows) - r0 < NR0) ? short(int(n_rows) - r0) : NR0;
    const short nr1 = (neh1 - r1 < NR1) ? short(neh1 - r1) : NR1;

    const short lr0 = (short(tiitg) / NL0) < nr0 ? (short(tiitg) / NL0) : nr0 - 1;
    const short lr1 = (short(tiitg) / NL1) < nr1 ? (short(tiitg) / NL1) : nr1 - 1;

    const short il0 = short(tiitg) % NL0;
    short il = il0;

    const int id = ids[im * ids_stride + r1 + lr1];
    const int src1_row = src1_per_slot != 0u ? id : (id / int(top_k));

    device const uchar* row_base = src0 + (size_t)im * expert_stride;
    device const uchar* x = row_base + (size_t)row_bytes * (r0 + lr0);

    const short iy = 8 * (short(tiitg) % NL1);
    device const float* y = src1 + (size_t)src1_row * n_cols + iy;

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (uint loop_k = 0; loop_k < n_cols; loop_k += NK) {
        float4x4 temp_a;
        DQ::get(x, il, temp_a);

        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            const short sx = 2 * il0 + i / 8;
            const short sy = (short(tiitg) / NL0) / 8;
            const short lx = (short(tiitg) / NL0) % 8;
            const short ly = i % 8;
            const short ib = 8 * sx + sy;
            *(sa + 64 * ib + 8 * ly + lx) = half(temp_a[i / 4][i % 4]);
        }

        {
            const short sx = short(tiitg) % NL1;
            const short sy = (short(tiitg) / NL1) / 8;
            const short ly = (short(tiitg) / NL1) % 8;
            const short ib = 4 * sx + sy;
            *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =
                half2x4(*(device const float2x4*)y);
        }

        il = (il + 2 < NL) ? il + 2 : il % 2;
        if (il < 2) {
            x += DQ::BLOCK_BYTES;
        }
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);

#pragma clang loop unroll(full)
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            }
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* temp_str = ((threadgroup float*)shmem)
        + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
    for (short i = 0; i < 8; i++) {
        simdgroup_store(mc[i], temp_str + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int sid = ids[im * ids_stride + r1 + j];
        device float* D = dst + (size_t)sid * n_rows + r0;
        device float4* D4 = (device float4*)D;
        threadgroup float* C = ((threadgroup float*)shmem) + j * NR0;
        threadgroup float4* C4 = (threadgroup float4*)C;
        int i = int(tiisg);
        for (; i < nr0 / 4; i += 32) {
            D4[i] = C4[i];
        }
        i = (4 * (nr0 / 4)) + int(tiisg);
        for (; i < nr0; i += 32) {
            D[i] = C[i];
        }
    }
}

// f16 src1 twin of `mul_mm_id_impl` (dense prefill `mul_mm_sg_f16` path).
template<typename DQ>
static inline void mul_mm_id_impl_f16(
    device const uchar* src0,
    device const half* src1,
    device float* dst,
    device const int* ids,
    device const uint* tpe,
    uint expert_stride,
    uint n_rows,
    uint n_cols,
    uint top_k,
    uint ids_stride,
    uint row_bytes,
    uint src1_per_slot,
    threadgroup char* shmem,
    uint3 tgpig,
    ushort tiitg,
    ushort tiisg,
    ushort sgitg
) {
    threadgroup half* sa = (threadgroup half*)(shmem);
    threadgroup half* sb = (threadgroup half*)(shmem + 4096);

    constexpr short NR0 = 64;
    constexpr short NR1 = 32;
    constexpr short NK  = 32;
    constexpr short NL0 = NK / 16;
    constexpr short NL1 = NK / 8;
    constexpr short NL  = DQ::NL;

    uint im;
    int r1;
    int neh1;
    if (!mm_id_tile(tpe, tgpig.x, im, r1, neh1)) {
        return;
    }
    const int r0 = int(tgpig.y) * NR0;

    const short nr0 = (int(n_rows) - r0 < NR0) ? short(int(n_rows) - r0) : NR0;
    const short nr1 = (neh1 - r1 < NR1) ? short(neh1 - r1) : NR1;

    const short lr0 = (short(tiitg) / NL0) < nr0 ? (short(tiitg) / NL0) : nr0 - 1;
    const short lr1 = (short(tiitg) / NL1) < nr1 ? (short(tiitg) / NL1) : nr1 - 1;

    const short il0 = short(tiitg) % NL0;
    short il = il0;

    const int id = ids[im * ids_stride + r1 + lr1];
    const int src1_row = src1_per_slot != 0u ? id : (id / int(top_k));

    device const uchar* row_base = src0 + (size_t)im * expert_stride;
    device const uchar* x = row_base + (size_t)row_bytes * (r0 + lr0);

    const short iy = 8 * (short(tiitg) % NL1);
    device const half* y = src1 + (size_t)src1_row * n_cols + iy;

    simdgroup_half8x8 ma[4];
    simdgroup_half8x8 mb[2];
    simdgroup_float8x8 mc[8];
    for (short i = 0; i < 8; i++) {
        mc[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    }

    for (uint loop_k = 0; loop_k < n_cols; loop_k += NK) {
        float4x4 temp_a;
        DQ::get(x, il, temp_a);

        threadgroup_barrier(mem_flags::mem_threadgroup);

#pragma clang loop unroll(full)
        for (short i = 0; i < 16; i++) {
            const short sx = 2 * il0 + i / 8;
            const short sy = (short(tiitg) / NL0) / 8;
            const short lx = (short(tiitg) / NL0) % 8;
            const short ly = i % 8;
            const short ib = 8 * sx + sy;
            *(sa + 64 * ib + 8 * ly + lx) = half(temp_a[i / 4][i % 4]);
        }

        {
            const short sx = short(tiitg) % NL1;
            const short sy = (short(tiitg) / NL1) / 8;
            const short ly = (short(tiitg) / NL1) % 8;
            const short ib = 4 * sx + sy;
            *(threadgroup half2x4*)(sb + 64 * ib + 8 * ly) =
                *(device const half2x4*)y;
        }

        il = (il + 2 < NL) ? il + 2 : il % 2;
        if (il < 2) {
            x += DQ::BLOCK_BYTES;
        }
        y += NK;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half* lsma = sa + 4 * 64 * (sgitg % 2);
        threadgroup const half* lsmb = sb + 2 * 64 * (sgitg / 2);

#pragma clang loop unroll(full)
        for (short ik = 0; ik < NK / 8; ik++) {
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 4; i++) {
                simdgroup_load(ma[i], lsma + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 2; i++) {
                simdgroup_load(mb[i], lsmb + 64 * i, 8, 0, false);
            }
            simdgroup_barrier(mem_flags::mem_none);
#pragma clang loop unroll(full)
            for (short i = 0; i < 8; i++) {
                simdgroup_multiply_accumulate(mc[i], mb[i / 4], ma[i % 4], mc[i]);
            }
            lsma += 8 * 64;
            lsmb += 4 * 64;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* temp_str = ((threadgroup float*)shmem)
        + 32 * (sgitg & 1) + (16 * (sgitg >> 1)) * NR0;
    for (short i = 0; i < 8; i++) {
        simdgroup_store(mc[i], temp_str + 8 * (i % 4) + 8 * NR0 * (i / 4), NR0, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (short j = sgitg; j < nr1; j += 4) {
        const int sid = ids[im * ids_stride + r1 + j];
        device float* D = dst + (size_t)sid * n_rows + r0;
        device float4* D4 = (device float4*)D;
        threadgroup float* C = ((threadgroup float*)shmem) + j * NR0;
        threadgroup float4* C4 = (threadgroup float4*)C;
        int i = int(tiisg);
        for (; i < nr0 / 4; i += 32) {
            D4[i] = C4[i];
        }
        i = (4 * (nr0 / 4)) + int(tiisg);
        for (; i < nr0; i += 32) {
            D[i] = C[i];
        }
    }
}

#endif // FRINK_METAL_HAS_TENSOR
// @FRINK_TENSOR_IMPL@

#define MUL_MM_ID_ENTRY(NAME, DQ)                                           \
kernel void NAME(                                                           \
    device const uchar* src0 [[buffer(0)]],                                 \
    device const float* src1 [[buffer(1)]],                                 \
    device float* dst [[buffer(2)]],                                        \
    device const int* ids [[buffer(3)]],                                    \
    device const uint* tpe [[buffer(4)]],                                   \
    constant uint& n_rows [[buffer(5)]],                                    \
    constant uint& n_cols [[buffer(6)]],                                    \
    constant uint& top_k [[buffer(7)]],                                     \
    constant uint& ids_stride [[buffer(8)]],                                \
    constant uint& row_bytes [[buffer(9)]],                                 \
    constant uint& expert_stride [[buffer(10)]],                            \
    constant uint& src1_per_slot [[buffer(11)]],                            \
    threadgroup char* shmem [[threadgroup(0)]],                             \
    uint3 tgpig [[threadgroup_position_in_grid]],                           \
    ushort tiitg [[thread_index_in_threadgroup]],                           \
    ushort tiisg [[thread_index_in_simdgroup]],                             \
    ushort sgitg [[simdgroup_index_in_threadgroup]]                         \
) {                                                                         \
    mul_mm_id_impl<DQ>(src0, src1, dst, ids, tpe, expert_stride, n_rows,   \
                       n_cols, top_k, ids_stride, row_bytes, src1_per_slot,  \
                       shmem, tgpig, tiitg, tiisg, sgitg);                  \
}

#define MUL_MM_ID_F16_ENTRY(NAME, DQ)                                       \
kernel void NAME(                                                           \
    device const uchar* src0 [[buffer(0)]],                                 \
    device const half* src1 [[buffer(1)]],                                  \
    device float* dst [[buffer(2)]],                                        \
    device const int* ids [[buffer(3)]],                                    \
    device const uint* tpe [[buffer(4)]],                                   \
    constant uint& n_rows [[buffer(5)]],                                    \
    constant uint& n_cols [[buffer(6)]],                                    \
    constant uint& top_k [[buffer(7)]],                                     \
    constant uint& ids_stride [[buffer(8)]],                                \
    constant uint& row_bytes [[buffer(9)]],                                 \
    constant uint& expert_stride [[buffer(10)]],                            \
    constant uint& src1_per_slot [[buffer(11)]],                            \
    threadgroup char* shmem [[threadgroup(0)]],                             \
    uint3 tgpig [[threadgroup_position_in_grid]],                           \
    ushort tiitg [[thread_index_in_threadgroup]],                           \
    ushort tiisg [[thread_index_in_simdgroup]],                             \
    ushort sgitg [[simdgroup_index_in_threadgroup]]                         \
) {                                                                         \
    mul_mm_id_impl_f16<DQ>(src0, src1, dst, ids, tpe, expert_stride, n_rows, \
                           n_cols, top_k, ids_stride, row_bytes,             \
                           src1_per_slot, shmem, tgpig, tiitg, tiisg, sgitg); \
}

#define MUL_MM_SG_ENTRY(NAME, DQ)                                           \
kernel void NAME(                                                           \
    device const uchar* src0 [[buffer(0)]],                                 \
    device const float* src1 [[buffer(1)]],                                 \
    device float* dst [[buffer(2)]],                                        \
    constant uint& n_rows [[buffer(3)]],                                    \
    constant uint& n_cols [[buffer(4)]],                                    \
    constant uint& batch [[buffer(5)]],                                     \
    constant uint& row_bytes [[buffer(6)]],                                 \
    threadgroup char* shmem [[threadgroup(0)]],                             \
    uint3 tgpig [[threadgroup_position_in_grid]],                           \
    ushort tiitg [[thread_index_in_threadgroup]],                           \
    ushort sgitg [[simdgroup_index_in_threadgroup]]                         \
) {                                                                         \
    mul_mm_sg_impl<DQ, true>(src0, src1, dst, n_rows, n_cols, batch,        \
                             row_bytes, shmem, tgpig, tiitg, sgitg);        \
}                                                                           \
kernel void NAME##_a(                                                       \
    device const uchar* src0 [[buffer(0)]],                                 \
    device const float* src1 [[buffer(1)]],                                 \
    device float* dst [[buffer(2)]],                                        \
    constant uint& n_rows [[buffer(3)]],                                    \
    constant uint& n_cols [[buffer(4)]],                                    \
    constant uint& batch [[buffer(5)]],                                     \
    constant uint& row_bytes [[buffer(6)]],                                 \
    threadgroup char* shmem [[threadgroup(0)]],                             \
    uint3 tgpig [[threadgroup_position_in_grid]],                           \
    ushort tiitg [[thread_index_in_threadgroup]],                           \
    ushort sgitg [[simdgroup_index_in_threadgroup]]                         \
) {                                                                         \
    mul_mm_sg_impl<DQ, false>(src0, src1, dst, n_rows, n_cols, batch,       \
                              row_bytes, shmem, tgpig, tiitg, sgitg);       \
}

#define MUL_MM_SG_F16_ENTRY(NAME, DQ)                                       \
kernel void NAME(                                                           \
    device const uchar* src0 [[buffer(0)]],                                 \
    device const half* src1 [[buffer(1)]],                                  \
    device float* dst [[buffer(2)]],                                        \
    constant uint& n_rows [[buffer(3)]],                                    \
    constant uint& n_cols [[buffer(4)]],                                    \
    constant uint& batch [[buffer(5)]],                                     \
    constant uint& row_bytes [[buffer(6)]],                                 \
    threadgroup char* shmem [[threadgroup(0)]],                             \
    uint3 tgpig [[threadgroup_position_in_grid]],                           \
    ushort tiitg [[thread_index_in_threadgroup]],                           \
    ushort sgitg [[simdgroup_index_in_threadgroup]]                         \
) {                                                                         \
    mul_mm_sg_impl_f16<DQ, true>(src0, src1, dst, n_rows, n_cols, batch,    \
                                 row_bytes, shmem, tgpig, tiitg, sgitg);    \
}                                                                           \
kernel void NAME##_a(                                                       \
    device const uchar* src0 [[buffer(0)]],                                 \
    device const half* src1 [[buffer(1)]],                                  \
    device float* dst [[buffer(2)]],                                        \
    constant uint& n_rows [[buffer(3)]],                                    \
    constant uint& n_cols [[buffer(4)]],                                    \
    constant uint& batch [[buffer(5)]],                                     \
    constant uint& row_bytes [[buffer(6)]],                                 \
    threadgroup char* shmem [[threadgroup(0)]],                             \
    uint3 tgpig [[threadgroup_position_in_grid]],                           \
    ushort tiitg [[thread_index_in_threadgroup]],                           \
    ushort sgitg [[simdgroup_index_in_threadgroup]]                         \
) {                                                                         \
    mul_mm_sg_impl_f16<DQ, false>(src0, src1, dst, n_rows, n_cols, batch,   \
                                  row_bytes, shmem, tgpig, tiitg, sgitg);   \
}

MUL_MM_SG_ENTRY(q4_k_mul_mm_sg, Q4KDequant)
MUL_MM_SG_ENTRY(q6_k_mul_mm_sg, Q6KDequant)
MUL_MM_SG_ENTRY(q5_k_mul_mm_sg, Q5KDequant)
MUL_MM_SG_ENTRY(q8_0_mul_mm_sg, Q8_0Dequant)
MUL_MM_SG_ENTRY(q4_0_mul_mm_sg, Q4_0Dequant)
MUL_MM_SG_ENTRY(q5_0_mul_mm_sg, Q5_0Dequant)
MUL_MM_SG_ENTRY(iq4_xs_mul_mm_sg, IQ4XSDequant)
// @FRINK_TERNARY_ENTRIES@
// @FRINK_LOW_K_ENTRIES@
// @FRINK_CODEBOOK4_ENTRIES@
// @FRINK_GEN_ENTRIES@
MUL_MM_ID_ENTRY(q4_0_mul_mm_id, Q4_0Dequant)
MUL_MM_ID_ENTRY(q5_0_mul_mm_id, Q5_0Dequant)
MUL_MM_ID_ENTRY(q4_k_mul_mm_id, Q4KDequant)
MUL_MM_ID_ENTRY(q8_0_mul_mm_id, Q8_0Dequant)
MUL_MM_ID_F16_ENTRY(q4_0_mul_mm_id_f16, Q4_0Dequant)
MUL_MM_ID_F16_ENTRY(q5_0_mul_mm_id_f16, Q5_0Dequant)
MUL_MM_ID_F16_ENTRY(q4_k_mul_mm_id_f16, Q4KDequant)
MUL_MM_ID_F16_ENTRY(q8_0_mul_mm_id_f16, Q8_0Dequant)
MUL_MM_ID_ENTRY(q5_k_mul_mm_id, Q5KDequant)
MUL_MM_ID_ENTRY(f32_mul_mm_id, F32Dequant)
MUL_MM_ID_F16_ENTRY(f32_mul_mm_id_f16, F32Dequant)
MUL_MM_ID_ENTRY(q6_k_mul_mm_id, Q6KDequant)
MUL_MM_ID_ENTRY(iq4_xs_mul_mm_id, IQ4XSDequant)
MUL_MM_ID_F16_ENTRY(q5_k_mul_mm_id_f16, Q5KDequant)
MUL_MM_ID_F16_ENTRY(q6_k_mul_mm_id_f16, Q6KDequant)
MUL_MM_ID_F16_ENTRY(iq4_xs_mul_mm_id_f16, IQ4XSDequant)
MUL_MM_SG_F16_ENTRY(q4_k_mul_mm_sg_f16, Q4KDequant)
MUL_MM_SG_F16_ENTRY(q6_k_mul_mm_sg_f16, Q6KDequant)
MUL_MM_SG_F16_ENTRY(q5_k_mul_mm_sg_f16, Q5KDequant)
MUL_MM_SG_F16_ENTRY(q8_0_mul_mm_sg_f16, Q8_0Dequant)
MUL_MM_SG_F16_ENTRY(q4_0_mul_mm_sg_f16, Q4_0Dequant)
MUL_MM_SG_F16_ENTRY(q5_0_mul_mm_sg_f16, Q5_0Dequant)
MUL_MM_SG_F16_ENTRY(iq4_xs_mul_mm_sg_f16, IQ4XSDequant)
MUL_MM_SG_ENTRY(f32_mul_mm_sg, F32Dequant)
MUL_MM_SG_F16_ENTRY(f32_mul_mm_sg_f16, F32Dequant)
MUL_MM_SG_F16_ENTRY(f16_mul_mm_sg_f16, F16Dequant)
MUL_MM_SG_F16_ENTRY(bf16_mul_mm_sg_f16, BF16Dequant)
// @FRINK_GET_ROWS@
"#;
