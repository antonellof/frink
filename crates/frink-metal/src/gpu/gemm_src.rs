//! How `mul_mm_sg` is assembled, and the functors that unpack a block.

use super::*;

/// True simdgroup GEMM for Q4_K weights — a port of llama.cpp's
/// `kernel_mul_mm` (`ggml-metal.metal`, the non-tensor-ops branch).
///
/// This is the kernel prefill was missing. Everything else in the Metal
/// prefill path decomposed a batched matmul into N independent matvecs,
/// so a 512-token prompt re-read the entire weight matrix 512 times.
/// Here each 64x32 output tile reads its slice of the weights **once**
/// into threadgroup memory, dequantized to half, and every one of the 32
/// tokens in the tile consumes it from there via `simdgroup_multiply_accumulate`.
///
/// Shape, matching llama exactly (these constants are load-bearing — the
/// index arithmetic below is derived from them):
///   NR0 = 64  weight rows per threadgroup  (M direction)
///   NR1 = 32  tokens per threadgroup       (N direction)
///   NK  = 32  K elements per iteration
///   128 threads = 4 simdgroups, each owning a 32x16 quadrant of the tile
///
/// A is `[n_rows, K]` Q4_K, B is `[batch, K]` f32, C is `[batch, n_rows]`
/// f32 — the same layouts the matvec path already uses, so this drops in
/// without touching callers.
/// The GEMM translation unit: the K-quant, legacy and IQ4_XS functors
/// written here, plus PrismML's ternary functor spliced in from
/// `crate::ternary` so the trit decode exists once (the matvec is
/// built from the same text), and the embedding gathers
/// (`crate::embd::get_rows_msl`), one per functor. Built on first use and leaked, because
/// `ensure_pipeline` keys its cache on a `&'static str`.
pub static K_QUANT_MUL_MM_SG_KERNEL_SRC: std::sync::LazyLock<&'static str> =
    std::sync::LazyLock::new(|| {
        let body = K_QUANT_MUL_MM_SG_KERNEL_BODY
            .replacen(
                "// @FRINK_TERNARY_ENTRIES@",
                crate::ternary::PTQ1_0_GEMM_ENTRIES_MSL,
                1,
            )
            .replacen(
                "// @FRINK_LOW_K_ENTRIES@",
                &[
                    crate::q2_k::Q2_K_GEMM_ENTRIES_MSL,
                    crate::q3_k::Q3_K_GEMM_ENTRIES_MSL,
                ]
                .concat(),
                1,
            )
            .replacen(
                "// @FRINK_CODEBOOK4_ENTRIES@",
                crate::codebook4::CODEBOOK4_GEMM_ENTRIES_MSL,
                1,
            )
            .replacen(
                "// @FRINK_GEN_ENTRIES@",
                &crate::gen_kinds::gemm_entries_msl(),
                1,
            )
            .replacen(
                "// @FRINK_TENSOR_IMPL@",
                crate::tensor_mm::TENSOR_IMPL_MSL,
                1,
            );
        let by_head = crate::by_head::gemm_entries(&body);
        let body = f32_tiles::bodies(body + &by_head).replacen(
            "// @FRINK_GET_ROWS@",
            &crate::embd::get_rows_msl(),
            1,
        );
        let src = crate::tensor_mm::gemm_prelude() + &gemm_functors_msl() + &body;
        Box::leak(src.into_boxed_str())
    });

/// Every kind's dequant functor, as the head of a Metal translation
/// unit: the GEMM's and the few-row kernels' (`crate::few_row`).
pub(crate) fn gemm_functors_msl() -> String {
    GEMM_FUNCTORS_BODY
        .replacen(
            "// @FRINK_TERNARY_FUNCTOR@",
            crate::ternary::PTQ1_0_DEQUANT_MSL,
            1,
        )
        .replacen(
            "// @FRINK_LOW_K_FUNCTORS@",
            &[crate::q2_k::Q2_K_DEQUANT_MSL, crate::q3_k::Q3_K_DEQUANT_MSL].concat(),
            1,
        )
        .replacen(
            "// @FRINK_CODEBOOK4_FUNCTORS@",
            crate::codebook4::CODEBOOK4_DEQUANT_MSL,
            1,
        )
        .replacen("// @FRINK_IQ_FUNCTORS@", crate::iq::gemm_functors_msl(), 1)
        .replacen("// @FRINK_DQ_FUNCTORS@", crate::dq_mv::DQ_FUNCTORS_MSL, 1)
}

/// The dequant functors, one a kind: what [`gemm_functors_msl`] completes.
const GEMM_FUNCTORS_BODY: &str = r#"
#include <metal_stdlib>
using namespace metal;

// @FRINK_TERNARY_FUNCTOR@
// @FRINK_CODEBOOK4_FUNCTORS@
// @FRINK_IQ_FUNCTORS@
// @FRINK_DQ_FUNCTORS@

// @FRINK_LOW_K_FUNCTORS@

// llama `get_scale_min_k4_just2`: Q4_K packs eight 6-bit scale/min pairs
// into 12 bytes, the low four pairs plainly and the high four with their
// top 2 bits borrowed from the low bytes.
static inline uchar2 q4k_scale_min_just2(int j, int k, device const uchar* q) {
    return j < 4
        ? uchar2(uchar(q[j + 0 + k] & 63), uchar(q[j + 4 + k] & 63))
        : uchar2(uchar((q[j + 4 + k] & 0xF) | ((q[j - 4 + k] & 0xc0) >> 2)),
                 uchar((q[j + 4 + k] >> 4)  | ((q[j - 0 + k] & 0xc0) >> 2)));
}

// llama `dequantize_q4_K`: 16 consecutive values of sub-block `il` of a
// 256-element Q4_K super-block. Byte layout is the GGUF one: d, dmin,
// 12 scale bytes, 128 nibble-packed quants.
//
// The high nibbles' `d / 16` is a division in half, as ggml writes it
// (`xb->d / 16.h`): below d = 2^-10 the quotient is subnormal and rounds.
static inline void q4k_dequant_16(device const uchar* xb, short il, thread float4x4& reg) {
    const half d_all = *(device const half*)(xb);
    const float min   = float(*(device const half*)(xb + 2));
    device const uchar* scales = xb + 4;
    device const uchar* q = xb + 16;

    short is = (il / 4) * 2;
    q = q + (il / 4) * 32 + 16 * (il & 1);
    il = il & 3;
    const uchar2 sc = q4k_scale_min_just2(is, il / 2, scales);
    const float d  = il < 2 ? float(d_all) : float(d_all / 16.0h);
    const float dl = d * float(sc[0]);
    const float ml = min * float(sc[1]);
    const ushort mask = il < 2 ? 0x0F : 0xF0;

    for (short i = 0; i < 16; ++i) {
        reg[i / 4][i % 4] = dl * float(q[i] & mask) - ml;
    }
}

// Dequant functors. The tile/simdgroup machinery below is identical for
// every K-quant -- only the 16-value unpack differs -- so it lives in one
// templated body rather than being copy-pasted per format. The previous
// generation of these kernels *was* copy-pasted, which is exactly how
// `gqa_prefill_fa_vec_d256` ended up handling half a head.
//
// Each functor also carries its block geometry, because the shared body
// needs it to walk the row: NL is how many 16-value sub-blocks a
// super-block holds (llama's `nl` template argument -- 16 for the
// 256-element K-quants, 2 for the 32-element legacy ones), and
// BLOCK_BYTES is the on-disk stride of one super-block.
struct Q4KDequant {
    static constexpr constant short NL = 16;
    static constexpr constant short BLOCK_BYTES = 144;
    static inline void get(device const uchar* xb, short il, thread float4x4& reg) {
        q4k_dequant_16(xb, il, reg);
    }
};

// llama `dequantize_f32` for `kernel_mul_mm_f32_f32`: plain f32 rows,
// taken 32 at a time (NL = 2, `il` selects the low or high 16). The GEMM
// rounds them to half in its tile, as llama's f32 mul_mm does. Scalar
// loads: a row is only 4-byte aligned.
struct F32Dequant {
    static constexpr constant short NL = 2;
    static constexpr constant short BLOCK_BYTES = 128;
    static inline float at(device const uchar* xb, short k) {
        return ((device const float*)(xb))[k];
    }
    static inline void get(device const uchar* xb, short il, thread float4x4& reg) {
        for (short i = 0; i < 16; ++i) {
            reg[i / 4][i % 4] = at(xb, 16 * il + i);
        }
    }
};

// llama `dequantize_f16` for `kernel_mul_mm_f16_f32`: half rows, taken
// 32 at a time. The tile stores each value back to the same half.
struct F16Dequant {
    static constexpr constant short NL = 2;
    static constexpr constant short BLOCK_BYTES = 64;
    static inline float at(device const uchar* xb, short k) {
        return float(((device const half*)(xb))[k]);
    }
    static inline void get(device const uchar* xb, short il, thread float4x4& reg) {
        for (short i = 0; i < 16; ++i) {
            reg[i / 4][i % 4] = at(xb, 16 * il + i);
        }
    }
};

// BF16 rows (a bf16 is an f32's top sixteen bits), taken 32 at a time
// and held in a bfloat tile, as llama's `kernel_mul_mm_bf16_f32` does.
struct BF16Dequant {
    static constexpr constant short NL = 2;
    static constexpr constant short BLOCK_BYTES = 64;
    static inline float at(device const uchar* xb, short k) {
        return as_type<float>(uint(((device const ushort*)(xb))[k]) << 16);
    }
    static inline void get(device const uchar* xb, short il, thread float4x4& reg) {
        for (short i = 0; i < 16; ++i) {
            reg[i / 4][i % 4] = at(xb, 16 * il + i);
        }
    }
};

// The end of a row that is not a whole number of K steps, which only a
// plain type can have (a quantized row is whole blocks): ggml-metal's
// `FC_mul_mm_bc_inp` arm. Both operands are read a value at a time, since
// such rows start on no wider boundary, and past the row the tile holds
// zeros. `left` counts the row's values from the K step on.
template<typename DQ>
struct RowEnd {
    static inline bool ragged(uint) { return false; }
    static inline void get(device const uchar* xb, short il, int, thread float4x4& reg) {
        DQ::get(xb, il, reg);
    }
};
#define FRINK_PLAIN_ROW_END(DQ)                                              \
template<>                                                                  \
struct RowEnd<DQ> {                                                         \
    static inline bool ragged(uint n_cols) { return n_cols % 32u != 0u; }   \
    static inline void get(                                                 \
        device const uchar* xb, short il, int left, thread float4x4& reg    \
    ) {                                                                     \
        for (short i = 0; i < 16; ++i) {                                    \
            const short k = 16 * il + i;                                    \
            reg[i / 4][i % 4] = k < left ? DQ::at(xb, k) : 0.0f;            \
        }                                                                   \
    }                                                                       \
};
FRINK_PLAIN_ROW_END(F32Dequant)
FRINK_PLAIN_ROW_END(F16Dequant)
FRINK_PLAIN_ROW_END(BF16Dequant)

// The eight activations at `y`, `left` of them and what follows in the row.
template<typename S, typename T1>
static inline void row_end_b(threadgroup S* out, device const T1* y, int left) {
    for (short i = 0; i < 8; ++i) {
        out[i] = i < left ? S(y[i]) : S(0);
    }
}

// llama `dequantize_q8_0`. GGUF layout: half d, then 32 int8 quants.
// 32-element block, so NL = 2: `il` selects the low or high 16.
struct Q8_0Dequant {
    static constexpr constant short NL = 2;
    static constexpr constant short BLOCK_BYTES = 34;
    static inline void get(device const uchar* xb, short il, thread float4x4& reg) {
        const float d = float(*(device const half*)(xb));
        device const char* qs = (device const char*)(xb + 2) + 16 * il;
        for (short i = 0; i < 16; ++i) {
            reg[i / 4][i % 4] = float(qs[i]) * d;
        }
    }
};

// llama `dequantize_q4_0`. GGUF layout: half d, then 16 bytes holding 32
// nibbles. llama reads them as uint16 pairs; the tensor is only 2-byte
// aligned per row here, so this composes the same words from bytes
// instead (same reason `Q6KDequant` does).
struct Q4_0Dequant {
    static constexpr constant short NL = 2;
    static constexpr constant short BLOCK_BYTES = 18;
    static inline void get(device const uchar* xb, short il, thread float4x4& reg) {
        // `d / 16` in half, as ggml: see `q4k_dequant_16`.
        const half d = *(device const half*)(xb);
        device const uchar* qs = xb + 2;
        const float d1 = il ? float(d / 16.0h) : float(d);
        const float d2 = d1 / 256.0f;
        const float md = -8.0f * float(d);
        const ushort mask0 = il ? 0x00F0 : 0x000F;
        const ushort mask1 = mask0 << 8;
        for (short i = 0; i < 8; ++i) {
            const ushort w = ushort(qs[2 * i]) | (ushort(qs[2 * i + 1]) << 8);
            reg[i / 2][2 * (i % 2) + 0] = d1 * float(w & mask0) + md;
            reg[i / 2][2 * (i % 2) + 1] = d2 * float(w & mask1) + md;
        }
    }
};

// llama `dequantize_q5_0`. GGUF: half d, uint32 qh, 16 qs bytes (32 nibbles).
// Byte-composed qs words — same alignment caveat as `Q4_0Dequant`.
struct Q5_0Dequant {
    static constexpr constant short NL = 2;
    static constexpr constant short BLOCK_BYTES = 22;
    static inline void get(device const uchar* xb, short il, thread float4x4& reg) {
        const float d = float(*(device const half*)(xb));
        const float md = -16.0f * d;
        const uint qh = uint(xb[2]) | (uint(xb[3]) << 8) | (uint(xb[4]) << 16)
            | (uint(xb[5]) << 24);
        device const uchar* qs = xb + 6;
        const ushort mask = il ? 0x00F0 : 0x000F;
        const int x_mv = il ? 4 : 0;
        const int gh_mv = il ? 12 : 0;
        const int gh_bk = il ? 0 : 4;
        for (short i = 0; i < 8; ++i) {
            const ushort w = ushort(qs[2 * i]) | (ushort(qs[2 * i + 1]) << 8);
            const uchar xh_0 = uchar(((qh >> (gh_mv + 2 * i)) << gh_bk) & 0x10);
            const uchar xh_1 = uchar(((qh >> (gh_mv + 2 * i + 1)) << gh_bk) & 0x10);
            const int x0 = int((((w) & mask) >> x_mv) | xh_0);
            const int x1 = int((((w >> 8) & mask) >> x_mv) | xh_1);
            reg[i / 2][2 * (i % 2) + 0] = d * float(x0) + md;
            reg[i / 2][2 * (i % 2) + 1] = d * float(x1) + md;
        }
    }
};

// llama `dequantize_q5_K`. GGUF layout: half d, half dmin, scales[12],
// qh[32], qs[128] -- the 5th bit of each quant lives in `qh`.
struct Q5KDequant {
    static constexpr constant short NL = 16;
    static constexpr constant short BLOCK_BYTES = 176;
    static inline void get(device const uchar* xb, short il, thread float4x4& reg) {
        const float d_all = float(*(device const half*)(xb));
        const float min = float(*(device const half*)(xb + 2));
        device const uchar* scales = xb + 4;
        device const uchar* q = xb + 48 + 32 * (il / 4) + 16 * (il & 1);
        device const uchar* qh = xb + 16 + 16 * (il & 1);

        const short is = (il / 4) * 2;
        const uchar ul = 1 << (il / 2);
        il = il & 3;
        const uchar2 sc = q4k_scale_min_just2(is, il / 2, scales);
        const float d = il < 2 ? d_all : d_all / 16.0f;
        const float dl = d * float(sc[0]);
        const float ml = min * float(sc[1]);

        const ushort mask = il < 2 ? 0x0F : 0xF0;
        const float qh_val = il < 2 ? 16.0f : 256.0f;
        for (short i = 0; i < 16; ++i) {
            reg[i / 4][i % 4] =
                dl * (float(q[i] & mask) + ((qh[i] & ul) ? qh_val : 0.0f)) - ml;
        }
    }
};

// llama `dequantize_iq4_xs`. GGUF layout: half d, uint16 scales_h,
// scales_l[4], qs[128]. Values come from the shared IQ4 codebook rather
// than an affine dequant, which is why this format had no GEMM before.
constant float kvalues_iq4nl_f[16] = {
    -127.f, -104.f, -83.f, -65.f, -49.f, -35.f, -22.f, -10.f,
    1.f, 13.f, 25.f, 38.f, 53.f, 69.f, 89.f, 113.f
};

struct IQ4XSDequant {
    static constexpr constant short NL = 16;
    static constexpr constant short BLOCK_BYTES = 136;
    static inline void get(device const uchar* xb, short il, thread float4x4& reg) {
        const float dv = float(*(device const half*)(xb));
        const ushort scales_h = ushort(xb[2]) | (ushort(xb[3]) << 8);
        device const uchar* scales_l = xb + 4;
        device const uchar* qs = xb + 8;

        const short ib32 = il / 2;
        il = il % 2;
        device const uchar* q4 = qs + 16 * ib32;
        const int ls = int((scales_l[ib32 / 2] >> (4 * (ib32 % 2))) & 0xF)
                     | (int((scales_h >> (2 * ib32)) & 3) << 4);
        const float d = dv * float(ls - 32);
        const uchar shift = 4 * il;
        for (short i = 0; i < 4; ++i) {
            for (short j = 0; j < 4; ++j) {
                reg[i][j] = d * kvalues_iq4nl_f[(q4[4 * i + j] >> shift) & 0xF];
            }
        }
    }
};

// llama `dequantize_q6_K`. GGUF layout: ql[128], qh[64], int8 scales[16],
// half d.
struct Q6KDequant {
    static constexpr constant short NL = 16;
    static constexpr constant short BLOCK_BYTES = 210;
    static inline void get(device const uchar* xb, short il, thread float4x4& reg) {
        const float d_all = float(*(device const half*)(xb + 208));
        device const uchar* ql8 = xb;
        device const uchar* qh8 = xb + 128;
        device const char* scales = (device const char*)(xb + 192);

        const short ql_off = 64 * (il / 8) + 32 * ((il / 2) & 1) + 16 * (il & 1);
        const short qh_off = 32 * (il / 8) + 16 * (il & 1);
        const float sc = float(scales[(il % 2) + 2 * (il / 2)]);
        il = (il / 2) & 3;

        const uint kmask1 = il > 1 ? (il > 2 ? 0xC0C0C0C0u : 0x30303030u)
                                   : (il > 0 ? 0x0C0C0C0Cu : 0x03030303u);
        const uint kmask2 = il > 1 ? 0xF0F0F0F0u : 0x0F0F0F0Fu;
        const float ml = d_all * sc * 32.0f;
        const float dl0 = d_all * sc;
        const float dl1 = dl0 / 256.0f;
        const float dl2 = dl0 / (256.0f * 256.0f);
        const float dl3 = dl0 / (256.0f * 256.0f * 256.0f);
        const uchar shr_h = il > 2 ? 2 : 0;
        const uchar shl_h = il > 1 ? 0 : (il > 0 ? 2 : 4);
        const uchar shr_l = il > 1 ? 4 : 0;

        for (short i = 0; i < 4; ++i) {
            // Rebuild llama's uint16 pair reads from bytes: the tensor is
            // only 2-byte aligned per row, so a ushort* cast is not safe.
            device const uchar* lp = ql8 + ql_off + 4 * i;
            device const uchar* hp = qh8 + qh_off + 4 * i;
            const uint low = ((uint(lp[0]) | (uint(lp[1]) << 8))
                           | ((uint(lp[2]) | (uint(lp[3]) << 8)) << 16)) & kmask2;
            const uint high = ((uint(hp[0]) | (uint(hp[1]) << 8))
                            | ((uint(hp[2]) | (uint(hp[3]) << 8)) << 16)) & kmask1;
            const uint q = ((high << shl_h) >> shr_h) | (low >> shr_l);
            reg[i][0] = dl0 * float(q & 0xFFu) - ml;
            reg[i][1] = dl1 * float(q & 0xFF00u) - ml;
            reg[i][2] = dl2 * float(q & 0xFF0000u) - ml;
            reg[i][3] = dl3 * float(q & 0xFF000000u) - ml;
        }
    }
};

"#;
