//! The slot-parallel MoE matvecs (`mul_mv_id`) built from a kind's own
//! decode matvec (#405).
//!
//! ggml's `kernel_mul_mv_id` is one template over the plain matvec's
//! `_impl`: slot `tgpig.z` reads its expert id, offsets the weights to
//! that expert, the activation to its token and the output to its slot,
//! and runs the same body. The Q2_K, Q3_K, IQ4_NL, MXFP4, Q5_K, Q6_K,
//! IQ4_XS, IQ1/IQ2/IQ3, Q4_1, Q5_1, TQ1_0, Q1_0, Q2_0, TQ2_0 and NVFP4 matvecs are
//! written as such an `_impl` (`crate::q2_k`, `crate::q3_k`, `crate::codebook4`,
//! `crate::k_quant_mv`, `crate::iq`, `crate::dq_mv`), so their id kernels are generated
//! here from that one function: the dequant and the dot exist once per kind, and
//! the decode matvec's own kernel-vs-CPU tests cover the body the id
//! kernel runs.
//!
//! Each `_impl` takes `(weights, x, out, row_bytes, n_blocks_per_row,
//! n_rows, tgpig, tiisg, sgitg, table)`; `table` is 32 floats of
//! threadgroup memory the codebook formats (IQ4_NL, MXFP4, IQ4_XS)
//! stage their values in and the K-quants ignore. The entries' buffer layout is the one
//! `gpu::encode_moe_matvec_id` and `gpu::encode_moe_down_id` bind.
//! F32 has a small body of its own ([`F32_ID_SRC`]).

use crate::gpu::matvec_launch_meta;

/// The two entry points for one kind: `{PREFIX}_moe_matvec_id` (gate
/// and up: activation row `token`, output row `slot`) and
/// `{PREFIX}_moe_down_id` (activation row `slot`, `ffn_rows` wide;
/// output row `slot`, `hidden_rows` wide). The slot is uniform over a
/// threadgroup, so the early return cannot split a barrier.
pub(crate) const MOE_MV_ID_MSL: &str = r#"
#define MOE_MV_ID_ENTRIES(PREFIX, IMPL)                                     \
kernel void PREFIX##_moe_matvec_id(                                         \
    device const uchar* w_all [[buffer(0)]],                                \
    device const float* x [[buffer(1)]],                                    \
    device float* out [[buffer(2)]],                                        \
    device const int* ids [[buffer(3)]],                                    \
    constant uint& row_bytes [[buffer(4)]],                                 \
    constant uint& n_blocks_per_row [[buffer(5)]],                          \
    constant uint& n_rows [[buffer(6)]],                                    \
    constant uint& top_k [[buffer(7)]],                                     \
    constant uint& expert_stride [[buffer(8)]],                             \
    constant uint& n_tokens [[buffer(9)]],                                  \
    constant uint& x_stride [[buffer(10)]],                                 \
    uint3 tgpig [[threadgroup_position_in_grid]],                           \
    uint tiisg [[thread_index_in_simdgroup]],                               \
    uint sgitg [[simdgroup_index_in_threadgroup]]                           \
) {                                                                         \
    threadgroup float table[32];                                            \
    const uint slot = tgpig.z;                                              \
    if (slot >= n_tokens * top_k) return;                                   \
    const uint token = slot / top_k;                                        \
    const uint eid = uint(ids[slot]);                                       \
    IMPL(w_all + (size_t)eid * expert_stride,                               \
         x + (size_t)token * x_stride,                                      \
         out + (size_t)slot * n_rows,                                       \
         row_bytes, n_blocks_per_row, n_rows, tgpig.x, tiisg, sgitg, table); \
}                                                                           \
kernel void PREFIX##_moe_down_id(                                           \
    device const uchar* down_all [[buffer(0)]],                             \
    device const float* act [[buffer(1)]],                                  \
    device float* expert_out [[buffer(2)]],                                 \
    device const int* ids [[buffer(3)]],                                    \
    constant uint& row_bytes [[buffer(4)]],                                 \
    constant uint& n_blocks_per_row [[buffer(5)]],                          \
    constant uint& hidden_rows [[buffer(6)]],                               \
    constant uint& ffn_rows [[buffer(7)]],                                  \
    constant uint& top_k [[buffer(8)]],                                     \
    constant uint& expert_stride [[buffer(9)]],                             \
    constant uint& n_tokens [[buffer(10)]],                                 \
    uint3 tgpig [[threadgroup_position_in_grid]],                           \
    uint tiisg [[thread_index_in_simdgroup]],                               \
    uint sgitg [[simdgroup_index_in_threadgroup]]                           \
) {                                                                         \
    threadgroup float table[32];                                            \
    const uint slot = tgpig.z;                                              \
    if (slot >= n_tokens * top_k) return;                                   \
    const uint eid = uint(ids[slot]);                                       \
    IMPL(down_all + (size_t)eid * expert_stride,                            \
         act + (size_t)slot * ffn_rows,                                     \
         expert_out + (size_t)slot * hidden_rows,                           \
         row_bytes, n_blocks_per_row, hidden_rows, tgpig.x, tiisg, sgitg,   \
         table);                                                            \
}
"#;

/// Threads per threadgroup of every generated id kernel: two
/// simdgroups, as each kind's decode matvec runs.
const TG_THREADS: usize = 64;

/// Plain f32 experts: a dot a threadgroup, two simdgroups wide, for a file
/// kept unquantized. Its decode matvec takes two rows and up to eight
/// simdgroups, so the body here is its own.
const F32_ID_SRC: &str = r#"
inline void f32_id_impl(
    device const uchar* weights, device const float* x, device float* out,
    uint row_bytes, uint cols, uint n_rows,
    uint row, uint tiisg, uint sgitg, threadgroup float* part
) {
    if (row >= n_rows) return;
    device const float* w = (device const float*)(weights + (size_t)row * row_bytes);
    float sum = 0.0f;
    for (uint i = sgitg * 32u + tiisg; i < cols; i += 64u) {
        sum += w[i] * x[i];
    }
    sum = simd_sum(sum);
    if (tiisg == 0u) part[sgitg] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg == 0u && tiisg == 0u) out[row] = part[0] + part[1];
}
MOE_MV_ID_ENTRIES(f32, f32_id_impl)
"#;

fn f32_id_src() -> &'static str {
    static SRC: std::sync::OnceLock<String> = std::sync::OnceLock::new();
    SRC.get_or_init(|| {
        let head = "#include <metal_stdlib>\nusing namespace metal;\n";
        format!("{head}{MOE_MV_ID_MSL}{F32_ID_SRC}")
    })
}

/// The kinds whose id kernels this module generates, the matvec
/// translation unit that holds them, and their entry-point prefix.
fn kind_entry(kind: &str) -> Option<(&'static str, &'static str)> {
    match kind {
        "F32" | "BF16" => Some((f32_id_src(), "f32")),
        "Q2_K" => Some((crate::q2_k::q2_k_matvec_src(), "q2_k")),
        "Q3_K" => Some((crate::q3_k::q3_k_matvec_src(), "q3_k")),
        "IQ4_NL" => Some((crate::codebook4::codebook4_matvec_src(), "iq4_nl")),
        "MXFP4" => Some((crate::codebook4::codebook4_matvec_src(), "mxfp4")),
        "Q5_K" => Some((crate::k_quant_mv::q5_k_matvec_src(), "q5_k")),
        "Q6_K" => Some((crate::k_quant_mv::q6_k_matvec_src(), "q6_k")),
        "IQ4_XS" => Some((crate::k_quant_mv::iq4_xs_matvec_src(), "iq4_xs")),
        _ => crate::gen_kinds::by_name(kind).map(|k| (crate::gen_kinds::matvec_src(k), k.prefix)),
    }
}

/// The kinds [`dispatch`] answers for.
#[cfg(test)]
pub(crate) const KINDS: [&str; 22] = [
    "F32", "Q2_K", "Q3_K", "IQ4_NL", "MXFP4", "Q5_K", "Q6_K", "IQ4_XS", "IQ2_XXS", "IQ2_XS",
    "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "Q4_1", "Q5_1", "TQ1_0", "Q1_0", "Q2_0",
    "TQ2_0", "NVFP4",
];

/// One generated id kernel's launch: source, entry point, rows per
/// threadgroup (the decode matvec's, from `matvec_launch_meta`) and
/// threadgroup shape. `down` picks `_moe_down_id` over `_moe_matvec_id`.
pub(crate) fn dispatch(kind: &str, down: bool) -> Option<crate::gpu::MoeMatvecIdDispatch> {
    let (kernel_src, prefix) = kind_entry(kind)?;
    let (_, _, _, _, rows_per_tg) = matvec_launch_meta(kind)?;
    let fn_name = match (prefix, down) {
        ("f32", false) => "f32_moe_matvec_id",
        ("f32", true) => "f32_moe_down_id",
        ("q2_k", false) => "q2_k_moe_matvec_id",
        ("q2_k", true) => "q2_k_moe_down_id",
        ("q3_k", false) => "q3_k_moe_matvec_id",
        ("q3_k", true) => "q3_k_moe_down_id",
        ("iq4_nl", false) => "iq4_nl_moe_matvec_id",
        ("iq4_nl", true) => "iq4_nl_moe_down_id",
        ("mxfp4", false) => "mxfp4_moe_matvec_id",
        ("mxfp4", true) => "mxfp4_moe_down_id",
        ("q5_k", false) => "q5_k_moe_matvec_id",
        ("q5_k", true) => "q5_k_moe_down_id",
        ("q6_k", false) => "q6_k_moe_matvec_id",
        ("q6_k", true) => "q6_k_moe_down_id",
        ("iq4_xs", false) => "iq4_xs_moe_matvec_id",
        ("iq4_xs", true) => "iq4_xs_moe_down_id",
        _ => {
            let k = crate::gen_kinds::by_name(kind)?;
            if down {
                k.moe_down_id
            } else {
                k.moe_matvec_id
            }
        }
    };
    Some(crate::gpu::MoeMatvecIdDispatch {
        kernel_src,
        fn_name,
        rows_per_tg,
        tg_threads: (TG_THREADS, 1, 1),
        tg_mem: 0,
    })
}

#[cfg(test)]
mod tests;
