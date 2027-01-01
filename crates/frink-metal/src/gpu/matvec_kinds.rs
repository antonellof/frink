//! The matvec of each kind: its launch and its row in the table.

use super::*;

/// Launches the Q5_K matvec kernel. Verified on a real Apple M2 Pro GPU
/// -- see `crate::k_quant_mv`.
pub fn launch_q5_k_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_matvec(
        crate::k_quant_mv::q5_k_matvec_src(),
        "q5_k_matvec",
        176,
        256,
        weights,
        x,
        rows,
        row_bytes,
    )
}

/// Launches the Q6_K matvec kernel. Verified on a real Apple M2 Pro GPU
/// -- see `crate::k_quant_mv`.
/// The Q5_0 matvec, and the wrapper whose absence made `Q5_0` a
/// half-supported kind.
///
/// `Q5_0_MATVEC_KERNEL_SRC` and the `matvec_launch_meta` row landed
/// together, and both the capability tables were widened on the strength
/// of them. But `apply_gpu`'s single-matvec decode path dispatches
/// through a per-kind `launch_*_matvec` FUNCTION, and there was no Q5_0
/// one -- so `apply_gpu_batch`, `apply_gpu_multi` and the fused FFN all
/// ran Q5_0 on the GPU while single-token decode silently fell to the
/// CPU. That is exactly the mixed CPU/GPU split the widening was
/// supposed to close.
///
/// Derived from `matvec_launch_meta` rather than restating the
/// constants. The six wrappers above each hard-code the block size and
/// element count that the meta table already holds, which is a seventh
/// copy of the same data and is why one kind could be present in the
/// table and absent here without anything noticing.
pub fn launch_q5_0_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
) -> Result<Vec<f32>, MetalError> {
    let (src, name, block_bytes, block_elems, _) =
        matvec_launch_meta("Q5_0").ok_or(MetalError::CommandFailed)?;
    launch_matvec(
        src,
        name,
        block_bytes,
        block_elems,
        weights,
        x,
        rows,
        row_bytes,
    )
}

pub fn launch_q6_k_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_matvec(
        crate::k_quant_mv::q6_k_matvec_src(),
        "q6_k_matvec",
        210,
        256,
        weights,
        x,
        rows,
        row_bytes,
    )
}

/// Launches the IQ4_XS matvec kernel. Verified on a real Apple M2 Pro
/// GPU -- see `crate::k_quant_mv`.
pub fn launch_iq4_xs_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_matvec(
        crate::k_quant_mv::iq4_xs_matvec_src(),
        "iq4_xs_matvec",
        136,
        256,
        weights,
        x,
        rows,
        row_bytes,
    )
}

/// Launches the PTQ1_0 matvec kernel (`crate::ternary`).
pub fn launch_ptq1_0_matvec(
    weights: &[u8],
    x: &[f32],
    rows: usize,
    row_bytes: usize,
) -> Result<Vec<f32>, MetalError> {
    launch_matvec(
        crate::ternary::ptq1_0_matvec_src(),
        "ptq1_0_matvec",
        28,
        128,
        weights,
        x,
        rows,
        row_bytes,
    )
}

/// Kernel metadata for building a [`MatvecLaunch`] from a GGML quant
/// tag name used by `WeightMatrix` (Q8_0 / Q4_0 / Q4_K / Q5_K / Q6_K).
/// The fifth field is rows-per-threadgroup (`1` for legacy one-row
/// kernels; `2` for Q5_K/Q8_0; `4` for Q4_K/Q6_K/IQ4_XS; `8` for Q4_0).
/// Every kind [`matvec_launch_meta`] answers for. `rows_per_threadgroup`
/// walks this list to find a kernel by entry-point name; it used to
/// carry its own copy of the names, and the copy lacked the newest kind
/// (PTQ1_0), so that kernel was dispatched at one row per threadgroup
/// and answered zeros for every row but the first group's. The test
/// below holds the two together.
pub const MATVEC_KINDS: &[&str] = &[
    "F32", "Q8_0", "Q4_0", "Q5_0", "Q4_K", "Q5_K", "Q6_K", "IQ4_XS", "PTQ1_0", "Q2_K", "Q3_K",
    "IQ4_NL", "MXFP4", "IQ2_XXS", "IQ2_XS", "IQ2_S", "IQ3_XXS", "IQ3_S", "IQ1_S", "IQ1_M", "Q4_1",
    "Q5_1", "TQ1_0", "Q1_0", "Q2_0", "TQ2_0", "NVFP4",
];

pub fn matvec_launch_meta(kind: &str) -> Option<(&'static str, &'static str, usize, usize, usize)> {
    match kind {
        // BF16 is widened to f32 at load; only its batches differ.
        "F32" | "BF16" => Some((F32_MATVEC_KERNEL_SRC, "f32_matvec", 4, 1, 1)),
        "F16" => Some((F16_MATVEC_KERNEL_SRC, "f16_matvec", 2, 1, 1)),
        "Q8_0" => Some((Q8_0_MATVEC_KERNEL_SRC, "q8_0_matvec", 34, 32, 2)),
        "Q4_0" => Some((Q4_0_MATVEC_KERNEL_SRC, "q4_0_matvec", 18, 32, 8)),
        "Q5_0" => Some((Q5_0_MATVEC_KERNEL_SRC, "q5_0_matvec", 22, 32, 8)),
        "Q4_K" => Some((Q4_K_MATVEC_KERNEL_SRC, "q4_k_matvec", 144, 256, 4)),
        "Q5_K" => Some((
            crate::k_quant_mv::q5_k_matvec_src(),
            "q5_k_matvec",
            176,
            256,
            2,
        )),
        "Q6_K" => Some((
            crate::k_quant_mv::q6_k_matvec_src(),
            "q6_k_matvec",
            210,
            256,
            4,
        )),
        "IQ4_XS" => Some((
            crate::k_quant_mv::iq4_xs_matvec_src(),
            "iq4_xs_matvec",
            136,
            256,
            4,
        )),
        "PTQ1_0" => Some((
            crate::ternary::ptq1_0_matvec_src(),
            "ptq1_0_matvec",
            28,
            128,
            4,
        )),
        "Q2_K" => Some((
            crate::q2_k::q2_k_matvec_src(),
            "q2_k_matvec",
            84,
            256,
            crate::q2_k::ROWS_PER_TG,
        )),
        "Q3_K" => Some((
            crate::q3_k::q3_k_matvec_src(),
            "q3_k_matvec",
            110,
            256,
            crate::q3_k::ROWS_PER_TG,
        )),
        "IQ4_NL" => Some((
            crate::codebook4::codebook4_matvec_src(),
            "iq4_nl_matvec",
            18,
            32,
            4,
        )),
        "MXFP4" => Some((
            crate::codebook4::codebook4_matvec_src(),
            "mxfp4_matvec",
            17,
            32,
            4,
        )),
        _ => crate::gen_kinds::matvec_launch_meta(kind),
    }
}
