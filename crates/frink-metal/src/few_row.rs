//! ggml-metal's few-row matmul, and the one rule for which kernel a
//! batch of activation rows takes (#902).
//!
//! The half-staged GEMM (`mul_mm_sg`) rounds both operands to `half` in
//! its tile. ggml-metal does not run it on a short batch: from a
//! per-kind minimum ([`rows_min`]) to [`ROWS_MAX`] rows it runs
//! `kernel_mul_mv_mma_*`, which multiplies f32 weights by f32
//! activations (Q4_0, Q8_0 and Q5_K as exact small integers in half,
//! scaled in f32), and below that the decode matvec.
//!
//! [`mat_path`] is that choice (`ggml_metal_op_mul_mat_use_mma`, then
//! `_use_mm`). The encoders in `crate::gpu` ask it, so no caller picks a
//! kernel by its own row count. Activations stay f32 wherever it can
//! answer anything but the GEMM: [`stages_half`].
//!
//! [`id_path`] is the same choice for a routed matmul, whose rule is its
//! own (`ggml_metal_op_mul_mat_id_use_mm`, #909); `crate::moe_matmul`
//! encodes it.
//!
//! ggml folds a following residual ADD into the few-row store
//! (`ggml-metal-fusion.cpp`). That is the same f32 sum then the same f32
//! add, so it is a speed choice and is not ported.

use std::collections::HashMap;
use std::ptr::NonNull;
use std::sync::Mutex;

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{
    MTLBuffer, MTLComputeCommandEncoder, MTLComputePipelineState, MTLDevice, MTLSize,
};

use crate::dispatch::dispatch_counted;
use crate::gpu::{
    encode_matvec_with_offsets, ensure_pipeline, matvec_launch_meta, MatvecLaunch, MetalError,
    MulMmSgLaunch, ResidentWeightBuffer,
};

/// The most activation rows the few-row kernels take
/// (`GGML_METAL_MMA_ROWS_MAX`).
pub const ROWS_MAX: usize = 16;

/// Activation rows per 8x8 tile (`GGML_METAL_MMA_TILE_ROWS`).
const TILE_ROWS: usize = 8;

/// Weights per K step of the generic and Q5_K bodies
/// (`GGML_METAL_MMA_K_CHUNK`).
const K_CHUNK: usize = 64;

/// The fewest activation rows the GEMM takes
/// (`ggml_metal_op_mul_mat_use_mm`: `ne11 > 8`).
const GEMM_ROWS_MIN: usize = 9;

/// The narrowest weights the GEMM takes, at any number of rows
/// (`ggml_metal_op_mul_mat_use_mm`: `ne00 >= 32`).
pub(crate) const GEMM_COLS_MIN: usize = 32;

/// Whether `rows` activation rows go to the device as one batch. One row
/// is a decode step, with its own launches.
pub fn takes_batch(rows: usize) -> bool {
    rows >= 2
}

/// Whether the GEMM of a plain matrix rounds its activations to `half`: on
/// simdgroups it does, in its tile. The tensor units' reads them in place
/// (`kernel_mul_mm_tensor`), and its relaxed precision cuts them to eleven
/// significant bits: rounding them first gives another product. The routed
/// experts' GEMM is another kernel, which rounds on both (`kernel_mul_mm_id`'s
/// two arms).
pub(crate) fn gemm_rounds_activations() -> bool {
    !crate::gpu::f32_tiles::on() && !crate::tensor_mm::has_tensor()
}

/// Whether a batch of `rows` can be staged as `half`: only where every
/// matmul over it is the GEMM and it rounds them in any case
/// ([`gemm_rounds_activations`]). A GEMM with bfloat tiles has no entry for
/// half ([`crate::act_plane::ActElem::of_batch`]).
pub(crate) fn stages_half(rows: usize) -> bool {
    rows > ROWS_MAX && gemm_rounds_activations()
}

/// The kernel a batch of activation rows takes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MatPath {
    /// The decode matvec, once a row.
    PerRow,
    /// The few-row kernel over `rt` tiles of eight rows.
    FewRow { rt: usize },
    /// The GEMM, over tiles of the kind's own type.
    Gemm,
}

/// Which few-row body a kind has (`ggml_metal_mul_mv_mma_kind`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Body {
    /// Quants as exact integers in half, for 32-weight blocks; the MSL
    /// traits type.
    Blk(&'static str),
    Q5K,
    /// f32 weights from the GEMM's dequant functor.
    Gen,
}

/// One kind of the few-row kernels, keyed by its GEMM entry point.
#[derive(Debug, Clone, Copy)]
struct Kind {
    gemm: &'static str,
    /// [`matvec_launch_meta`]'s name for it.
    name: &'static str,
    /// The functor `Body::Gen` reads the weights through.
    dequant: &'static str,
}

const fn kind(gemm: &'static str, name: &'static str, dequant: &'static str) -> Kind {
    Kind {
        gemm,
        name,
        dequant,
    }
}

/// The kinds written out by hand in `crate::gpu`; the generated ones
/// come from [`crate::gen_kinds::KINDS`].
const KINDS: [Kind; 15] = [
    kind("f32_mul_mm_sg", "F32", "F32Dequant"),
    kind("f16_mul_mm_sg", "F16", "F16Dequant"),
    kind("f32_bf16_mul_mm_sg", "BF16", "F32Dequant"),
    kind("q4_0_mul_mm_sg", "Q4_0", "Q4_0Dequant"),
    kind("q5_0_mul_mm_sg", "Q5_0", "Q5_0Dequant"),
    kind("q8_0_mul_mm_sg", "Q8_0", "Q8_0Dequant"),
    kind("q2_k_mul_mm_sg", "Q2_K", "Q2KDequant"),
    kind("q3_k_mul_mm_sg", "Q3_K", "Q3KDequant"),
    kind("q4_k_mul_mm_sg", "Q4_K", "Q4KDequant"),
    kind("q5_k_mul_mm_sg", "Q5_K", "Q5KDequant"),
    kind("q6_k_mul_mm_sg", "Q6_K", "Q6KDequant"),
    kind("iq4_nl_mul_mm_sg", "IQ4_NL", "IQ4NLDequant"),
    kind("iq4_xs_mul_mm_sg", "IQ4_XS", "IQ4XSDequant"),
    kind("mxfp4_mul_mm_sg", "MXFP4", "MXFP4Dequant"),
    kind("ptq1_0_mul_mm_sg", "PTQ1_0", "PTQ1_0Dequant"),
];

/// The GEMM entry point of a matrix of kind `name`.
pub(crate) fn gemm_of(name: &str) -> Option<&'static str> {
    let mut own = KINDS.iter().filter(|k| k.name == name).map(|k| k.gemm);
    own.next()
        .or_else(|| crate::gen_kinds::by_name(name).map(|k| k.mm_sg))
}

/// The kind whose GEMM entry point is `gemm`.
fn by_gemm(gemm: &str) -> Option<Kind> {
    KINDS.iter().copied().find(|k| k.gemm == gemm).or_else(|| {
        crate::gen_kinds::KINDS
            .iter()
            .find(|k| k.mm_sg == gemm)
            .map(|k| kind(k.mm_sg, k.name, k.dequant))
    })
}

/// The fewest rows `name` takes a few-row kernel at
/// (`ggml_metal_mul_mv_mma_rows_min`), or `None` for a kind ggml has no
/// such kernel for (`ggml_metal_mul_mv_mma_type_supported`).
fn rows_min(name: &str) -> Option<usize> {
    match name {
        "TQ1_0" | "PTQ1_0" => None,
        "F32" => Some(6),
        "TQ2_0" => Some(5),
        "BF16" => Some(4),
        "Q4_K" | "Q5_0" | "Q5_1" | "Q2_K" | "IQ4_NL" | "MXFP4" | "Q2_0" | "NVFP4" | "F16" => {
            Some(3)
        }
        "Q4_0" | "Q4_1" | "Q8_0" | "Q5_K" | "Q6_K" | "Q3_K" | "IQ2_XXS" | "IQ2_XS" | "IQ2_S"
        | "IQ3_XXS" | "IQ3_S" | "IQ1_S" | "IQ1_M" | "IQ4_XS" | "Q1_0" => Some(2),
        _ => None,
    }
}

fn body(name: &str, rt: usize) -> Body {
    match (name, rt) {
        ("Q4_0", _) => Body::Blk("few_row_q4_0"),
        ("Q8_0", 1) => Body::Blk("few_row_q8_0"),
        ("Q5_K", _) => Body::Q5K,
        _ => Body::Gen,
    }
}

/// Weights per K step, which a row must hold a whole number of.
fn k_step(b: Body) -> usize {
    match b {
        Body::Blk(_) => 32,
        Body::Q5K | Body::Gen => K_CHUNK,
    }
}

/// Whether this GPU has the tile ggml-metal multiplies `name` on.
fn has_tile(name: &str) -> bool {
    name != "BF16" || crate::tensor_mm::has_bfloat()
}

/// The kernel `rows` activation rows over `cols`-wide weights of the kind
/// named `name` take. `aligned` is whether the weights start on an even
/// byte.
pub(crate) fn path_for(name: &str, cols: usize, rows: usize, aligned: bool) -> MatPath {
    let rt = if rows > TILE_ROWS { 2 } else { 1 };
    let few = rows_min(name).is_some_and(|min| {
        (min..=ROWS_MAX).contains(&rows)
            && aligned
            && cols > 0
            && cols.is_multiple_of(k_step(body(name, rt)))
    });
    if few {
        MatPath::FewRow { rt }
    } else if rows >= GEMM_ROWS_MIN && cols >= GEMM_COLS_MIN && has_tile(name) {
        MatPath::Gemm
    } else {
        MatPath::PerRow
    }
}

/// What ggml-metal's rule for a routed matmul reads besides the weight
/// rows: the whole batch's tokens and the layer's experts. A streamed
/// layer runs a batch in several launches over a slab of fewer experts,
/// and each launch still names the batch and the layer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IdOp {
    pub tokens: usize,
    pub experts: usize,
}

/// How a routed matmul runs (`GGML_OP_MUL_MAT_ID`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum IdPath {
    /// The decode matvec once a slot, in f32 (`mul_mv_id`).
    PerSlot,
    /// The GEMM over each expert's slots (`mul_mm_id`).
    Gemm,
}

/// `ggml_metal_op_mul_mat_id_use_mm` for weight rows `cols` wide of the kind
/// named `name`. There is no few-row kernel for a routed matmul.
pub(crate) fn id_path(name: &str, cols: usize, op: IdOp) -> IdPath {
    if cols >= 64 && op.experts <= 1024 && op.tokens >= 32 && has_tile(name) {
        IdPath::Gemm
    } else {
        IdPath::PerSlot
    }
}

/// Whether `rows` activation rows over each matrix of a plane of `kind`,
/// `cols` wide, are the GEMM's, for a product that runs through the routed
/// kernels because its matrices lie in one plane. Those have no few-row
/// form: what the GEMM does not take goes slot by slot, in f32 too.
pub(crate) fn plane_takes_gemm(kind: &str, cols: usize, rows: usize) -> bool {
    path_for(kind, cols, rows, true) == MatPath::Gemm
}

/// The kernel a batch of `rows` takes through `l`, whose weights are
/// bound from `weight_offset`.
pub(crate) fn mat_path(l: &MulMmSgLaunch<'_>, weight_offset: usize, rows: usize) -> MatPath {
    match by_gemm(l.fn_name) {
        Some(k) => path_for(k.name, l.cols(), rows, weight_offset.is_multiple_of(2)),
        None => MatPath::Gemm,
    }
}

/// Simdgroups per threadgroup and 8-row weight tiles
/// (`ggml_metal_op_mul_mat_mma_tiling`): fewer weight rows need a finer
/// split of K to fill the GPU.
fn tiling(weight_rows: usize, n_steps: usize, rt: usize) -> (usize, usize) {
    const SMEM_MAX: usize = 16384;
    const MIN_THREADGROUPS: usize = 128;
    let halve = |mut n: usize, limit: usize| {
        while n > 1 && n > limit {
            n /= 2;
        }
        n
    };
    let nsg = match weight_rows {
        0..=64 => 32,
        65..=6144 => 16,
        _ => 8,
    };
    let nsg = halve(nsg, n_steps);
    let nt_smem = SMEM_MAX / smem(nsg, 1, rt);
    let nt_rows = weight_rows / (MIN_THREADGROUPS * 8);
    (nsg, halve(4, nt_smem.min(nt_rows)))
}

/// Threadgroup bytes: one 8x8 f32 tile per simdgroup and output tile.
fn smem(nsg: usize, nt: usize, rt: usize) -> usize {
    nsg * nt * rt * 8 * 8 * 4
}

/// Entry name and source of one instantiation. One entry a unit, so a
/// first short prompt compiles only the kernels it runs. Leaked once per
/// `(kind, nt, rt)`: the pipeline cache keys on `&'static str`.
fn unit(k: Kind, nt: usize, rt: usize) -> (&'static str, &'static str) {
    type Units = HashMap<(&'static str, usize, usize), (&'static str, &'static str)>;
    static UNITS: Mutex<Option<Units>> = Mutex::new(None);
    let mut guard = UNITS.lock().unwrap_or_else(|p| p.into_inner());
    *guard
        .get_or_insert_with(HashMap::new)
        .entry((k.name, nt, rt))
        .or_insert_with(|| {
            let name = format!("{}_few_row_nt{nt}_rt{rt}", k.name.to_lowercase());
            let call = match body(k.name, rt) {
                Body::Blk(q) => format!("few_row_blk<{nt}, {rt}, {q}>"),
                Body::Q5K => format!("few_row_q5_k<{nt}, {rt}>"),
                Body::Gen => format!("few_row_gen<{nt}, {rt}, {}>", k.dequant),
            };
            let src = format!(
                "{}{FEW_ROW_MSL}FEW_ROW_ENTRY({name}, ({call}))\n",
                crate::gpu::gemm_functors_msl()
            );
            (
                Box::leak(name.into_boxed_str()),
                Box::leak(src.into_boxed_str()),
            )
        })
}

/// Encodes `out = x · Wᵀ` for `rows` f32 activation rows through the
/// few-row kernel.
#[allow(clippy::too_many_arguments)]
fn encode_few_row(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    l: &MulMmSgLaunch<'_>,
    w: &ResidentWeightBuffer,
    x: &ProtocolObject<dyn MTLBuffer>,
    out: &ProtocolObject<dyn MTLBuffer>,
    rows: usize,
    rt: usize,
) -> Result<(), MetalError> {
    let k = by_gemm(l.fn_name).ok_or(MetalError::CommandFailed)?;
    let n_steps = l.cols() / k_step(body(k.name, rt));
    let (mut nsg, nt) = tiling(l.rows, n_steps, rt);
    let (name, src) = unit(k, nt, rt);
    let pipeline = ensure_pipeline(device, src, name)?;
    while nsg > 1 && pipeline.0.maxTotalThreadsPerThreadgroup() < nsg * 32 {
        nsg /= 2;
    }
    enc.setComputePipelineState(&pipeline.0);
    // SAFETY: the buffers outlive the command buffer (it retains them),
    // `weight_offset` is the tensor's start in its buffer, and `setBytes`
    // copies each local before returning.
    unsafe {
        enc.setBuffer_offset_atIndex(Some(&w.buffer), w.weight_offset, 0);
        enc.setBuffer_offset_atIndex(Some(x), 0, 1);
        enc.setBuffer_offset_atIndex(Some(out), 0, 2);
        for (idx, mut v) in [
            (3usize, l.rows as u32),
            (4, l.cols() as u32),
            (5, rows as u32),
            (6, l.row_bytes as u32),
        ] {
            enc.setBytes_length_atIndex(
                NonNull::new(&mut v as *mut u32 as *mut _).unwrap(),
                4,
                idx,
            );
        }
        enc.setThreadgroupMemoryLength_atIndex(smem(nsg, nt, rt), 0);
    }
    dispatch_counted(
        enc,
        MTLSize {
            width: l.rows.div_ceil(8 * nt),
            height: rows.div_ceil(8 * rt),
            depth: 1,
        },
        MTLSize {
            width: 32 * nsg,
            height: 1,
            depth: 1,
        },
    );
    crate::gpu::encode_product_scale(enc, device, l.scale, out, 0, l.rows * rows)
}

/// Encodes `out = x · Wᵀ` as one decode matvec a row. The outputs are
/// disjoint, so the rows need no barrier between them.
fn encode_per_row(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    l: &MulMmSgLaunch<'_>,
    w: &ResidentWeightBuffer,
    x: &ProtocolObject<dyn MTLBuffer>,
    out: &ProtocolObject<dyn MTLBuffer>,
    rows: usize,
) -> Result<(), MetalError> {
    let k = by_gemm(l.fn_name).ok_or(MetalError::CommandFailed)?;
    let (kernel_src, fn_name, block_bytes, block_elems, rows_per_tg) =
        matvec_launch_meta(k.name).ok_or(MetalError::CommandFailed)?;
    let launch = MatvecLaunch {
        kernel_src,
        fn_name,
        block_bytes,
        block_elems,
        weights: l.weights,
        rows: l.rows,
        row_bytes: l.row_bytes,
        rows_per_tg,
        scale: l.scale,
    };
    for r in 0..rows {
        encode_matvec_with_offsets(
            enc,
            device,
            &launch,
            w,
            x,
            r * l.cols() * 4,
            out,
            r * l.rows * 4,
        )?;
    }
    Ok(())
}

/// Encodes `rows` rows that ggml-metal multiplies `group` at a time: a
/// product over a third dimension takes its kernel by the rows of one
/// slice (`ne11`), not of all.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_in_groups(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    l: &MulMmSgLaunch<'_>,
    w: &ResidentWeightBuffer,
    x: &ProtocolObject<dyn MTLBuffer>,
    out: &ProtocolObject<dyn MTLBuffer>,
    rows: usize,
    group: usize,
) -> Result<(), MetalError> {
    match mat_path(l, w.weight_offset, group) {
        MatPath::Gemm => crate::gpu::encode_gemm_tiles(enc, device, l, w, x, out, rows),
        MatPath::FewRow { rt } => encode_few_row(enc, device, l, w, x, out, rows, rt),
        MatPath::PerRow => encode_per_row(enc, device, l, w, x, out, rows),
    }
}

/// Encodes the batch through the kernel [`mat_path`] names, or answers
/// `false` for the GEMM, which the caller encodes.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_unless_gemm(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    l: &MulMmSgLaunch<'_>,
    w: &ResidentWeightBuffer,
    x: &ProtocolObject<dyn MTLBuffer>,
    out: &ProtocolObject<dyn MTLBuffer>,
    rows: usize,
) -> Result<bool, MetalError> {
    match mat_path(l, w.weight_offset, rows) {
        MatPath::Gemm => return Ok(false),
        MatPath::FewRow { rt } => encode_few_row(enc, device, l, w, x, out, rows, rt)?,
        MatPath::PerRow => encode_per_row(enc, device, l, w, x, out, rows)?,
    }
    Ok(true)
}

/// `kernels/mul_mv_mma.metal` at the pin, over frink's dequant functors.
/// The batch dimensions and the fused residual are left out; `NSG` is
/// the threadgroup's own size instead of a function constant.
const FEW_ROW_MSL: &str = include_str!("few_row.metal");

#[cfg(test)]
pub(crate) mod tests;
