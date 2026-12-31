//! The routed experts' matmuls of a prefill: one expert plane by the
//! activation rows that picked it, through the kernel
//! [`crate::few_row::id_path`] names (#909).
//!
//! Both prefill paths come here, the fused stacks
//! (`crate::gpu::encode_moe_prefill_ffn`) and the host-routed launch
//! (`crate::gpu::launch_moe_prefill_q4_0`). The choice is per plane, as
//! ggml's is per tensor: gate and up read rows `hidden` wide and down
//! reads rows `ffn` wide, so one layer may take both kernels.

use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLDevice, MTLSize};
use std::ptr::NonNull;

use crate::dispatch::dispatch_counted;
use crate::few_row::{id_path, IdOp, IdPath};
use crate::gpu::{
    encode_moe_down_id, encode_moe_matvec_id, encode_mul_mm_id, encode_mul_mm_id_f16,
    ensure_pipeline, memory_barrier_resources, moe_row_blocks, moe_x_stride, mul_mm_id_f16_meta,
    mul_mm_id_meta, MetalError, MoePackedQ4, MoePackedResident, ResidentWeightBuffer,
};
use crate::moe_ids::IdsBinding;

type Buf = ProtocolObject<dyn MTLBuffer>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Plane {
    Gate,
    Up,
    Down,
}

/// The kernel and the activations it reads, in the width it reads them.
#[derive(Clone, Copy)]
pub(crate) enum Feed<'a> {
    /// `mul_mm_id` over activations already staged as half.
    GemmHalf(&'a Buf),
    /// `mul_mm_id` over f32 activations, rounded in the tile.
    GemmF32(&'a Buf),
    /// The GEMM of a matrix a head ([`crate::by_head::gemm_fn`]), over f32
    /// activations.
    GemmByHead(&'a Buf),
    /// `mul_mv_id`, f32 throughout.
    PerSlot(&'a Buf),
}

/// The kernel of each plane of one layer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct IdPaths {
    pub(crate) gate_up: IdPath,
    pub(crate) down: IdPath,
}

impl IdPaths {
    pub(crate) fn of(packed: &MoePackedQ4<'_>, op: IdOp) -> Self {
        // Gate and up share the staged activations, so they share a path.
        let gate_up = [packed.gate_kind, packed.up_kind]
            .map(|kind| id_path(kind, packed.hidden_rows, op))
            .into_iter()
            .find(|p| *p == IdPath::PerSlot);
        Self {
            gate_up: gate_up.unwrap_or(IdPath::Gemm),
            down: id_path(packed.down_kind, packed.ffn_rows, op),
        }
    }

    /// Whether any plane needs the per-expert slot lists (map0).
    pub(crate) fn any_gemm(self) -> bool {
        self.gate_up == IdPath::Gemm || self.down == IdPath::Gemm
    }
}

/// The slots of one launch and where each expert's are listed.
#[derive(Clone, Copy)]
pub(crate) struct IdSlots<'a> {
    pub(crate) n_tokens: usize,
    pub(crate) top_k: usize,
    /// Plane index of each slot's expert, `[n_tokens, top_k]`.
    pub(crate) ids: IdsBinding<'a>,
    /// map0's tile descriptors and slot lists. Read by the GEMM only.
    pub(crate) tiles: &'a Buf,
    pub(crate) lists: &'a Buf,
}

/// One plane of matrices of one shape, side by side.
pub(crate) struct IdPlane<'a> {
    pub(crate) kind: &'static str,
    pub(crate) w: &'a ResidentWeightBuffer,
    /// Bytes from one matrix to the next, and of a row.
    pub(crate) stride: usize,
    pub(crate) row_bytes: usize,
    /// Rows of one matrix.
    pub(crate) rows: usize,
    pub(crate) n: usize,
    /// What each matrix's product is multiplied by.
    pub(crate) scales: Option<&'a [f32]>,
    /// Whether the activations have a row a slot, or a row a token.
    pub(crate) x_per_slot: bool,
}

impl<'a> IdPlane<'a> {
    fn of(packed: &MoePackedQ4<'a>, bound: &'a MoePackedResident, plane: Plane) -> Self {
        let (kind, w, stride, row_bytes, rows, scales) = match plane {
            Plane::Gate => (
                packed.gate_kind,
                &bound.gate,
                packed.gate_stride,
                packed.gate_row_bytes,
                packed.ffn_rows,
                packed.scales.gate,
            ),
            Plane::Up => (
                packed.up_kind,
                &bound.up,
                packed.up_stride,
                packed.up_row_bytes,
                packed.ffn_rows,
                packed.scales.up,
            ),
            Plane::Down => (
                packed.down_kind,
                &bound.down,
                packed.down_stride,
                packed.down_row_bytes,
                packed.hidden_rows,
                packed.scales.down,
            ),
        };
        Self {
            kind,
            w,
            stride,
            row_bytes,
            rows,
            n: packed.n_experts,
            scales,
            x_per_slot: plane == Plane::Down,
        }
    }
}

/// `out[slot] = plane[ids[slot]] · x`, where `x` has a row a token for
/// gate and up and a row a slot for down.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_id_plane(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    packed: &MoePackedQ4<'_>,
    bound: &MoePackedResident,
    plane: Plane,
    feed: Feed<'_>,
    out: &Buf,
    slots: &IdSlots<'_>,
) -> Result<(), MetalError> {
    encode_id_product(
        enc,
        device,
        &IdPlane::of(packed, bound, plane),
        feed,
        out,
        slots,
    )
}

/// `out[slot] = plane[ids[slot]] · x` over any plane.
pub(crate) fn encode_id_product(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    plane: &IdPlane<'_>,
    feed: Feed<'_>,
    out: &Buf,
    slots: &IdSlots<'_>,
) -> Result<(), MetalError> {
    let IdPlane {
        kind,
        w,
        stride,
        row_bytes,
        rows,
        n,
        scales,
        x_per_slot,
    } = *plane;
    let (stride, row_bytes_u, rows) = (stride as u32, row_bytes as u32, rows as u32);
    let (n_tokens, top_k) = (slots.n_tokens as u32, slots.top_k as u32);
    let n_slots = slots.n_tokens * slots.top_k;
    let cols = moe_x_stride(row_bytes, kind)?;
    let gemm = |meta: Option<(&'static str, usize, usize)>| {
        meta.map(|(name, _, _)| name)
            .ok_or(MetalError::NoMoeIdKernel(kind))
    };
    let encoded = match feed {
        Feed::GemmHalf(x) | Feed::GemmF32(x) | Feed::GemmByHead(x) => {
            let (encode, name) = match feed {
                Feed::GemmHalf(_) => (
                    encode_mul_mm_id_f16 as crate::gpu::EncodeMulMmId,
                    gemm(mul_mm_id_f16_meta(kind))?,
                ),
                Feed::GemmByHead(_) => (
                    encode_mul_mm_id as _,
                    crate::by_head::gemm_fn(kind).ok_or(MetalError::NoMoeIdKernel(kind))?,
                ),
                _ => (encode_mul_mm_id as _, gemm(mul_mm_id_meta(kind))?),
            };
            encode(
                enc,
                device,
                name,
                w,
                stride,
                x,
                out,
                slots.lists,
                slots.tiles,
                n as u32,
                n_tokens,
                top_k,
                rows,
                cols,
                row_bytes_u,
                u32::from(x_per_slot),
            )
        }
        Feed::PerSlot(x) => {
            let ids = slots.ids;
            let blocks = moe_row_blocks(row_bytes, kind)?;
            if x_per_slot {
                encode_moe_down_id(
                    enc,
                    device,
                    kind,
                    w,
                    x,
                    out,
                    ids,
                    row_bytes_u,
                    blocks,
                    rows,
                    cols,
                    top_k,
                    stride,
                    n_tokens,
                    n_slots,
                )
            } else {
                encode_moe_matvec_id(
                    enc,
                    device,
                    kind,
                    w,
                    x,
                    out,
                    ids,
                    row_bytes_u,
                    blocks,
                    rows,
                    top_k,
                    stride,
                    n_tokens,
                    cols,
                    n_slots,
                )
            }
        }
    };
    encoded?;
    let ids = slots.ids;
    encode_slot_scales(enc, device, scales, n, rows as usize, out, ids, n_slots)
}

/// The most experts a scaled plane may have: their values are copied into
/// the encoder, which takes 4 KiB. ggml-metal's `mul_mm_id` stops at the
/// same count.
pub const MAX_SCALED_EXPERTS: usize = 1024;

const PLANE_SCALE_MSL: &str = r#"
#include <metal_stdlib>
using namespace metal;

// ggml `kernel_mul_mat_scale` for GGML_OP_MUL_MAT_ID: slot `pos.y` holds
// `rows` outputs of expert `ids[pos.y]`.
kernel void moe_plane_scale(
    device float* y [[buffer(0)]],
    constant float* scale [[buffer(1)]],
    device const int* ids [[buffer(2)]],
    constant uint& rows [[buffer(3)]],
    uint2 pos [[thread_position_in_grid]]
) {
    if (pos.x < rows) {
        y[pos.y * rows + pos.x] *= scale[ids[pos.y]];
    }
}
"#;

/// Multiplies each slot of `out`, which a routed product of `plane` was
/// just encoded into, by its expert's scale. Nothing for a plane without
/// scales. Every encoder of a [`MoePackedQ4`] plane ends here.
pub(crate) fn encode_plane_scale(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    packed: &MoePackedQ4<'_>,
    plane: Plane,
    out: &Buf,
    ids: IdsBinding<'_>,
    n_slots: usize,
) -> Result<(), MetalError> {
    let (scales, rows) = match plane {
        Plane::Gate => (packed.scales.gate, packed.ffn_rows),
        Plane::Up => (packed.scales.up, packed.ffn_rows),
        Plane::Down => (packed.scales.down, packed.hidden_rows),
    };
    encode_slot_scales(
        enc,
        device,
        scales,
        packed.n_experts,
        rows,
        out,
        ids,
        n_slots,
    )
}

/// Each slot of `out`, `rows` values, times the scale of its matrix, one
/// of `n`.
#[allow(clippy::too_many_arguments)]
fn encode_slot_scales(
    enc: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    scales: Option<&[f32]>,
    n: usize,
    rows: usize,
    out: &Buf,
    ids: IdsBinding<'_>,
    n_slots: usize,
) -> Result<(), MetalError> {
    let Some(scales) = scales else {
        return Ok(());
    };
    if scales.len() != n || scales.len() > MAX_SCALED_EXPERTS {
        return Err(MetalError::Unsupported("one scale an expert, 1024 at most"));
    }
    memory_barrier_resources(enc, &[out]);
    let pipe = ensure_pipeline(device, PLANE_SCALE_MSL, "moe_plane_scale")?;
    enc.setComputePipelineState(&pipe.0);
    // SAFETY: the buffers outlive the command buffer (it retains them),
    // `ids` holds `n_slots` ids below `n_experts` and `out` a row of
    // `rows` each, which the product before this wrote; `setBytes` copies
    // the scales and the count before returning.
    unsafe {
        enc.setBuffer_offset_atIndex(Some(out), 0, 0);
        enc.setBytes_length_atIndex(
            NonNull::new(scales.as_ptr() as *mut _).unwrap(),
            std::mem::size_of_val(scales),
            1,
        );
        enc.setBuffer_offset_atIndex(Some(ids.buf), ids.offset, 2);
        let mut rows_u = rows as u32;
        enc.setBytes_length_atIndex(
            NonNull::new(&mut rows_u as *mut u32 as *mut _).unwrap(),
            4,
            3,
        );
    }
    const TG: usize = 256;
    dispatch_counted(
        enc,
        MTLSize {
            width: rows.div_ceil(TG),
            height: n_slots,
            depth: 1,
        },
        MTLSize {
            width: TG,
            height: 1,
            depth: 1,
        },
    );
    Ok(())
}

#[cfg(test)]
mod tests;
