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
use objc2_metal::{MTLBuffer, MTLComputeCommandEncoder, MTLDevice};

use crate::few_row::{id_path, IdOp, IdPath};
use crate::gpu::{
    encode_moe_down_id, encode_moe_matvec_id, encode_mul_mm_id, encode_mul_mm_id_f16,
    moe_row_blocks, moe_x_stride, mul_mm_id_f16_meta, mul_mm_id_meta, MetalError, MoePackedQ4,
    MoePackedResident,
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
        Self {
            gate_up: id_path(packed.hidden_rows, op),
            down: id_path(packed.ffn_rows, op),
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
    pub(crate) ids: &'a Buf,
    /// map0's tile descriptors and slot lists. Read by the GEMM only.
    pub(crate) tiles: &'a Buf,
    pub(crate) lists: &'a Buf,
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
    let (kind, w, stride, row_bytes, rows) = match plane {
        Plane::Gate => (
            packed.gate_kind,
            &bound.gate,
            packed.gate_stride,
            packed.gate_row_bytes,
            packed.ffn_rows,
        ),
        Plane::Up => (
            packed.up_kind,
            &bound.up,
            packed.up_stride,
            packed.up_row_bytes,
            packed.ffn_rows,
        ),
        Plane::Down => (
            packed.down_kind,
            &bound.down,
            packed.down_stride,
            packed.down_row_bytes,
            packed.hidden_rows,
        ),
    };
    let (stride, row_bytes_u, rows) = (stride as u32, row_bytes as u32, rows as u32);
    let (n_tokens, top_k) = (slots.n_tokens as u32, slots.top_k as u32);
    let n_slots = slots.n_tokens * slots.top_k;
    let cols = moe_x_stride(row_bytes, kind)?;
    let gemm = |meta: Option<(&'static str, usize, usize)>| {
        meta.map(|(name, _, _)| name)
            .ok_or(MetalError::NoMoeIdKernel(kind))
    };
    match feed {
        Feed::GemmHalf(x) | Feed::GemmF32(x) => {
            let (encode, name) = match feed {
                Feed::GemmHalf(_) => (
                    encode_mul_mm_id_f16 as crate::gpu::EncodeMulMmId,
                    gemm(mul_mm_id_f16_meta(kind))?,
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
                packed.n_experts as u32,
                n_tokens,
                top_k,
                rows,
                cols,
                row_bytes_u,
                u32::from(plane == Plane::Down),
            )
        }
        Feed::PerSlot(x) => {
            let ids = IdsBinding::whole(slots.ids);
            let blocks = moe_row_blocks(row_bytes, kind)?;
            if plane == Plane::Down {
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
    }
}

#[cfg(test)]
mod tests;
