//! The load-time validation that a layer's experts sit in contiguous
//! planes the Metal MoE kernels can index.

use frink_core::weight_matrix::{QuantKind, WeightBytes, WeightMatrix};
use std::sync::Arc;

#[cfg(feature = "metal")]
use crate::decoder::MoePackedQ4Planes;
#[cfg(feature = "metal")]
use frink_moe::ExpertWeights;

/// One role's experts (all gates, or all downs) as one plane of the file.
#[cfg_attr(not(feature = "metal"), allow(dead_code))]
pub(crate) struct ExpertPlane {
    /// Every expert's bytes, expert 0 first.
    pub(crate) bytes: WeightBytes,
    pub(crate) kind: QuantKind,
    /// Rows of one expert.
    pub(crate) rows: usize,
    /// Bytes from one expert to the next: one expert's length, and more
    /// only from [`spaced_plane`].
    pub(crate) stride: usize,
    /// Bytes of one row.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(crate) row_bytes: usize,
}

/// `experts` as one plane: each a quantized matrix mapped from the same
/// file, one kind and row count, back to back. `None` otherwise. The
/// ONE contiguity check every packed-expert launch takes (the
/// decoder's `mul_mm_id` / `mul_mv_id` planes and Inkling 2's
/// device run).
#[cfg_attr(not(feature = "metal"), allow(dead_code))]
pub(crate) fn contiguous_plane<'a>(
    experts: impl Iterator<Item = &'a WeightMatrix>,
) -> Option<ExpertPlane> {
    spaced_plane(experts).filter(|p| p.stride == p.rows * p.row_bytes)
}

/// [`contiguous_plane`], or the same number of bytes between each expert and
/// the next: the gates, or the ups, of a file that keeps an expert's two in
/// one tensor (`ffn_gate_up_exps`).
#[cfg_attr(not(feature = "metal"), allow(dead_code))]
fn spaced_plane<'a>(mut experts: impl Iterator<Item = &'a WeightMatrix>) -> Option<ExpertPlane> {
    type Mapped<'m> = (
        &'m Arc<frink_gguf::MmapHandle>,
        &'m std::ops::Range<usize>,
        usize,
        QuantKind,
    );
    fn mapped(m: &WeightMatrix) -> Option<Mapped<'_>> {
        match m {
            WeightMatrix::Quantized {
                data: WeightBytes::Mapped { mmap, range },
                rows,
                kind,
                ..
            } => Some((mmap, range, *rows, *kind)),
            _ => None,
        }
    }
    let (mmap0, range0, rows, kind) = mapped(experts.next()?)?;
    let len = range0.len();
    if len == 0 || rows == 0 {
        return None;
    }
    let (mut n, mut stride) = (1, len);
    for m in experts {
        let (mmap, range, r, k) = mapped(m)?;
        if n == 1 {
            stride = range.start.checked_sub(range0.start)?;
        }
        if stride < len
            || !Arc::ptr_eq(mmap, mmap0)
            || r != rows
            || k != kind
            || range.len() != len
            || range.start != range0.start + n * stride
        {
            return None;
        }
        n += 1;
    }
    Some(ExpertPlane {
        bytes: WeightBytes::Mapped {
            mmap: Arc::clone(mmap0),
            range: range0.start..range0.start + (n - 1) * stride + len,
        },
        kind,
        rows,
        stride,
        row_bytes: len / rows,
    })
}

/// The Metal packed-expert name of `kind`, or `None` when no simdgroup
/// GEMM serves it. The ONE table both packed planes take: the resident
/// planes below and a streamed layer's slab planes
/// (`decoder::metal_moe_slab`).
#[cfg(feature = "metal")]
pub(crate) fn metal_packed_kind(kind: QuantKind) -> Option<&'static str> {
    let kind_str = match kind {
        // No `mul_mm_id` or `mul_mv_id` kernel.
        QuantKind::Ptq1_0 => return None,
        k => k.metal_kind_name()?,
    };
    frink_metal::gpu::mul_mm_sg_meta(kind_str)?;
    Some(kind_str)
}

/// When every routed expert is mmap-backed with a Metal simdgroup-GEMM
/// kind and back-to-back slices, record the combined gate/up/down planes
/// for Metal packed MoE. Gate/up/down may differ in kind (e.g. Q4_K /
/// Q4_K / Q8_0) but must be uniform across experts per role.
#[cfg(feature = "metal")]
pub(crate) fn try_build_moe_packed_q4_planes(
    experts: &[ExpertWeights],
) -> Option<MoePackedQ4Planes> {
    mapped_planes(experts).filter(MoePackedQ4Planes::is_back_to_back)
}

/// [`try_build_moe_packed_q4_planes`] of [`spaced_plane`]s.
#[cfg(feature = "metal")]
fn mapped_planes(experts: &[ExpertWeights]) -> Option<MoePackedQ4Planes> {
    let sg_kind = metal_packed_kind;
    let gate = spaced_plane(experts.iter().map(|e| e.gate.scale_parts().0))?;
    let up = spaced_plane(experts.iter().map(|e| e.up.scale_parts().0))?;
    let down = spaced_plane(experts.iter().map(|e| e.down.scale_parts().0))?;
    let scales = expert_scales(experts)?;
    if up.rows != gate.rows {
        return None;
    }
    let row_bytes = [gate.row_bytes, up.row_bytes, down.row_bytes];
    let planes = MoePackedQ4Planes::new(
        gate.bytes,
        up.bytes,
        down.bytes,
        gate.stride,
        up.stride,
        down.stride,
        experts.len(),
        gate.rows,
        down.rows,
        sg_kind(gate.kind)?,
        sg_kind(up.kind)?,
        sg_kind(down.kind)?,
    );
    Some(planes.with_row_bytes(row_bytes).with_scales(scales))
}

/// What the product of each matrix of a plane is multiplied by, `None`
/// where none has a scale.
#[cfg(feature = "metal")]
fn plane_scales<'a>(matrices: impl Iterator<Item = &'a WeightMatrix>) -> Option<Vec<f32>> {
    let scales: Vec<_> = matrices.map(|m| m.scale_parts().1).collect();
    scales
        .iter()
        .any(Option::is_some)
        .then(|| scales.iter().map(|s| s.unwrap_or(1.0)).collect())
}

/// What each expert's gate, up and down products are multiplied by, for
/// [`MoePackedQ4Planes::with_scales`]. The outer `None` is a layer with
/// more scaled experts than the kernel takes.
#[cfg(feature = "metal")]
fn expert_scales(experts: &[ExpertWeights]) -> Option<[Option<Vec<f32>>; 3]> {
    let role = |of: fn(&ExpertWeights) -> &WeightMatrix| plane_scales(experts.iter().map(of));
    let scales = [role(|e| &e.gate), role(|e| &e.up), role(|e| &e.down)];
    let fits = experts.len() <= frink_metal::gpu::MAX_SCALED_EXPERTS;
    (fits || scales.iter().all(Option::is_none)).then_some(scales)
}

/// Plain-float matrices of one shape and one type copied side by side:
/// their bytes in f32, the rows of one, the bytes from one to the next, and
/// the kind the id kernels know them by.
#[cfg(feature = "metal")]
fn f32_plane<'a>(
    experts: impl Iterator<Item = &'a WeightMatrix>,
) -> Option<(WeightBytes, usize, usize, &'static str)> {
    let (mut bytes, mut one, mut n) = (Vec::new(), None, 0);
    for m in experts {
        let (t, kind) = match m.scale_parts().0 {
            WeightMatrix::F32(t) => (t, "F32"),
            WeightMatrix::Bf16(t) => (t, "BF16"),
            _ => return None,
        };
        let this = (t.shape[0], t.shape[1], kind);
        if *one.get_or_insert(this) != this {
            return None;
        }
        bytes.extend(t.data.iter().flat_map(|v| v.to_le_bytes()));
        n += 1;
    }
    let stride = bytes.len() / n.max(1);
    let (rows, _, kind) = one?;
    Some((WeightBytes::Owned(bytes), rows, stride, kind))
}

/// One matrix a head of one tensor, as [`pack_experts`] takes a layer's
/// experts.
#[cfg(feature = "metal")]
pub(crate) struct HeadPlane {
    pub(crate) bytes: WeightBytes,
    pub(crate) kind: &'static str,
    pub(crate) rows: usize,
    pub(crate) scales: Option<Vec<f32>>,
}

/// `heads` as one plane of a kind with an id kernel, or `None`.
#[cfg(feature = "metal")]
pub(crate) fn pack_heads(heads: &[WeightMatrix]) -> Option<HeadPlane> {
    let scales = plane_scales(heads.iter());
    if scales.is_some() && heads.len() > frink_metal::gpu::MAX_SCALED_EXPERTS {
        return None;
    }
    let (bytes, rows, kind) = match contiguous_plane(heads.iter().map(|h| h.scale_parts().0)) {
        Some(p) => (p.bytes, p.rows, metal_packed_kind(p.kind)?),
        None => {
            let (bytes, rows, _, kind) = f32_plane(heads.iter())?;
            (bytes, rows, kind)
        }
    };
    Some(HeadPlane {
        bytes,
        kind,
        rows,
        scales,
    })
}

/// The planes a dedicated engine's Metal run indexes: the file's own when
/// it maps them ([`mapped_planes`]), and for a file kept
/// in f32 or BF16, whose tensors are loaded one by one, a copy of them side by
/// side.
#[cfg(feature = "metal")]
pub(crate) fn pack_experts(experts: &[ExpertWeights]) -> Option<MoePackedQ4Planes> {
    if let Some(mapped) = mapped_planes(experts) {
        return Some(mapped);
    }
    let (gate, ffn, gate_stride, gate_kind) = f32_plane(experts.iter().map(|e| &e.gate))?;
    let (up, up_rows, up_stride, up_kind) = f32_plane(experts.iter().map(|e| &e.up))?;
    let (down, hidden, down_stride, down_kind) = f32_plane(experts.iter().map(|e| &e.down))?;
    let scales = expert_scales(experts)?;
    (up_rows == ffn).then(|| {
        MoePackedQ4Planes::new(
            gate,
            up,
            down,
            gate_stride,
            up_stride,
            down_stride,
            experts.len(),
            ffn,
            hidden,
            gate_kind,
            up_kind,
            down_kind,
        )
        .with_scales(scales)
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::engine_factory::{load_inkling2_engine_from_path, ServedEngine};

    /// A layer's experts as the loader maps them are one plane; out of
    /// order, or with one expert dropped from the middle, they are not.
    #[test]
    fn a_plane_is_back_to_back_experts_of_one_file() {
        let path = format!(
            "{}/tests/fixtures/inkling2_q8_tiny.gguf",
            env!("CARGO_MANIFEST_DIR")
        );
        let Ok(ServedEngine::Inkling2(engine)) =
            load_inkling2_engine_from_path(std::path::Path::new(&path))
        else {
            panic!("the Q8_0 Inkling fixture loads");
        };
        let experts = &engine.weights.layers[0].gate_up;
        let n = experts.len();
        let p = contiguous_plane(experts.iter()).expect("mapped back to back");
        assert_eq!(p.rows, experts[0].rows());
        assert_eq!(p.bytes.as_slice().len(), n * p.stride);
        assert_eq!(p.kind, QuantKind::Q8_0);
        assert!(contiguous_plane(experts.iter().rev()).is_none(), "reversed");
        let gap = [&experts[0], &experts[2]];
        assert!(contiguous_plane(gap.into_iter()).is_none(), "a gap");
        // Every other expert is a plane with a gap of one in each step;
        // steps that differ, or that go back, are none.
        let even = spaced_plane(gap.into_iter()).expect("evenly spaced");
        assert_eq!((even.stride, even.row_bytes), (2 * p.stride, p.row_bytes));
        assert_eq!(even.bytes.as_slice(), &p.bytes.as_slice()[..3 * p.stride]);
        let uneven = [&experts[0], &experts[2], &experts[3]];
        assert!(spaced_plane(uneven.into_iter()).is_none(), "uneven");
        assert!(spaced_plane(experts.iter().rev()).is_none(), "backwards");
        let twice = [&experts[0], &experts[0]];
        assert!(spaced_plane(twice.into_iter()).is_none(), "one twice");
    }

    /// The gates and the ups of a file that fuses them are planes of the
    /// file for a dedicated engine, and the general decoder packs none.
    ///
    /// Sabotage: drop `is_back_to_back`, or `with_row_bytes`.
    #[cfg(feature = "metal")]
    #[test]
    fn fused_gates_and_ups_are_planes_with_a_step_of_both() {
        let path = format!(
            "{}/tests/fixtures/zaya1_gpu_q8_tiny.gguf",
            env!("CARGO_MANIFEST_DIR")
        );
        let loaded =
            crate::engine_factory::load_zaya1_engine_from_path(std::path::Path::new(&path), None);
        let Ok(ServedEngine::Zaya1(engine)) = loaded else {
            panic!("the Q8_0 ZAYA1 fixture loads");
        };
        let crate::decoder::ExpertBacking::Resident(experts) =
            &engine.weights.layers[0].moe.routed.experts
        else {
            panic!("resident experts");
        };
        assert!(try_build_moe_packed_q4_planes(experts).is_none());
        let planes = pack_experts(experts).expect("planes of the file");
        let v = planes.view();
        let steps = [
            (v.gate_stride, v.gate_row_bytes),
            (v.up_stride, v.up_row_bytes),
            (v.down_stride, v.down_row_bytes),
        ];
        let roles: [fn(&ExpertWeights) -> &WeightMatrix; 3] = [|e| &e.gate, |e| &e.up, |e| &e.down];
        for ((role, step), parts) in roles.into_iter().zip(steps).zip([2, 2, 1]) {
            let p = spaced_plane(experts.iter().map(role)).expect("a plane");
            assert_eq!((p.stride, p.row_bytes), step);
            assert_eq!(p.stride, parts * p.rows * p.row_bytes);
            for (e, x) in experts.iter().enumerate() {
                let WeightMatrix::Quantized { data, .. } = role(x) else {
                    panic!("quantized");
                };
                let one = data.as_slice();
                assert_eq!(&p.bytes.as_slice()[e * p.stride..][..one.len()], one);
            }
        }
    }
}
