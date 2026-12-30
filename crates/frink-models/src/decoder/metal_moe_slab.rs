//! Streamed MoE layers on the packed Metal kernels (#406, step 2 of
//! `docs/plans/out-of-core-moe.md`).
//!
//! A streamed layer (`ExpertBacking::Stored`) keeps its experts in the
//! expert store's slot slab: on Metal one Shared `MTLBuffer`
//! (`frink_metal::expert_slab`), slot `s` at `s * slot_bytes`, each slot
//! one expert's gate, up and down bytes back to back. The packed MoE
//! kernels read expert `id` at `plane + id * stride`. So the slab IS a
//! packed plane: gate at `slab + gate_offset`, up at `slab + up_offset`,
//! down at `slab + down_offset`, stride the slot size, and the id a
//! kernel needs is the SLOT the store put the expert in. One kernel path
//! per launch, parameterised by where the plane is
//! ([`Decoder::with_packed_plane`]): the checkpoint's expert tensor for a
//! resident layer, the slab for a streamed one.
//!
//! # Pinning covers the launch
//!
//! A kernel may only read slots pinned for as long as it runs. Each
//! launch pins first (`ExpertStore::acquire_many_with`), holds the pins
//! until it has completed, and reads the slab as one plane
//! (`ExpertStore::slab`). Per launch:
//!
//! - **Decode** (host-routed phase 2): the host routes, the top-k is
//!   pinned under the store's RANKED admission, and if every pin landed
//!   in a slot the experts run through `mul_mv_id` over the slab. A miss
//!   the policy refused is served from a heap copy no plane can reach,
//!   so that token's layer runs one matvec launch per expert instead,
//!   over the same leases. Decode keeps the ranked policy because what
//!   it protects (hot experts staying resident) is worth more than the
//!   faster kernel.
//! - **Host-routed prefill**: the batch is cut into consecutive token
//!   chunks whose distinct experts fit the slab ([`chunk_by_distinct`]),
//!   each pinned under REQUIRED admission and launched on its own. A
//!   single token routing more distinct experts than the slab holds
//!   cannot be chunked, and the layer falls back to the host.
//! - **Fused prefill stack**: the router runs inside the command buffer,
//!   so the experts a layer reads are unknown until it completes; every
//!   expert of every streamed layer in the run is pinned, and the run is
//!   cut short where the slab cannot hold one more whole layer. The GPU
//!   top-k's ids are rewritten to slots on the device
//!   (`frink_metal::moe_slot_map`).
//!
//! The GPU-routed DECODE launches (the whole-model stack and the fused
//! layer) never take a streamed layer: pinning before routing would
//! mean pinning every expert of every layer for every token, which is
//! the resident model.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Mutex;

use frink_core::expert_store::{Admission, ExpertLease, SlabView};
use frink_metal::gpu::{MoePackedQ4, PlaneBytes};

use super::{Decoder, ExpertBacking, LayerWeights, MoeWeights};
use crate::loader::{StoredExpertLayout, StoredMatrixSpec};

/// Which Metal launches served one decoder's streamed layers. A test
/// reads it to prove a path was TAKEN: the right answer alone does not
/// say whether the host computed it. Kept per expert store (one per
/// decoder) rather than per process, so tests running side by side do
/// not count each other's launches, and rather than per thread, because
/// the Metal decode does not run on its caller's thread.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StreamedMetalReceipts {
    /// Decode layers whose experts ran through `mul_mv_id` over the slab.
    pub decode_packed_layers: u64,
    /// Decode layers whose experts ran one matvec launch each, because a
    /// pin was served outside the slab.
    pub decode_per_expert_layers: u64,
    /// Host-routed prefill launches over the slab (one per chunk).
    pub prefill_batch_launches: u64,
    /// Host-routed prefill batches that needed more than one launch
    /// because their experts did not fit the slab at once.
    pub prefill_batches_chunked: u64,
    /// Streamed layers run inside the fused prefill stack.
    pub prefill_stack_layers: u64,
    /// Streamed layers the host-routed prefill sent back to the host.
    pub prefill_declined_layers: u64,
}

type Store = frink_core::expert_store::ExpertStore<crate::loader::GgufExpertSource>;

/// Receipts by store address. An address a dropped store frees and a
/// new one reuses inherits its counts, which a reader taking deltas
/// across its own run does not see.
static RECEIPTS: Mutex<Option<HashMap<usize, StreamedMetalReceipts>>> = Mutex::new(None);

fn store_key(store: &Store) -> usize {
    store as *const Store as usize
}

fn bump(store: &Store, count: impl FnOnce(&mut StreamedMetalReceipts)) {
    let mut map = RECEIPTS.lock().unwrap_or_else(|p| p.into_inner());
    count(
        map.get_or_insert_with(HashMap::new)
            .entry(store_key(store))
            .or_default(),
    );
}

impl Decoder {
    /// This decoder's [`StreamedMetalReceipts`]: all zero for a model
    /// with no expert store.
    pub fn streamed_metal_receipts(&self) -> StreamedMetalReceipts {
        let Some(store) = self.expert_store() else {
            return StreamedMetalReceipts::default();
        };
        let map = RECEIPTS.lock().unwrap_or_else(|p| p.into_inner());
        map.as_ref()
            .and_then(|m| m.get(&store_key(store)).copied())
            .unwrap_or_default()
    }
}

/// One streamed layer's pins for a fused stack launch and its
/// expert-to-slot map.
pub(super) type LayerPins = (SlabPins, Vec<u32>);

/// Pins held for one launch, and the slot each pinned expert sits in.
pub(super) struct SlabPins {
    /// Never read: holding them is the point.
    _leases: Vec<ExpertLease>,
    eids: Vec<usize>,
    slots: Vec<u32>,
}

impl SlabPins {
    /// The slot of `eid`, which must be one of the pinned experts.
    fn slot_of(&self, eid: usize) -> u32 {
        let at = self
            .eids
            .iter()
            .position(|&e| e == eid)
            .expect("a routed expert was pinned before its launch");
        self.slots[at]
    }

    /// `out[e]` is expert `e`'s slot, for a pin of a whole layer.
    fn slot_map(&self, n_experts: usize) -> Vec<u32> {
        (0..n_experts).map(|e| self.slot_of(e)).collect()
    }
}

impl MoeWeights {
    /// The one layout every expert of a stored layer has, or `None`
    /// (resident, a layer with weight scales, since the ids a slab's
    /// kernels see are slots and a scale is an expert's, or a layer whose experts differ, which no GGUF
    /// writes: an expert tensor is one shape and kind).
    fn slab_layout(&self) -> Option<&StoredExpertLayout> {
        let ExpertBacking::Stored { layouts, .. } = &self.experts else {
            return None;
        };
        let first = layouts.first()?;
        let same = |a: &StoredMatrixSpec, b: &StoredMatrixSpec| {
            (a.offset, a.len, a.rows, a.cols, a.kind) == (b.offset, b.len, b.rows, b.cols, b.kind)
                && a.scale.is_none()
        };
        layouts
            .iter()
            .all(|l| {
                same(&l.gate, &first.gate) && same(&l.up, &first.up) && same(&l.down, &first.down)
            })
            .then_some(first)
    }

    /// A streamed layer's slab as one plane, the ids its kernels take being
    /// slots. `None` where the slab is not one a kernel can index.
    pub(crate) fn slab_plane(&self) -> Option<MoePackedQ4<'_>> {
        let ExpertBacking::Stored { store, .. } = &self.experts else {
            return None;
        };
        self.plane_over(&store.slab()?)
    }

    /// [`Self::slab_plane`] over other slots of the same layout.
    pub(crate) fn plane_over<'a>(&self, slots: &SlabView<'a>) -> Option<MoePackedQ4<'a>> {
        slab_planes_id(slots, self.slab_layout()?)
    }

    /// Pins `eids` (distinct) for a launch over the slab, or `None` when
    /// any of them is not in a slot of a Metal slab after the acquire.
    /// A read failure also declines: the host path reads the same bytes
    /// and reports it.
    fn pin_in_slab(&self, eids: &[usize], admission: Admission) -> Option<SlabPins> {
        let ExpertBacking::Stored { store, .. } = &self.experts else {
            return None;
        };
        if store.slot_memory_kind() != Some("metal") {
            return None;
        }
        let leases = self.stored_leases(eids, admission).ok()?;
        let slots = leases
            .iter()
            .map(ExpertLease::slot)
            .collect::<Option<Vec<u32>>>()?;
        Some(SlabPins {
            _leases: leases,
            eids: eids.to_vec(),
            slots,
        })
    }
}

/// The packed planes of a streamed layer over its store's slab, any
/// kind with a simdgroup GEMM. `None` for a host slab (the weight cache
/// would copy it rather than alias it, and a copy cannot see a slot
/// rewritten after it was taken), for a layout the kernels cannot index,
/// or for a matrix offset Metal cannot bind at.
pub(super) fn slab_planes<'a>(
    view: &SlabView<'a>,
    layout: &StoredExpertLayout,
) -> Option<MoePackedQ4<'a>> {
    if view.kind != "metal" {
        return None;
    }
    let (g, u, d) = (&layout.gate, &layout.up, &layout.down);
    let (ffn, hidden) = (g.rows, d.rows);
    let shapes = u.rows == ffn && g.cols == hidden && u.cols == hidden && d.cols == ffn;
    let row =
        |m: &StoredMatrixSpec| (m.rows > 0 && m.len.is_multiple_of(m.rows)).then(|| m.len / m.rows);
    // A plane is bound at its matrix's offset inside the slab. 16 bytes
    // covers every type a packed kernel reads through its pointer.
    let aligned = [g, u, d].iter().all(|m| m.offset % 16 == 0);
    if !shapes || !aligned || layout.total_bytes() > view.slot_bytes {
        return None;
    }
    let plane = |m: &StoredMatrixSpec| {
        let (start, len) = view.from(m.offset)?;
        Some(PlaneBytes::in_slab(start, len))
    };
    Some(MoePackedQ4 {
        gate: plane(g)?,
        up: plane(u)?,
        down: plane(d)?,
        gate_stride: view.slot_bytes,
        up_stride: view.slot_bytes,
        down_stride: view.slot_bytes,
        n_experts: view.slots(),
        ffn_rows: ffn,
        hidden_rows: hidden,
        gate_row_bytes: row(g)?,
        up_row_bytes: row(u)?,
        down_row_bytes: row(d)?,
        gate_kind: crate::loader::metal_packed_kind(g.kind)?,
        up_kind: crate::loader::metal_packed_kind(u.kind)?,
        down_kind: crate::loader::metal_packed_kind(d.kind)?,
        // `MoeWeights::slab_layout` answers for no scaled expert.
        scales: Default::default(),
    })
}

/// [`slab_planes`], only when every plane has a `mul_mv_id` kernel: the
/// fence the host-routed launches take, as `Decoder::moe_packed_id` is
/// for a resident layer.
fn slab_planes_id<'a>(view: &SlabView<'a>, layout: &StoredExpertLayout) -> Option<MoePackedQ4<'a>> {
    slab_planes(view, layout).filter(|p| {
        frink_metal::gpu::moe_packed_mul_mv_id_supported(p.gate_kind, p.up_kind, p.down_kind)
    })
}

/// Consecutive token ranges of `ids` (`top_k` a token) whose distinct
/// experts number at most `capacity` each, covering every token in
/// order. `None` when one token alone routes more distinct experts than
/// `capacity`: no chunking can pin it.
pub(super) fn chunk_by_distinct(
    ids: &[i32],
    top_k: usize,
    capacity: usize,
) -> Option<Vec<Range<usize>>> {
    if top_k == 0 {
        return None;
    }
    let n_tokens = ids.len() / top_k;
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut seen: Vec<i32> = Vec::with_capacity(capacity);
    for t in 0..n_tokens {
        let row = &ids[t * top_k..(t + 1) * top_k];
        let fresh = |seen: &[i32]| {
            let mut add: Vec<i32> = Vec::new();
            for &e in row {
                if !seen.contains(&e) && !add.contains(&e) {
                    add.push(e);
                }
            }
            add
        };
        let add = fresh(&seen);
        if seen.len() + add.len() > capacity {
            if t == start {
                return None;
            }
            out.push(start..t);
            start = t;
            seen.clear();
            let add = fresh(&seen);
            if add.len() > capacity {
                return None;
            }
            seen.extend(add);
        } else {
            seen.extend(add);
        }
    }
    if start < n_tokens {
        out.push(start..n_tokens);
    }
    Some(out)
}

/// Distinct ids of `ids`, first-seen order.
pub(crate) fn distinct(ids: &[i32]) -> Vec<usize> {
    let mut out: Vec<usize> = Vec::new();
    for &e in ids {
        let e = e as usize;
        if !out.contains(&e) {
            out.push(e);
        }
    }
    out
}

/// What a fused-prefill-stack layer reads its streamed experts through:
/// the slab and where in it each expert of the layer is pinned.
pub(super) struct StackSlab<'a> {
    pub(super) view: &'a SlabView<'a>,
    pub(super) slot_of: &'a [u32],
}

impl Decoder {
    /// Phase 2 of the host-routed decode for a streamed layer: the
    /// top-k pinned once, then `mul_mv_id` over the slab when every pin
    /// is a slot, one matvec launch per expert over the same leases
    /// otherwise. `None` (the host runs the FFN) when no launch serves.
    pub(super) fn try_metal_moe_experts_streamed(
        step: &mut frink_metal::attn::MoeDecodeStep,
        layer: &LayerWeights,
        decision: &frink_moe::RoutingDecision,
    ) -> Option<()> {
        let ExpertBacking::Stored { store, .. } = &layer.moe.experts else {
            return None;
        };
        let eids = &decision.expert_ids;
        let leases = layer.moe.stored_leases(eids, Admission::Ranked).ok()?;
        let slots: Option<Vec<u32>> = leases.iter().map(ExpertLease::slot).collect();
        if let (Some(slots), Some(layout), Some("metal")) =
            (slots, layer.moe.slab_layout(), store.slot_memory_kind())
        {
            let ran = store.slab().and_then(|view| {
                let planes = slab_planes_id(&view, layout)?;
                frink_metal::attn::launch_moe_decode_experts_id(
                    step,
                    &planes,
                    &slots,
                    &decision.weights,
                )
                .map_err(|e| eprintln!("frink: Metal streamed MoE experts failed: {e}"))
                .ok()
            });
            if ran.is_some() {
                bump(store, |r| r.decode_packed_layers += 1);
                return Some(());
            }
        }
        let held = layer.moe.materialize_leases(eids, &leases);
        let launches = Self::expert_launches(held.iter(), &decision.weights)?;
        match frink_metal::attn::launch_moe_decode_experts(step, &launches) {
            Ok(()) => {
                bump(store, |r| r.decode_per_expert_layers += 1);
                Some(())
            }
            Err(e) => {
                eprintln!("frink: Metal MoE experts failed, falling back: {e}");
                None
            }
        }
    }

    /// The host-routed prefill launch, `ids` and `route` being the
    /// router's `[T, top_k]` choice: one launch over the resident
    /// planes, or for a streamed layer one launch per chunk of tokens
    /// whose experts the slab holds at once. `None` when no launch
    /// serves (the host runs the layer).
    pub(super) fn with_packed_plane(
        layer: &LayerWeights,
        normed2_batch: &[f32],
        batch_size: usize,
        ids: &[i32],
        route: &[f32],
        top_k: usize,
    ) -> Option<Vec<f32>> {
        // The batch and the layer, not the chunk and the slab: every
        // launch of a streamed layer runs the resident one's kernels.
        let op = frink_metal::few_row::IdOp {
            tokens: batch_size,
            experts: layer.moe.n_experts(),
        };
        let launch = |packed: &MoePackedQ4<'_>, x: &[f32], n: usize, ids: &[i32], route: &[f32]| {
            frink_metal::gpu::launch_moe_prefill_q4_0(x, n, packed, ids, route, top_k, op)
                .map_err(|e| eprintln!("frink: Metal MoE prefill failed, CPU fallback: {e}"))
                .ok()
        };
        let store = match &layer.moe.experts {
            ExpertBacking::Resident(_) => {
                let packed = Self::moe_packed_id(&layer.moe)?;
                return launch(&packed, normed2_batch, batch_size, ids, route);
            }
            ExpertBacking::Stored { store, .. } => store,
        };
        let declined = || {
            bump(store, |r| r.prefill_declined_layers += 1);
            None
        };
        let (Some(layout), Some(capacity)) = (layer.moe.slab_layout(), store.slot_count()) else {
            return declined();
        };
        let hidden = normed2_batch.len() / batch_size;
        // A token whose own top-k exceeds the slab cannot be pinned by
        // any chunking: the layer goes to the host, which reads what the
        // slab cannot hold as pass-throughs.
        let Some(chunks) = chunk_by_distinct(ids, top_k, capacity) else {
            return declined();
        };
        let mut out = Vec::with_capacity(batch_size * hidden);
        for r in &chunks {
            let k = r.start * top_k..r.end * top_k;
            let pins = match layer
                .moe
                .pin_in_slab(&distinct(&ids[k.clone()]), Admission::Required)
            {
                Some(p) => p,
                None => return declined(),
            };
            let slot_ids: Vec<i32> = ids[k.clone()]
                .iter()
                .map(|&e| pins.slot_of(e as usize) as i32)
                .collect();
            let x = &normed2_batch[r.start * hidden..r.end * hidden];
            let rows = store.slab().and_then(|view| {
                let planes = slab_planes_id(&view, layout)?;
                launch(&planes, x, r.len(), &slot_ids, &route[k.clone()])
            });
            match rows {
                Some(rows) => out.extend_from_slice(&rows),
                None => return declined(),
            }
            bump(store, |r| r.prefill_batch_launches += 1);
        }
        if chunks.len() > 1 {
            bump(store, |r| r.prefill_batches_chunked += 1);
        }
        Some(out)
    }

    /// Pins every expert of every streamed layer in the prefill-stack run
    /// `start..start + run_len`, `out[i]` for layer `start + i` (`None`
    /// for a resident layer). `None` when a streamed layer cannot be
    /// pinned whole in the slab: the stack then does not launch.
    pub(super) fn pin_stack_run(
        &self,
        start: usize,
        run_len: usize,
    ) -> Option<Vec<Option<LayerPins>>> {
        let mut out = Vec::with_capacity(run_len);
        for layer in &self.layers[start..start + run_len] {
            let moe = &layer.moe;
            out.push(match &moe.experts {
                ExpertBacking::Resident(_) => None,
                ExpertBacking::Stored { .. } => {
                    let all: Vec<usize> = (0..moe.n_experts()).collect();
                    let pins = moe.pin_in_slab(&all, Admission::Required)?;
                    let map = pins.slot_map(all.len());
                    Some((pins, map))
                }
            });
        }
        Some(out)
    }

    /// The streamed layers a stack run of `run_len` from `start` holds
    /// pinned at once, counted against the slab: the longest prefix of
    /// the run whose streamed layers' experts all fit. Resident layers
    /// cost nothing.
    pub(super) fn stack_run_fitting_slab(&self, start: usize, run_len: usize) -> usize {
        let Some(capacity) = self.expert_store().and_then(|s| s.slot_count()) else {
            return run_len;
        };
        let mut pinned = 0usize;
        for (i, layer) in self.layers[start..start + run_len].iter().enumerate() {
            if let ExpertBacking::Stored { .. } = &layer.moe.experts {
                pinned += layer.moe.n_experts();
                if pinned > capacity {
                    return i;
                }
            }
        }
        run_len
    }

    /// Whether the fused prefill stack could serve streamed layer `l`
    /// once pinned: the stack's own eligibility, asked with the real slab
    /// and a placeholder map (every expert in slot 0), so the answer is
    /// the one [`Self::metal_prefill_moe`] gives at launch.
    pub(super) fn stack_can_stream(&self, l: usize, layer: &LayerWeights) -> bool {
        let Some(store) = self.expert_store() else {
            return false;
        };
        let placeholder = vec![0u32; layer.moe.n_experts()];
        store.slab().is_some_and(|view| {
            let slab = StackSlab {
                view: &view,
                slot_of: &placeholder,
            };
            self.metal_prefill_moe(l, layer, &self.config, self.lora_attached(), Some(&slab))
                .is_some()
        })
    }

    /// Counts the streamed layers a fused prefill stack just ran.
    pub(super) fn note_stack_streamed(&self, pins: &[Option<LayerPins>]) {
        if let Some(store) = self.expert_store() {
            let n = pins.iter().flatten().count() as u64;
            bump(store, |r| r.prefill_stack_layers += n);
        }
    }

    /// The slab planes and map of a streamed layer for the stack.
    pub(super) fn stack_planes<'a>(
        layer: &LayerWeights,
        slab: &StackSlab<'a>,
    ) -> Option<(MoePackedQ4<'a>, &'a [u32])> {
        let layout = layer.moe.slab_layout()?;
        Some((slab_planes(slab.view, layout)?, slab.slot_of))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Chunks cover every token once, in order, and never hold more
    /// distinct experts than the slab: a chunk over capacity would pin
    /// more than fits, and the overflow would pass through outside the
    /// plane. A token that alone exceeds it cannot be chunked at all.
    ///
    /// Sabotage: change `>` to `>=` in the capacity check and the exact
    /// split asserted below goes red.
    #[test]
    fn chunks_hold_at_most_the_slab_and_cover_every_token_in_order() {
        // top-2, five tokens.
        let ids = [0, 1, 1, 2, 3, 4, 3, 0, 5, 6];
        let chunks = chunk_by_distinct(&ids, 2, 3).unwrap();
        assert_eq!(chunks, vec![0..2, 2..4, 4..5]);
        for r in &chunks {
            assert!(distinct(&ids[r.start * 2..r.end * 2]).len() <= 3, "{r:?}");
        }
        assert_eq!(chunk_by_distinct(&ids, 2, 8).unwrap(), vec![0..5]);
        assert!(
            chunk_by_distinct(&ids, 2, 1).is_none(),
            "a top-2 never fits one slot"
        );
        assert!(chunk_by_distinct(&[], 2, 4).unwrap().is_empty());
    }
}
