//! The one expert store a streamed GGUF model shares across its layers:
//! which slot memory it lives in, how many slots the budget buys, and
//! the hotness it ranks eviction by.

use std::sync::Arc;

use frink_core::expert_slab::{HostSlotSlab, SlotMemory};
use frink_core::expert_store::{committed_expert_bytes, ExpertHotness, ExpertKey, ExpertStore};
use frink_core::host_memory::available_bytes;
use frink_core::load_mode::LoadMode;

use super::expert_source::{GgufExpertSource, StoredExpertLayout};
use crate::expert_fit::{lock_reserve, StreamingPlan, Weights};
use crate::expert_profile::Keeper;
use crate::routing_counts::RoutingCounts;

/// The decoder's own per-layer activation counters, read by the store's
/// eviction policy. `counts[l]` is layer `l`'s
/// `MoeWeights::activation_counts`, the same `Arc` the decoder bumps at
/// routing time, so the store ranks by exactly what the router chose,
/// recent choices first, and keeps no second tally that could disagree.
pub(crate) struct LayerActivationCounts {
    counts: Vec<Option<Arc<RoutingCounts>>>,
    /// Never read: it writes the model's profile when the store, which
    /// owns this, is dropped.
    _profile: Option<Keeper>,
}

impl LayerActivationCounts {
    pub(crate) fn new(counts: Vec<Option<Arc<RoutingCounts>>>, profile: Option<Keeper>) -> Self {
        LayerActivationCounts {
            counts,
            _profile: profile,
        }
    }
}

impl ExpertHotness for LayerActivationCounts {
    fn selections(&self, key: ExpertKey) -> u64 {
        self.counts
            .get(key.layer as usize)
            .and_then(Option::as_ref)
            .map_or(0, |c| c.recent(key.expert as usize))
    }
}

/// How many `slot_bytes` slots `budget` buys. The budget is a ceiling,
/// so the slab is the largest whole number of slots under it.
pub(crate) fn slots_for_budget(budget: usize, slot_bytes: usize) -> usize {
    budget.checked_div(slot_bytes).unwrap_or(0)
}

/// The slot memory for `slots` slots: one Shared `MTLBuffer` when Metal
/// serves this process (the GPU then reads streamed experts in place,
/// and unified memory holds each one once), host RAM otherwise or if
/// the device refuses the allocation.
fn slot_memory(
    num_layers: usize,
    slots: usize,
    slot_bytes: usize,
) -> Result<Box<dyn SlotMemory>, String> {
    #[cfg(feature = "metal")]
    if frink_core::metal_dense_enabled() {
        match frink_core::expert_slab::MetalSlotSlab::metal(num_layers, slots, slot_bytes) {
            Ok(slab) => return Ok(Box::new(slab)),
            Err(e) => eprintln!(
                "frink: Metal expert slab refused ({e}); using host memory, so Metal \
                 launches will copy streamed experts"
            ),
        }
    }
    Ok(Box::new(HostSlotSlab::host(num_layers, slots, slot_bytes)?))
}

/// Fewer slots where the GPU cannot hold them all.
#[cfg(feature = "metal")]
fn cut_to_gpu(plan: &mut StreamingPlan) {
    let limits = (
        frink_metal::expert_slab::largest_slab_bytes(),
        frink_metal::gpu::probe_recommended_working_set_bytes(),
    );
    if let (Some(largest), Some(working_set)) = limits {
        let limit = plan.gpu_cache_limit(largest, working_set);
        let most = slots_for_budget(limit as usize, plan.slot_bytes);
        plan.cut_for_gpu = most < plan.slots;
        plan.slots = plan.slots.min(most);
    }
}

/// Builds the store: slot mode sized from `budget`, ranked by `hotness`,
/// reading misses on `readers` threads (`FRINK_EXPERT_READERS`).
///
/// One slot size for every layer, the largest expert's, so any expert
/// fits any slot; a mixed-quant checkpoint wastes the difference on its
/// smaller layers rather than splitting the pool. A budget smaller than
/// one slot keeps heap mode, whose every acquire is then an uncached
/// pass-through: correct, and as slow as asking for no cache deserves.
///
/// Says what the store came to ([`StreamingPlan::notice`]), and has its
/// slots locked in RAM as far as the machine can spare it, unless the
/// load mode is one without a lock.
pub(crate) fn build_expert_store(
    source: GgufExpertSource,
    layouts: &[&[StoredExpertLayout]],
    num_layers: usize,
    budget: usize,
    hotness: LayerActivationCounts,
    readers: usize,
    weights: Weights,
) -> ExpertStore<GgufExpertSource> {
    let slot_bytes = layouts
        .iter()
        .flat_map(|l| l.iter())
        .map(StoredExpertLayout::total_bytes)
        .max()
        .unwrap_or(0);
    let total: usize = layouts.iter().map(|l| l.len()).sum();
    // A budget above the expert total buys no more than one slot each.
    let slots = slots_for_budget(budget, slot_bytes).min(total);
    let hotness: Arc<dyn ExpertHotness> = Arc::new(hotness);
    let mut plan = StreamingPlan {
        weights,
        streamed: layouts
            .iter()
            .flat_map(|l| l.iter())
            .map(|e| e.total_bytes() as u64)
            .sum(),
        experts: total,
        slots,
        slot_bytes,
        memory: "host",
        locked: None,
        cut_for_gpu: false,
    };
    #[cfg(feature = "metal")]
    if frink_core::metal_dense_enabled() {
        cut_to_gpu(&mut plan);
    }
    let slots = plan.slots;
    if slots == 0 {
        eprintln!("frink: {}", plan.notice());
        return ExpertStore::new(source, budget)
            .with_hotness(hotness)
            .with_readers(readers);
    }
    match slot_memory(num_layers, slots, slot_bytes) {
        Ok(memory) => {
            plan.memory = memory.kind();
            let reserve = lock_reserve(weights.total);
            if LoadMode::from_env().is_ok_and(LoadMode::locks_expert_slots) {
                let committed = committed_expert_bytes();
                plan.locked = Some(plan.lockable(available_bytes(), committed, reserve));
            }
            eprintln!("frink: {}", plan.notice());
            let store = ExpertStore::with_slots(source, memory)
                .with_hotness(hotness)
                .with_readers(readers);
            // Asked again before each piece: other programs start too.
            store.lock_in_ram(plan.locked.unwrap_or(0), move || {
                available_bytes().is_some_and(|free| free >= reserve)
            });
            store
        }
        Err(e) => {
            eprintln!("frink: expert slot pool unavailable ({e}); using per-expert buffers");
            ExpertStore::new(source, budget)
                .with_hotness(hotness)
                .with_readers(readers)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_budget_buys_whole_slots_and_never_more() {
        assert_eq!(slots_for_budget(1000, 300), 3);
        assert_eq!(slots_for_budget(299, 300), 0);
        assert_eq!(slots_for_budget(1000, 0), 0);
    }

    /// The store must read the decoder's counters, not a copy taken at
    /// load: a selection recorded after the store was built has to move
    /// its ranking, or hotness would be frozen at zero.
    #[test]
    fn hotness_reads_the_live_counters_it_was_given() {
        let layer1 = Arc::new(RoutingCounts::new(4, 1));
        let h = LayerActivationCounts::new(vec![None, Some(Arc::clone(&layer1))], None);
        let k = ExpertKey {
            layer: 1,
            expert: 2,
        };
        assert_eq!(h.selections(k), 0);
        layer1.record(&[2, 2, 2]);
        assert_eq!(h.selections(k), layer1.recent(2));
        assert!(h.selections(k) > 0);
        assert_eq!(
            h.selections(ExpertKey {
                layer: 0,
                expert: 0
            }),
            0
        );
        assert_eq!(
            h.selections(ExpertKey {
                layer: 9,
                expert: 0
            }),
            0
        );
    }
}
