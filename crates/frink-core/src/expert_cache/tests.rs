use super::*;

fn cache() -> ExpertCache {
    ExpertCache::new(4, 8, 16)
}

#[test]
fn a_cold_miss_is_fetched_and_becomes_resident() {
    let mut cache = cache();
    let plan = cache.ensure(0, &[3, 5]);
    assert_eq!(plan.missing, 2);
    assert_eq!(plan.fetched, 2);
    assert_eq!(plan.copy.src_rows, vec![3, 5], "layer-local rows");
    assert_eq!(plan.slots.len(), 2);
    assert!(plan.slots.iter().all(Option::is_some));

    // The second visit is free.
    let again = cache.ensure(0, &[3, 5]);
    assert_eq!(again.missing, 0);
    assert!(again.copy.is_empty());
    assert_eq!(again.slots, plan.slots);
}

/// Layers share one pool, so the same expert *index* in two layers
/// is two different residents.
#[test]
fn layers_share_one_pool_through_a_flat_id_space() {
    let mut cache = cache();
    cache.ensure(0, &[3]);
    let plan = cache.ensure(1, &[3]);
    assert_eq!(plan.missing, 1, "layer 1's expert 3 is a different expert");
    assert_ne!(cache.slot_of(0, 3), cache.slot_of(1, 3));
    assert_eq!(cache.resident_slots(), 2);
}

#[test]
fn duplicate_routes_collapse_into_one_copy_and_one_slot() {
    let mut cache = cache();
    let plan = cache.ensure(0, &[7, 7, 7, 2]);
    assert_eq!(plan.active, 2);
    assert_eq!(plan.copy.len(), 2, "one copy per distinct expert");
    assert_eq!(plan.slots[0], plan.slots[1]);
    assert_eq!(plan.slots[1], plan.slots[2]);
    assert_ne!(plan.slots[0], plan.slots[3]);
}

/// The rule that keeps a step from sabotaging itself: an expert
/// this step just hit cannot be the victim of this step's misses.
#[test]
fn a_step_never_evicts_an_expert_it_is_about_to_read() {
    // Two layers competing for exactly one layer's worth of slots.
    let mut cache = ExpertCache::new(2, 4, 4);
    cache.ensure(0, &[0, 1, 2, 3]);
    cache.ensure(1, &[0]);
    let held = cache.slot_of(1, 0).unwrap();

    // A route to a resident expert plus a miss: the miss must take
    // some *other* slot.
    let plan = cache.ensure(1, &[0, 1]);
    assert_eq!(plan.missing, 1);
    assert_eq!(cache.slot_of(1, 0), Some(held), "the hit kept its slot");
    assert_ne!(plan.copy.dst_slots[0], held);
    assert_eq!(plan.slots[0], Some(held));
}

#[test]
fn eviction_takes_the_least_recently_used_slot() {
    let mut cache = ExpertCache::new(2, 4, 4);
    for expert in 0..4u32 {
        cache.ensure(0, &[expert]); // one step each, ascending usage
    }
    cache.ensure(0, &[0]); // refresh 0, making 1 the oldest
    let oldest = cache.slot_of(0, 1).unwrap();

    let plan = cache.ensure(1, &[0]);
    assert_eq!(plan.copy.dst_slots, vec![oldest]);
    assert_eq!(cache.slot_of(0, 1), None, "the oldest went");
    assert!(cache.slot_of(0, 0).is_some(), "the refreshed one stayed");
}

/// A large cold batch must give every distinct expert its own slot
/// -- no two routes may share one.
#[test]
fn a_large_cold_batch_assigns_unique_slots() {
    let mut cache = ExpertCache::new(4, 64, 256);
    let ids: Vec<u32> = (0..64).collect();
    let plan = cache.ensure(2, &ids);
    assert_eq!(plan.missing, 64);
    assert_eq!(plan.copy.len(), 64);

    let mut slots: Vec<u32> = plan.slots.iter().map(|s| s.unwrap()).collect();
    slots.sort_unstable();
    slots.dedup();
    assert_eq!(slots.len(), 64, "no slot serves two experts");
    assert_eq!(
        plan.copy.src_rows, ids,
        "misses are ranked by ascending expert id"
    );
}

/// Every routed expert is assigned exactly once, to exactly one
/// device -- the invariant that makes adding the GPU and CPU
/// partial results correct.
#[test]
fn the_hybrid_split_assigns_every_route_to_exactly_one_device() {
    let mut cache = ExpertCache::new(1, 32, 40);
    let policy = QStarPolicy::from_fraction(0.415);
    let routes: Vec<u32> = (0..8).collect();

    let plan = cache.ensure_hybrid(0, &routes, &policy);
    assert_eq!(plan.missing, 8);
    assert_eq!(plan.fetched, 3, "0.415 * 8 = 3.32 -> 3");
    assert_eq!(plan.copy.len(), 3);
    let on_gpu = plan.slots.iter().filter(|s| s.is_some()).count();
    assert_eq!(on_gpu, 3);
    assert_eq!(plan.slots.iter().filter(|s| s.is_none()).count(), 5);
}

/// A hot expert that keeps losing the cap must eventually win one,
/// or it is computed on the CPU forever while the cache holds cold
/// experts.
#[test]
fn a_recurring_miss_climbs_the_fetch_order() {
    let mut cache = ExpertCache::new(1, 16, 16);
    let policy = QStarPolicy::fixed_cap(1);
    // Expert 9 is routed every step alongside a rotating cast.
    for round in 0..6u32 {
        cache.ensure_hybrid(0, &[9, round], &policy);
    }
    assert!(
        cache.slot_of(0, 9).is_some(),
        "the expert routed every step became resident"
    );
}

#[test]
fn the_fixed_cap_is_the_unbenchmarked_default() {
    let mut cache = ExpertCache::new(1, 32, 40);
    let plan = cache.ensure_hybrid(0, &[0, 1, 2, 3, 4, 5, 6, 7], &QStarPolicy::fixed_cap(1));
    assert_eq!(plan.missing, 8);
    assert_eq!(plan.fetched, 1);
    assert_eq!(plan.copy.len(), 1);
}

/// A prefill copies a whole layer and lays it out so that position
/// equals expert id -- and must not leave another layer thinking it
/// still owns one of those slots.
#[test]
fn materializing_a_layer_reclaims_other_layers_slots_cleanly() {
    let mut cache = ExpertCache::new(2, 4, 4);
    cache.ensure(0, &[0, 1, 2, 3]);
    assert_eq!(cache.resident_slots(), 4);

    let copy = cache.materialize_layer(1);
    assert_eq!(copy.dst_slots, vec![0, 1, 2, 3]);
    assert_eq!(copy.src_rows, vec![0, 1, 2, 3], "position == expert id");
    for expert in 0..4u32 {
        assert_eq!(cache.slot_of(1, expert), Some(expert));
        assert_eq!(
            cache.slot_of(0, expert),
            None,
            "layer 0 must not hit on layer 1's bytes"
        );
    }

    // And a later decode on layer 0 misses and reloads, rather than
    // reading whatever is in the slot.
    let plan = cache.ensure(0, &[3]);
    assert_eq!(plan.missing, 1);
}

#[test]
fn a_second_materialize_of_the_same_layer_is_idempotent() {
    let mut cache = ExpertCache::new(2, 4, 6);
    cache.materialize_layer(1);
    cache.materialize_layer(1);
    for expert in 0..4u32 {
        assert_eq!(cache.slot_of(1, expert), Some(expert));
    }
    assert_eq!(cache.resident_slots(), 4);
}

#[test]
fn stats_answer_whether_the_cache_is_big_enough() {
    let mut cache = ExpertCache::new(1, 2, 2);
    cache.ensure(0, &[0, 1]); // 2 misses
    cache.ensure(0, &[0, 1]); // 2 hits
    let stats = cache.stats();
    assert_eq!(stats.calls, 2);
    assert_eq!(stats.active, 4);
    assert_eq!(stats.missing, 2);
    assert_eq!(stats.miss_rate(), 0.5);
    assert_eq!(stats.fetch_rate(), 1.0);
    assert_eq!(stats.active_per_call(), 2.0);
}

#[test]
fn a_rebuild_that_cannot_hold_a_layer_changes_nothing() {
    let mut cache = ExpertCache::new(2, 8, 16);
    cache.ensure(0, &[1]);
    let err = cache.rebuild(4).unwrap_err();
    assert_eq!(err.minimum, 8);
    assert_eq!(cache.cache_size(), 16, "still serving from the old cache");
    assert!(cache.slot_of(0, 1).is_some());

    cache.rebuild(8).expect("one layer fits");
    assert_eq!(cache.cache_size(), 8);
    assert_eq!(
        cache.resident_slots(),
        0,
        "slot ids no longer mean anything"
    );
}

#[test]
#[should_panic(expected = "cannot hold one layer")]
fn a_cache_too_small_for_one_layer_is_rejected_at_construction() {
    ExpertCache::new(2, 8, 4);
}

/// The residency map must stay coherent under sustained pressure:
/// no slot claimed by two experts, no expert claiming a slot that
/// does not point back.
#[test]
fn the_residency_map_stays_bijective_under_pressure() {
    let mut cache = ExpertCache::new(4, 16, 20);
    let policy = QStarPolicy::from_fraction(0.5);
    for step in 0..200u32 {
        let layer = step % 4;
        let routes: Vec<u32> = (0..6).map(|i| (step * 7 + i * 3) % 16).collect();
        let plan = if step % 2 == 0 {
            cache.ensure(layer, &routes)
        } else {
            cache.ensure_hybrid(layer, &routes, &policy)
        };
        assert_eq!(plan.slots.len(), routes.len());

        for slot in 0..cache.cache_size() as u32 {
            if let Some(id) = cache.resident_in(slot) {
                assert_eq!(
                    cache.slot_of(id.layer, id.expert),
                    Some(slot),
                    "slot {slot} and its occupant disagree"
                );
            }
        }
        assert!(cache.resident_slots() <= cache.cache_size());
    }
}

// ---- per-layer stats ----------------------------------------------

/// The rule: the counters keep the layer that produced them.
///
/// This test FAILS if per-layer stats are derived the naive way --
/// by taking the global window and apportioning it across layers.
/// Both caches below end the window with an identical global
/// picture (8 active, 4 missing, a 0.5 miss rate), so any
/// apportioning reports the same 0.5 for every layer of both. The
/// two situations are in fact opposites: the first has one layer
/// thrashing at 1.0 beside one at 0.0 and wants slots moved between
/// layers, the second is uniformly half-missing and wants a bigger
/// pool.
#[test]
fn per_layer_stats_tell_one_thrashing_layer_from_a_uniformly_tight_cache() {
    let mut thrashing = ExpertCache::new(2, 4, 8);
    thrashing.ensure(1, &[0, 1]); // warm layer 1 outside the window
    thrashing.reset_stats();
    thrashing.ensure(0, &[0, 1]); // 2 active, 2 missing
    thrashing.ensure(0, &[2, 3]); // 2 active, 2 missing
    thrashing.ensure(1, &[0, 1]); // 2 active, 0 missing
    thrashing.ensure(1, &[0, 1]); // 2 active, 0 missing

    let mut uniform = ExpertCache::new(2, 4, 8);
    uniform.ensure(0, &[0]);
    uniform.ensure(1, &[0]);
    uniform.reset_stats();
    uniform.ensure(0, &[0, 1]); // hit + miss
    uniform.ensure(0, &[0, 2]); // hit + miss
    uniform.ensure(1, &[0, 1]);
    uniform.ensure(1, &[0, 2]);

    // Indistinguishable globally.
    assert_eq!(thrashing.stats().active, uniform.stats().active);
    assert_eq!(thrashing.stats().missing, uniform.stats().missing);
    assert_eq!(thrashing.stats().miss_rate(), 0.5);
    assert_eq!(uniform.stats().miss_rate(), 0.5);

    // Opposite per layer.
    assert_eq!(thrashing.layer_stats(0).miss_rate(), 1.0);
    assert_eq!(thrashing.layer_stats(1).miss_rate(), 0.0);
    assert_eq!(uniform.layer_stats(0).miss_rate(), 0.5);
    assert_eq!(uniform.layer_stats(1).miss_rate(), 0.5);
}

#[test]
fn per_layer_stats_sum_to_the_global_stats() {
    let mut cache = ExpertCache::new(3, 8, 16);
    let policy = QStarPolicy::from_fraction(0.5);
    for step in 0..30u32 {
        let layer = step % 3;
        let routes: Vec<u32> = (0..4).map(|i| (step * 5 + i * 3) % 8).collect();
        if step % 2 == 0 {
            cache.ensure(layer, &routes);
        } else {
            cache.ensure_hybrid(layer, &routes, &policy);
        }
    }
    let global = cache.stats();
    let summed =
        cache
            .per_layer_stats()
            .iter()
            .fold(ExpertCacheStats::default(), |mut acc, layer| {
                acc.calls += layer.calls;
                acc.active += layer.active;
                acc.missing += layer.missing;
                acc.fetched += layer.fetched;
                acc
            });
    assert_eq!(summed, global);
    assert_eq!(cache.per_layer_stats().len(), 3);
    assert_eq!(cache.layer_stats(1).calls, 10);
}

#[test]
fn resetting_stats_opens_a_new_per_layer_window() {
    let mut cache = ExpertCache::new(2, 4, 8);
    cache.ensure(0, &[0, 1]);
    assert_eq!(cache.layer_stats(0).missing, 2);
    cache.reset_stats();
    assert_eq!(cache.layer_stats(0), ExpertCacheStats::default());
    assert_eq!(cache.stats(), ExpertCacheStats::default());

    // The window is about counters, not residency: the experts are
    // still there, so the new window sees hits.
    cache.ensure(0, &[0, 1]);
    assert_eq!(cache.layer_stats(0).missing, 0);
    assert_eq!(cache.layer_stats(0).active, 2);
    assert_eq!(cache.layer_stats(0).active_per_call(), 2.0);
    assert_eq!(cache.layer_stats(0).missing_per_call(), 0.0);
}

// ---- routing skew --------------------------------------------------

/// The rule: the histogram records what the router asked for, so
/// duplicate routes count as separate mass.
///
/// This test FAILS if the histogram is fed the deduplicated route
/// list `ensure` already computes for its miss accounting. Skew is
/// precisely the difference between "which experts were touched"
/// and "how much traffic each one took"; deduplicating erases the
/// second and reports every busy layer as uniform.
#[test]
fn the_routing_histogram_counts_every_route_not_every_distinct_expert() {
    let mut cache = ExpertCache::new(2, 4, 8);
    cache.set_collect_routing(true);
    cache.ensure(0, &[3, 3, 3, 1]);
    assert_eq!(cache.routing_histogram(0), &[0, 1, 0, 3]);
    assert_eq!(cache.routing_histogram(1), &[0, 0, 0, 0]);
}

/// The rule: `oracle_hit_at_slots` is the top-`C` share of the
/// observed mass, `C = max(1, round(cache_size / num_layers))`.
///
/// This test FAILS if the oracle is derived the naive way, from the
/// working set alone -- `C / working_set`, "how much of what this
/// layer touches fits". Both layers below touch all 8 experts, so
/// that formula reports 0.5 for each. The real answer is 0.96 for
/// the skewed layer and 0.52 for the flat one, and that gap is the
/// whole diagnosis: four slots serve the first layer almost
/// perfectly and cannot help the second at any size.
#[test]
fn oracle_hit_at_slots_separates_a_skewed_layer_from_a_flat_one() {
    let mut cache = ExpertCache::new(2, 8, 8);
    cache.set_collect_routing(true);

    let routes = |counts: [usize; 8]| -> Vec<u32> {
        let mut out = Vec::new();
        for (expert, count) in counts.iter().enumerate() {
            for _ in 0..*count {
                out.push(expert as u32);
            }
        }
        out
    };
    // 96 of 100 routes land on four experts.
    cache.ensure(0, &routes([24, 24, 24, 24, 1, 1, 1, 1]));
    // Near-flat: the best four experts hold 52 of 100.
    cache.ensure(1, &routes([13, 13, 13, 13, 12, 12, 12, 12]));

    let report = cache.routing_skew().expect("routing was observed");
    assert_eq!(report.slots_per_layer, 4.0);
    assert_eq!(report.oracle_slots, 4);
    assert_eq!(report.per_layer.len(), 2);

    let skewed = report.per_layer[0];
    let flat = report.per_layer[1];
    assert_eq!(skewed.routed, 100);
    assert_eq!(flat.routed, 100);
    assert_eq!(
        skewed.working_set, flat.working_set,
        "both layers touch every expert, so the working set cannot tell them apart"
    );
    assert!((skewed.oracle_hit_at_slots - 0.96).abs() < 1e-12);
    assert!((flat.oracle_hit_at_slots - 0.52).abs() < 1e-12);
    assert!(skewed.norm_entropy < flat.norm_entropy);
    assert!(skewed.experts_for_90pct < flat.experts_for_90pct);
}

#[test]
fn routing_skew_reports_the_working_set_coverage_and_entropy_per_layer() {
    let mut cache = ExpertCache::new(2, 8, 8);
    cache.set_collect_routing(true);
    cache.ensure(0, &[0, 1, 2, 3, 4, 5, 6, 7]); // perfectly flat
    cache.ensure(1, &[2, 2, 2, 2]); // one expert, always

    let report = cache.routing_skew().expect("routing was observed");
    let flat = report.per_layer[0];
    assert_eq!(flat.working_set, 8);
    assert_eq!(flat.experts_for_90pct, 8, "7 experts reach 0.875, not 0.9");
    assert!((flat.norm_entropy - 1.0).abs() < 1e-12);
    assert!((flat.oracle_hit_at_slots - 0.5).abs() < 1e-12);

    let single = report.per_layer[1];
    assert_eq!(single.working_set, 1);
    assert_eq!(single.experts_for_90pct, 1);
    assert_eq!(single.norm_entropy, 0.0);
    assert_eq!(single.oracle_hit_at_slots, 1.0);

    assert_eq!(report.working_set_max, 8);
    assert_eq!(report.working_set_mean, 4.5);
    assert_eq!(report.experts_for_90pct, 4.5);
    assert!((report.oracle_hit_at_slots - 0.75).abs() < 1e-12);
    assert!((report.norm_entropy - 0.5).abs() < 1e-12);
}

/// A layer nothing routed to has no row, and an unobserved model
/// has no report -- zeros here would read as "flat routing, no
/// cache will help", which is the opposite of "no data".
#[test]
fn routing_skew_is_absent_until_routing_is_observed() {
    let mut cache = ExpertCache::new(4, 8, 16);
    cache.ensure(0, &[1, 2]);
    assert!(
        cache.routing_skew().is_none(),
        "collection is opt-in, so nothing was recorded"
    );

    cache.set_collect_routing(true);
    cache.ensure(2, &[1, 2]);
    let report = cache.routing_skew().expect("layer 2 was observed");
    assert_eq!(report.per_layer.len(), 1);
    assert_eq!(report.per_layer[0].layer, 2);

    cache.reset_routing();
    assert!(cache.routing_skew().is_none());
}

// ---- prefill double buffers ----------------------------------------

const BIG_BANK: u64 = 512 * 1024;
const SMALL_BANK: u64 = 4 * 1024;

/// Four layers of four experts filling all sixteen slots in layer
/// order, so layer `L` owns slots `[4L, 4L + 4)`. The buffers
/// borrow slots `[0, 8)`, which puts layers 0 and 1 inside the
/// buffer range and layers 2 and 3 above it.
fn cache_with_one_layer_per_quarter() -> ExpertCache {
    let mut cache = ExpertCache::new(4, 4, 16);
    for layer in 0..4u32 {
        cache.ensure(layer, &[0, 1, 2, 3]);
    }
    for layer in 0..4u32 {
        for expert in 0..4u32 {
            assert_eq!(cache.slot_of(layer, expert), Some(layer * 4 + expert));
        }
    }
    cache
}

/// The rule: a row is resident only if its slot is at or above
/// `2 * num_experts`.
///
/// This test FAILS if hits are classified the naive way, `slot >=
/// 0` -- "the residency map has a slot for it, so it is on the
/// device". Layer 1's experts live in slots 4..8, which is exactly
/// the range buffer 1 is about to overwrite; the naive test calls
/// all four hits and emits a gather that reads those slots while
/// the staging copy writes them, so the prefill silently computes
/// on whichever bytes won.
#[test]
fn a_slot_inside_the_prefill_buffers_is_a_miss_however_resident_it_looks() {
    let mut cache = cache_with_one_layer_per_quarter();
    cache.begin_prefill();

    // Layer 1 -> buffer 1, whose slots are 4..8 -- where layer 1's
    // own experts are resident.
    assert_eq!(cache.slot_of(1, 0), Some(4));
    let plan = cache.prefetch_prefill_layer(1, &[BIG_BANK]);
    assert_eq!(plan.buffer_id, 1);
    assert!(
        plan.gather.is_empty(),
        "slots below 2 * num_experts are volatile, not resident"
    );
    assert_eq!(plan.miss_runs, vec![MissRun { start: 0, len: 4 }]);
    assert_eq!(cache.prefill_hit_rows(), 0);
    assert_eq!(cache.prefill_rows(), 4);
}

#[test]
fn a_resident_expert_above_the_buffer_slots_is_gathered_device_side() {
    let mut cache = cache_with_one_layer_per_quarter();
    cache.begin_prefill();

    // Layer 2 lives in slots 8..12, clear of the buffers.
    let plan = cache.prefetch_prefill_layer(2, &[BIG_BANK]);
    assert_eq!(plan.buffer_id, 0);
    assert_eq!(plan.gather.dst_slots, vec![0, 1, 2, 3]);
    assert_eq!(plan.gather.src_slots, vec![8, 9, 10, 11]);
    assert!(plan.miss_runs.is_empty());
    assert!(
        plan.entries.is_empty(),
        "a big bank with no misses ships nothing"
    );
    assert_eq!(cache.prefill_hit_rows(), 4);
    assert_eq!(cache.prefill_rows(), 4);
}

/// The rule: invalidation zeroes `usage` on the buffer's slots as
/// well as clearing the residency map.
///
/// This test FAILS if invalidation is done the naive way -- drop
/// the occupants and leave the LRU clock alone. Slots 0..4 are
/// freshly touched here, so their stale usage outranks layer 2's;
/// the next decode miss then evicts a live resident from slot 8
/// while four empty slots sit unused, and layer 2 pays a fetch it
/// did not have to.
#[test]
fn invalidating_a_prefill_buffer_makes_its_slots_the_first_victims() {
    let mut cache = cache_with_one_layer_per_quarter();
    // Re-touch the low half so the buffer slots are the *newest*
    // in the pool, not the oldest.
    cache.ensure(0, &[0, 1, 2, 3]);
    cache.ensure(1, &[0, 1, 2, 3]);

    cache.begin_prefill();
    cache.prefetch_prefill_layer(0, &[BIG_BANK]); // buffer 0 == slots 0..4
    for expert in 0..4u32 {
        assert_eq!(
            cache.slot_of(0, expert),
            None,
            "the buffer's old occupants lost their residency"
        );
    }

    // A cold decode miss must land in the invalidated buffer.
    let plan = cache.ensure(0, &[0]);
    assert_eq!(plan.missing, 1);
    assert_eq!(plan.copy.dst_slots, vec![0]);
    assert_eq!(
        cache.slot_of(2, 0),
        Some(8),
        "no real resident was evicted while free slots existed"
    );
}

/// The rule: misses coalesce into contiguous expert runs.
///
/// This test FAILS if each missing expert ships as its own entry.
/// Experts 0,1,2 and 5,6 miss here; the run form is two entries of
/// three and two rows, the naive form five single-row entries --
/// five times the descriptors for the same bytes, at a fraction of
/// the achievable rate.
#[test]
fn prefill_misses_ship_as_contiguous_expert_runs() {
    let mut cache = ExpertCache::new(4, 8, 32);
    cache.ensure(0, &[0, 1, 2, 3, 4, 5, 6, 7]); // slots 0..8
    cache.ensure(2, &[0, 1, 2, 3, 4, 5, 6, 7]); // slots 8..16
    cache.ensure(1, &[3, 4, 7]); // slots 16, 17, 18 -- above the buffers
    cache.begin_prefill();

    let plan = cache.prefetch_prefill_layer(1, &[BIG_BANK]);
    assert_eq!(plan.buffer_id, 1);
    assert_eq!(plan.gather.dst_slots, vec![11, 12, 15]);
    assert_eq!(plan.gather.src_slots, vec![16, 17, 18]);
    assert_eq!(
        plan.miss_runs,
        vec![MissRun { start: 0, len: 3 }, MissRun { start: 5, len: 2 }]
    );
    assert_eq!(
        plan.entries,
        vec![
            BankEntry {
                bank: 0,
                dst_slot: 8,
                src_row: 0,
                rows: 3,
                bytes: 3 * BIG_BANK,
                whole_layer: false,
            },
            BankEntry {
                bank: 0,
                dst_slot: 13,
                src_row: 5,
                rows: 2,
                bytes: 2 * BIG_BANK,
                whole_layer: false,
            },
        ]
    );
}

/// The rule: a bank whose per-expert row is under
/// `SMALL_BANK_FEAT_BYTES` ships its whole layer as one entry, even
/// with zero misses.
///
/// This test FAILS if entries are emitted the naive way, only for
/// experts that actually missed. Every row of layer 1 is resident
/// here, so the naive plan ships nothing at all -- but the gather
/// deliberately skips small banks, so their rows would never arrive
/// and the layer would compute on stale buffer bytes. The
/// whole-layer entry is also what keeps a tiny bank from dropping a
/// sub-256 KiB entry into a batch and turning the whole transfer
/// synchronous.
#[test]
fn a_small_bank_ships_its_whole_layer_even_with_no_misses() {
    let mut cache = ExpertCache::new(4, 8, 32);
    cache.ensure(0, &[0, 1, 2, 3, 4, 5, 6, 7]); // slots 0..8
    cache.ensure(2, &[0, 1, 2, 3, 4, 5, 6, 7]); // slots 8..16
    cache.ensure(1, &[0, 1, 2, 3, 4, 5, 6, 7]); // slots 16..24
    cache.begin_prefill();

    let plan = cache.prefetch_prefill_layer(1, &[BIG_BANK, SMALL_BANK]);
    assert_eq!(plan.gather.len(), 8, "every row is resident");
    assert!(plan.miss_runs.is_empty());
    assert_eq!(plan.gather_banks, vec![0], "the small bank is not gathered");
    assert_eq!(
        plan.entries,
        vec![BankEntry {
            bank: 1,
            dst_slot: 8,
            src_row: 0,
            rows: 8,
            bytes: 8 * SMALL_BANK,
            whole_layer: true,
        }]
    );
}

#[test]
fn the_two_prefill_buffers_rotate_by_layer_parity() {
    let mut cache = ExpertCache::new(4, 4, 16);
    cache.begin_prefill();
    assert_eq!(cache.prefill_buffer_layer(0), None);

    assert_eq!(cache.prefetch_prefill_layer(0, &[BIG_BANK]).buffer_id, 0);
    assert_eq!(cache.prefetch_prefill_layer(1, &[BIG_BANK]).buffer_id, 1);
    assert_eq!(cache.prefill_buffer_layer(0), Some(0));
    assert_eq!(cache.prefill_buffer_layer(1), Some(1));

    // Re-staging what a buffer already holds moves nothing.
    let again = cache.prefetch_prefill_layer(1, &[BIG_BANK]);
    assert!(again.already_loaded);
    assert!(again.entries.is_empty());
    assert_eq!(cache.prefill_rows(), 8, "the no-op staged no rows");

    cache.release_prefill_layer(0);
    assert_eq!(cache.prefetch_prefill_layer(2, &[BIG_BANK]).buffer_id, 0);
    assert_eq!(cache.prefill_buffer_layer(0), Some(2));
}

/// Reusing a buffer the consumer has not finished with would
/// overwrite bytes a running multiply is reading, which is a silent
/// wrong answer rather than a failure -- so it is refused.
#[test]
#[should_panic(expected = "still holds layer 0")]
fn reusing_a_prefill_buffer_before_it_is_released_is_refused() {
    let mut cache = ExpertCache::new(4, 4, 16);
    cache.begin_prefill();
    cache.prefetch_prefill_layer(0, &[BIG_BANK]);
    cache.prefetch_prefill_layer(2, &[BIG_BANK]);
}

#[test]
#[should_panic(expected = "begin_prefill")]
fn staging_a_layer_without_opening_the_chunk_is_refused() {
    let mut cache = ExpertCache::new(4, 4, 16);
    cache.prefetch_prefill_layer(0, &[BIG_BANK]);
}

/// A chunk classifies against the snapshot taken when it opened.
/// Buffer invalidation is the only writer inside a chunk and it
/// only ever touches slots below the threshold, which are misses
/// under both maps -- so the snapshot and the live map agree on
/// every row, and the caller may order the gather and the host
/// transfer however it likes.
#[test]
fn the_chunk_snapshot_and_the_live_map_agree_on_every_row() {
    let mut cache = ExpertCache::new(4, 4, 16);
    for layer in 0..4u32 {
        cache.ensure(layer, &[0, 1, 2, 3]);
    }
    cache.begin_prefill();
    for layer in [2u32, 3, 2] {
        let live: Vec<Option<u32>> = (0..4)
            .map(|expert| cache.slot_of(layer, expert))
            .map(|slot| slot.filter(|s| *s >= 8))
            .collect();
        let plan = cache.prefetch_prefill_layer(layer, &[BIG_BANK]);
        cache.release_prefill_layer(layer);
        let hits: Vec<u32> = plan.gather.src_slots.clone();
        let live_hits: Vec<u32> = live.into_iter().flatten().collect();
        if !plan.already_loaded {
            assert_eq!(hits, live_hits, "layer {layer} classified differently");
        }
    }
}

#[test]
fn a_pool_that_cannot_lend_the_buffers_their_slots_says_so() {
    let cache = ExpertCache::new(2, 8, 12);
    assert!(!cache.prefill_overlap_fits());
    assert_eq!(cache.prefill_buffer_slots(), 16);

    let fits = ExpertCache::new(2, 8, 16);
    assert!(fits.prefill_overlap_fits());
}

#[test]
#[should_panic(expected = "cannot lend")]
fn opening_a_chunk_on_a_pool_too_small_for_the_buffers_is_refused() {
    let mut cache = ExpertCache::new(2, 8, 12);
    cache.begin_prefill();
}
