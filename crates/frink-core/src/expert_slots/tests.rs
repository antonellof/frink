use super::*;
use crate::expert_cache::ExpertCache;
use crate::residency::HostResidency;

const LAYERS: usize = 3;
const EXPERTS: usize = 8;
const GATE: usize = 6;
const UP: usize = 6;
const DOWN: usize = 4;

fn geometry(slots: usize) -> SlotGeometry {
    SlotGeometry {
        num_layers: LAYERS,
        slots,
        row_bytes: vec![GATE, UP, DOWN],
    }
}

/// Host banks whose bytes name the expert they belong to, so a slot
/// can be checked for *which* expert it holds rather than only for
/// having been written.
struct NamedRows {
    /// `[bank][layer * EXPERTS + row]`, materialized once so the
    /// trait can hand out borrows.
    banks: Vec<Vec<Vec<u8>>>,
}

impl NamedRows {
    fn new() -> Self {
        let banks = [GATE, UP, DOWN]
            .iter()
            .enumerate()
            .map(|(bank, &width)| {
                (0..LAYERS as u32)
                    .flat_map(|layer| {
                        (0..EXPERTS as u32).map(move |row| named_row(bank, width, layer, row))
                    })
                    .collect()
            })
            .collect();
        NamedRows { banks }
    }

    fn expected(&self, bank: usize, layer: u32, row: u32) -> &[u8] {
        &self.banks[bank][layer as usize * EXPERTS + row as usize]
    }
}

/// Bytes that name the expert they belong to, so a slot can be
/// checked for *which* expert it holds rather than only for having
/// been written.
fn named_row(bank: usize, width: usize, layer: u32, row: u32) -> Vec<u8> {
    (0..width)
        .map(|i| {
            (bank as u8 + 1)
                .wrapping_mul(37)
                .wrapping_add(layer as u8)
                .wrapping_add((row as u8) << 3)
                ^ i as u8
        })
        .collect()
}

impl ExpertRows for NamedRows {
    fn row(&self, bank: usize, layer: u32, row: u32) -> Option<&[u8]> {
        if bank >= self.banks.len() || layer as usize >= LAYERS || row as usize >= EXPERTS {
            return None;
        }
        Some(self.expected(bank, layer, row))
    }
}

/// The property real expert offload is judged on, and the one that
/// was unverifiable while nothing executed a plan: once the working
/// set is resident, a decode step copies **zero** bytes, and the
/// counter says so.
#[test]
fn a_step_that_hits_the_cache_copies_nothing() {
    let mut cache = ExpertCache::new(LAYERS, EXPERTS, 32);
    let mut slots = ExpertSlots::new(geometry(32)).unwrap();
    let rows = NamedRows::new();
    let mut device = HostSlotMemory::new(slots.geometry());

    let routed = [1u32, 4, 6];
    let cold = cache.ensure(0, &routed);
    let first = slots
        .apply_copy_plan(0, &cold.copy, &rows, &mut device)
        .unwrap();
    assert!(!first.warm);
    assert_eq!(first.rows, 3 * 3, "three experts across three banks");
    assert_eq!(first.bytes as usize, 3 * (GATE + UP + DOWN));

    let before = slots.stats();
    for _ in 0..10 {
        let warm = cache.ensure(0, &routed);
        assert!(warm.copy.is_empty(), "the cache should report every hit");
        let applied = slots
            .apply_copy_plan(0, &warm.copy, &rows, &mut device)
            .unwrap();
        assert!(applied.warm);
        assert_eq!(applied.bytes, 0);
    }
    let after = slots.stats();
    assert_eq!(
        after.host_bytes, before.host_bytes,
        "ten warm steps moved bytes"
    );
    assert_eq!(after.warm_plans, before.warm_plans + 10);
    assert_eq!(after.warm_plan_rate(), 10.0 / 11.0);
}

/// The plan is not merely counted: the slot the planner named holds
/// the expert it named, in every bank. Counting a copy proves a
/// copy happened, not that it went to the right place.
#[test]
fn every_slot_holds_the_expert_the_plan_promised() {
    let mut cache = ExpertCache::new(LAYERS, EXPERTS, 16);
    let mut slots = ExpertSlots::new(geometry(16)).unwrap();
    let rows = NamedRows::new();
    let mut device = HostSlotMemory::new(slots.geometry());

    for layer in 0..LAYERS as u32 {
        let routed: Vec<u32> = (0..4).map(|e| (e + layer) % EXPERTS as u32).collect();
        let plan = cache.ensure(layer, &routed);
        slots
            .apply_copy_plan(layer, &plan.copy, &rows, &mut device)
            .unwrap();

        for (&expert, slot) in routed.iter().zip(plan.slots.iter()) {
            let slot = slot.expect("pure offload places every route");
            assert_eq!(
                slots.occupant(slot),
                Some(ExpertId { layer, expert }),
                "layer {layer} expert {expert}"
            );
            for bank in 0..3 {
                assert_eq!(
                    device.slot(bank, slot),
                    rows.expected(bank, layer, expert),
                    "layer {layer} expert {expert} bank {bank}"
                );
            }
        }
    }
    assert_eq!(slots.occupied(), 12, "three layers of four experts");
}

/// An eviction must overwrite the slot's bytes, not merely its
/// label. A pool that relabels without copying reports a hit for
/// the new expert and multiplies the old one's weights.
#[test]
fn an_evicted_slot_is_overwritten_and_not_merely_relabelled() {
    // Two slots, two experts per layer, two layers: layer 1's
    // routes can only land on slots layer 0 already holds. A cache
    // must be able to hold one whole layer, so forcing eviction
    // takes a second layer rather than a smaller cache.
    let mut cache = ExpertCache::new(2, 2, 2);
    let mut slots = ExpertSlots::new(SlotGeometry {
        num_layers: 2,
        slots: 2,
        row_bytes: vec![GATE, UP, DOWN],
    })
    .unwrap();
    let rows = NamedRows::new();
    let mut device = HostSlotMemory::new(slots.geometry());

    let first = cache.ensure(0, &[0, 1]);
    slots
        .apply_copy_plan(0, &first.copy, &rows, &mut device)
        .unwrap();
    let second = cache.ensure(1, &[0, 1]);
    assert_eq!(second.missing, 2, "layer 1 must evict layer 0");
    slots
        .apply_copy_plan(1, &second.copy, &rows, &mut device)
        .unwrap();

    for (&expert, slot) in [0u32, 1].iter().zip(second.slots.iter()) {
        let slot = slot.unwrap();
        assert_eq!(slots.occupant(slot), Some(ExpertId { layer: 1, expert }));
        assert_eq!(
            device.slot(0, slot),
            rows.expected(0, 1, expert),
            "the slot must hold layer 1's bytes, not layer 0's"
        );
    }
    assert_eq!(cache.slot_of(0, 0), None, "layer 0's expert 0 was evicted");
}

/// A plan whose halves disagree is refused before anything is
/// written. Pair `i` would not be a pair, so applying it loads
/// experts into each other's slots -- which does not fail, it
/// returns a confident wrong answer.
#[test]
fn a_plan_whose_halves_disagree_is_refused_untouched() {
    let mut slots = ExpertSlots::new(geometry(8)).unwrap();
    let rows = NamedRows::new();
    let mut device = HostSlotMemory::new(slots.geometry());
    let plan = CopyPlan {
        dst_slots: vec![0, 1, 2],
        src_rows: vec![0, 1],
    };
    assert_eq!(
        slots.apply_copy_plan(0, &plan, &rows, &mut device),
        Err(SlotFault::PlanHalvesDisagree {
            dst_slots: 3,
            src_rows: 2,
        })
    );
    assert_eq!(slots.occupied(), 0);
    assert_eq!(
        slots.stats().plans,
        0,
        "a refused plan is not an applied one"
    );
}

/// Two writes to one slot in one plan: the second wins and the
/// first expert is absent from the slot the plan promised it in,
/// while the planner records both as resident.
#[test]
fn a_plan_that_writes_one_slot_twice_is_refused() {
    let mut slots = ExpertSlots::new(geometry(8)).unwrap();
    let rows = NamedRows::new();
    let mut device = HostSlotMemory::new(slots.geometry());
    let plan = CopyPlan {
        dst_slots: vec![3, 1, 3],
        src_rows: vec![0, 1, 2],
    };
    assert_eq!(
        slots.apply_copy_plan(0, &plan, &rows, &mut device),
        Err(SlotFault::SlotWrittenTwice { slot: 3 })
    );
    assert_eq!(slots.occupied(), 0);
}

/// A planner built with a larger cache than the pool names slots
/// that do not exist. Refused rather than clamped: clamping would
/// silently place two experts in one slot.
#[test]
fn a_slot_the_pool_does_not_have_is_refused() {
    let mut slots = ExpertSlots::new(geometry(4)).unwrap();
    let rows = NamedRows::new();
    let mut device = HostSlotMemory::new(slots.geometry());
    let plan = CopyPlan {
        dst_slots: vec![0, 9],
        src_rows: vec![0, 1],
    };
    assert_eq!(
        slots.apply_copy_plan(0, &plan, &rows, &mut device),
        Err(SlotFault::SlotOutOfRange { slot: 9, slots: 4 })
    );
    assert_eq!(slots.occupied(), 0);
}

/// A row that is not exactly one slot wide would leave the tail of
/// the slot holding the previous occupant: an expert spliced from
/// two, which produces plausible tokens rather than an error.
#[test]
fn a_row_that_is_not_exactly_one_slot_wide_is_refused() {
    struct ShortDownBank;
    impl ExpertRows for ShortDownBank {
        fn row(&self, bank: usize, _layer: u32, _row: u32) -> Option<&[u8]> {
            match bank {
                0 => Some(&[0u8; GATE]),
                1 => Some(&[0u8; UP]),
                _ => Some(&[0u8; DOWN - 1]),
            }
        }
    }
    let mut slots = ExpertSlots::new(geometry(8)).unwrap();
    let mut device = HostSlotMemory::new(slots.geometry());
    let plan = CopyPlan {
        dst_slots: vec![0],
        src_rows: vec![5],
    };
    assert_eq!(
        slots.apply_copy_plan(0, &plan, &ShortDownBank, &mut device),
        Err(SlotFault::RowSizeMismatch {
            bank: 2,
            layer: 0,
            row: 5,
            expected: DOWN,
            got: DOWN - 1,
        })
    );
    assert_eq!(slots.occupied(), 0, "nothing was written");
}

/// A missing row is refused with the bank that lacks it, so the
/// caller learns which bank is short rather than that "a copy
/// failed".
#[test]
fn a_missing_host_row_names_its_bank() {
    let mut slots = ExpertSlots::new(geometry(8)).unwrap();
    let rows = NamedRows::new();
    let mut device = HostSlotMemory::new(slots.geometry());
    let plan = CopyPlan {
        dst_slots: vec![0],
        src_rows: vec![EXPERTS as u32],
    };
    assert_eq!(
        slots.apply_copy_plan(0, &plan, &rows, &mut device),
        Err(SlotFault::RowMissing {
            bank: 0,
            layer: 0,
            row: EXPERTS as u32,
        })
    );
}

/// The failure the executor makes reachable. `copy_route` and
/// `SlotRemapOnUnpinnedLayer` were written for exactly this and had
/// no caller: an LRU slot remap needs a device alias for the host
/// rows, which an unpinned layer does not have. The whole-layer
/// materialize is the one shape it does accept.
#[test]
fn an_unpinned_layer_refuses_an_lru_remap_but_takes_a_materialize() {
    // Layer 1 is pageable, and so is on the CPU executor -- the
    // pairing `BankResidency::new` insists on, since an unpinned
    // layer the GPU cannot see must be computed somewhere.
    let residency = BankResidency::new(
        &[
            HostResidency::Pinned,
            HostResidency::Pageable,
            HostResidency::Pinned,
        ],
        LAYERS,
        &[1u32].into_iter().collect(),
        false,
    )
    .unwrap();
    let mut slots = ExpertSlots::new(geometry(EXPERTS * LAYERS))
        .unwrap()
        .with_residency(residency);
    let rows = NamedRows::new();
    let mut device = HostSlotMemory::new(slots.geometry());

    let remap = CopyPlan {
        dst_slots: vec![0],
        src_rows: vec![3],
    };
    assert!(matches!(
        slots.apply_copy_plan(1, &remap, &rows, &mut device),
        Err(SlotFault::Residency(
            ResidencyError::SlotRemapOnUnpinnedLayer { layer: 1 }
        ))
    ));

    let whole = CopyPlan {
        dst_slots: (0..EXPERTS as u32).collect(),
        src_rows: (0..EXPERTS as u32).collect(),
    };
    let applied = slots
        .apply_materialize(1, &whole, &rows, &mut device)
        .unwrap();
    assert_eq!(applied.rows, EXPERTS as u64 * 3);

    // A pinned layer takes either route.
    assert!(slots.apply_copy_plan(0, &remap, &rows, &mut device).is_ok());
}

/// A device fault leaves the slot marked unknown rather than
/// labelled with the expert whose copy failed. Reading it back as
/// residency is the failure this prevents; the error names the slot
/// so the planner can be told to forget it too.
#[test]
fn a_device_fault_leaves_its_slot_unknown_and_names_it() {
    struct FailsOnDownBank;
    impl SlotDevice for FailsOnDownBank {
        fn write_slot(&mut self, bank: usize, _d: u32, _s: &[u8]) -> Result<(), String> {
            if bank == 2 {
                return Err("out of device memory".to_string());
            }
            Ok(())
        }
        fn copy_slot(&mut self, _b: usize, _d: u32, _s: u32) -> Result<(), String> {
            Ok(())
        }
    }
    let mut slots = ExpertSlots::new(geometry(8)).unwrap();
    let rows = NamedRows::new();
    let plan = CopyPlan {
        dst_slots: vec![5],
        src_rows: vec![2],
    };
    let err = slots
        .apply_copy_plan(0, &plan, &rows, &mut FailsOnDownBank)
        .unwrap_err();
    assert_eq!(
        err,
        SlotFault::Device {
            bank: 2,
            slot: 5,
            detail: "out of device memory".to_string(),
        }
    );
    assert_eq!(
        slots.occupant(5),
        None,
        "a slot whose copy failed must not read back as resident"
    );
}

/// A flush that fails must fail the plan, and must forget **every**
/// slot the plan wrote -- not just the last one.
///
/// A backend that batches its copies reports each one as issued and
/// only discovers at flush that they did not land, and it cannot
/// say which. Blaming one slot would leave the others reading back
/// as resident while holding whatever the failed transfer left.
#[test]
fn a_failing_flush_forgets_every_slot_the_plan_wrote() {
    struct FlushFails;
    impl SlotDevice for FlushFails {
        fn write_slot(&mut self, _b: usize, _d: u32, _s: &[u8]) -> Result<(), String> {
            Ok(())
        }
        fn copy_slot(&mut self, _b: usize, _d: u32, _s: u32) -> Result<(), String> {
            Ok(())
        }
        fn flush(&mut self) -> Result<(), String> {
            Err("copy engine reported an error".to_string())
        }
    }
    let mut slots = ExpertSlots::new(geometry(8)).unwrap();
    let rows = NamedRows::new();
    let plan = CopyPlan {
        dst_slots: vec![1, 4, 6],
        src_rows: vec![0, 2, 3],
    };
    assert_eq!(
        slots.apply_copy_plan(0, &plan, &rows, &mut FlushFails),
        Err(SlotFault::DeviceFlush {
            slots: vec![1, 4, 6],
            detail: "copy engine reported an error".to_string(),
        })
    );
    assert_eq!(
        slots.occupied(),
        0,
        "no slot may read back as resident after an unconfirmed flush"
    );
}

/// A gather moves bytes that are already across the link, and the
/// counters keep it separate from host traffic: a link budget is
/// spent by the host side alone, so folding the two together would
/// report a device-to-device copy as bandwidth consumed.
#[test]
fn a_gather_is_counted_separately_from_host_traffic() {
    let mut slots = ExpertSlots::new(geometry(8)).unwrap();
    let rows = NamedRows::new();
    let mut device = HostSlotMemory::new(slots.geometry());
    slots
        .apply_copy_plan(
            0,
            &CopyPlan {
                dst_slots: vec![4],
                src_rows: vec![6],
            },
            &rows,
            &mut device,
        )
        .unwrap();

    let gather = GatherPlan {
        dst_slots: vec![1],
        src_slots: vec![4],
    };
    let applied = slots.apply_gather_plan(&gather, &mut device).unwrap();
    assert_eq!(applied.rows, 3);
    assert_eq!(applied.bytes as usize, GATE + UP + DOWN);

    let stats = slots.stats();
    assert_eq!(stats.device_bytes as usize, GATE + UP + DOWN);
    assert_eq!(
        stats.host_bytes as usize,
        GATE + UP + DOWN,
        "the gather must not be billed to the link"
    );
    assert_eq!(
        slots.occupant(1),
        Some(ExpertId {
            layer: 0,
            expert: 6
        }),
        "the gathered slot carries the source's identity"
    );
    assert_eq!(device.slot(1, 1), rows.expected(1, 0, 6));
}

/// Gathering from a slot this pool knows nothing about is refused.
/// The planner believes it is resident; the pool knows a copy into
/// it failed, and a gather would launder that garbage into a second
/// slot that both then record as valid.
#[test]
fn a_gather_from_an_unknown_slot_is_refused() {
    let mut slots = ExpertSlots::new(geometry(8)).unwrap();
    let mut device = HostSlotMemory::new(slots.geometry());
    let gather = GatherPlan {
        dst_slots: vec![0],
        src_slots: vec![7],
    };
    assert!(matches!(
        slots.apply_gather_plan(&gather, &mut device),
        Err(SlotFault::Device { slot: 7, .. })
    ));
}

/// A resize drops residency, because a slot id is a position in an
/// allocation that no longer exists. The counters survive: they
/// describe traffic that really happened.
#[test]
fn a_resize_drops_residency_but_keeps_the_counters() {
    let mut slots = ExpertSlots::new(geometry(8)).unwrap();
    let rows = NamedRows::new();
    let mut device = HostSlotMemory::new(slots.geometry());
    slots
        .apply_copy_plan(
            0,
            &CopyPlan {
                dst_slots: vec![0, 1],
                src_rows: vec![0, 1],
            },
            &rows,
            &mut device,
        )
        .unwrap();
    let before = slots.stats();
    assert_eq!(slots.occupied(), 2);

    slots.resize(64).unwrap();
    assert_eq!(slots.occupied(), 0);
    assert_eq!(slots.geometry().slots, 64);
    assert_eq!(slots.stats(), before);
    assert_eq!(
        slots.resize(0),
        Err(SlotFault::SlotOutOfRange { slot: 0, slots: 0 })
    );
}

/// A zero-width bank would make every size check pass and every
/// copy a no-op, so the pool would report warm plans forever while
/// holding nothing. Refused at construction.
#[test]
fn a_degenerate_geometry_is_refused_at_construction() {
    assert!(ExpertSlots::new(geometry(0)).is_err());
    assert!(ExpertSlots::new(SlotGeometry {
        num_layers: 0,
        slots: 4,
        row_bytes: vec![GATE],
    })
    .is_err());
    assert!(ExpertSlots::new(SlotGeometry {
        num_layers: 1,
        slots: 4,
        row_bytes: vec![GATE, 0],
    })
    .is_err());
}

/// The pool's device footprint, which a VRAM budget is checked
/// against before anything is allocated.
#[test]
fn the_geometry_reports_the_device_bytes_it_needs() {
    let g = geometry(1024);
    assert_eq!(g.bytes(), 1024 * (GATE + UP + DOWN) as u64);
    assert_eq!(g.banks(), 3);
}

/// Forgetting a slot in the planner and in the pool must leave the
/// two agreeing: the next step treats it as a miss and re-fetches,
/// rather than reading a slot whose copy failed.
#[test]
fn a_forgotten_slot_is_refetched_by_the_next_step() {
    let mut cache = ExpertCache::new(1, EXPERTS, 8);
    let mut slots = ExpertSlots::new(SlotGeometry {
        num_layers: 1,
        slots: 8,
        row_bytes: vec![GATE, UP, DOWN],
    })
    .unwrap();
    let rows = NamedRows::new();
    let mut device = HostSlotMemory::new(slots.geometry());

    let plan = cache.ensure(0, &[2]);
    slots
        .apply_copy_plan(0, &plan.copy, &rows, &mut device)
        .unwrap();
    let slot = plan.slots[0].unwrap();

    assert_eq!(
        cache.forget_slot(slot),
        Some(ExpertId {
            layer: 0,
            expert: 2
        })
    );
    slots.invalidate_slot(slot);

    let again = cache.ensure(0, &[2]);
    assert_eq!(again.missing, 1, "a forgotten expert must miss");
    assert!(!again.copy.is_empty(), "and must be re-fetched");
    slots
        .apply_copy_plan(0, &again.copy, &rows, &mut device)
        .unwrap();
    assert_eq!(
        slots.occupant(again.slots[0].unwrap()),
        Some(ExpertId {
            layer: 0,
            expert: 2
        })
    );
    assert_eq!(
        again.slots[0],
        Some(slot),
        "a forgotten slot is the first candidate, so the re-fetch reclaims \
             it rather than spending a slot that really holds an expert"
    );

    // Forgetting a slot that holds nothing is a no-op, so a caller
    // recovering from a fault need not first work out whether the
    // copy got far enough to be recorded.
    let empty = (0..8).find(|&s| cache.resident_in(s).is_none()).unwrap();
    assert_eq!(cache.forget_slot(empty), None);
    assert_eq!(cache.forget_slot(9_999), None, "and an unknown slot too");
}
