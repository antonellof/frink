use super::*;
use crate::placement::auto_cpu_layers;

fn set(items: &[u32]) -> BTreeSet<u32> {
    items.iter().copied().collect()
}

#[test]
fn a_label_survives_a_round_trip_through_its_wire_form() {
    for label in [
        HostResidency::Pinned,
        HostResidency::Locked,
        HostResidency::Pageable,
    ] {
        assert_eq!(HostResidency::from_label(label.as_str()), Some(label));
    }
    assert_eq!(HostResidency::from_label("registered"), None);
    assert!(HostResidency::Pinned.is_device_addressable());
    assert!(!HostResidency::Locked.is_device_addressable());
    assert!(!HostResidency::Pageable.is_device_addressable());
}

#[test]
fn the_cpu_layers_are_the_ones_asked_to_lock() {
    assert_eq!(
        requested_labels(4, &set(&[0, 3])),
        vec![
            HostResidency::Locked,
            HostResidency::Pinned,
            HostResidency::Pinned,
            HostResidency::Locked,
        ]
    );
    assert_eq!(
        requested_labels(3, &BTreeSet::new()),
        vec![HostResidency::Pinned; 3]
    );
}

#[test]
fn a_plan_settles_each_layer_at_the_class_it_asked_for() {
    let mut plan = ResidencyPlan::new(requested_labels(3, &set(&[1])));
    assert!(!plan.applied());
    assert_eq!(plan.settle_action(0), SettleAction::PageLockForDevice);
    assert_eq!(plan.settle_action(1), SettleAction::LockResident);
    assert!(plan.applied());
    assert!(plan.has_unpinned());
    assert!(!ResidencyPlan::all_pinned(3).has_unpinned());
}

/// The naive version assumes the lock it asked for succeeded and
/// labels the layer `Locked`. The bank is pageable, and the label
/// promises residency the kernel never granted -- so the swap-in
/// lands mid-decode with nothing to explain it.
#[test]
fn a_failed_lock_is_recorded_as_pageable_rather_than_assumed_locked() {
    let mut plan = ResidencyPlan::new(requested_labels(3, &set(&[0, 2])));
    assert_eq!(plan.settle_action(0), SettleAction::LockResident);
    plan.record_lock(0, false);
    assert_eq!(plan.settle_action(2), SettleAction::LeavePageable);
    plan.record(2, HostResidency::Pageable);
    assert_eq!(plan.achieved(0), Some(HostResidency::Pageable));
    assert_eq!(
        plan.achieved_labels(),
        vec![
            HostResidency::Pageable,
            HostResidency::Pinned,
            HostResidency::Pageable,
        ],
        "the quota is spent for good, so layer 2's lock never even ran"
    );
    assert_eq!(plan.downgraded(), vec![0, 2]);
}

/// A pinned layer never reports, because a failed *pin* is a hard
/// error rather than a downgrade: its requested label is what it
/// achieved.
#[test]
fn an_unreported_layer_echoes_back_what_it_asked_for() {
    let mut plan = ResidencyPlan::new(requested_labels(2, &set(&[1])));
    plan.settle_action(1);
    plan.record_lock(1, true);
    assert_eq!(
        plan.achieved_labels(),
        vec![HostResidency::Pinned, HostResidency::Locked]
    );
    assert!(plan.downgraded().is_empty());
}

/// A layer is several banks and is only as resident as its worst
/// one: taking the last report would let a later bank's success
/// erase an earlier bank's failure.
#[test]
fn one_pageable_bank_downgrades_the_whole_layer() {
    let mut plan = ResidencyPlan::all_pinned(1);
    plan.record(0, HostResidency::Pageable);
    plan.record(0, HostResidency::Locked);
    plan.record(0, HostResidency::Pinned);
    assert_eq!(plan.achieved(0), Some(HostResidency::Pageable));
}

/// The lock ceiling is a per-process quota, so once one request is
/// over it every larger cumulative request is too: retrying per
/// bank buys nothing and costs a failing syscall per bank for the
/// rest of the load.
#[test]
fn a_spent_lock_quota_leaves_every_later_layer_pageable() {
    let mut plan = ResidencyPlan::new(vec![HostResidency::Locked; 3]);
    assert_eq!(plan.settle_action(0), SettleAction::LockResident);
    plan.record_lock(0, false);
    assert!(plan.lock_quota_exhausted());
    assert_eq!(plan.settle_action(1), SettleAction::LeavePageable);
    assert_eq!(plan.settle_action(2), SettleAction::LeavePageable);
}

#[test]
fn labels_that_do_not_describe_the_model_are_refused() {
    assert_eq!(
        BankResidency::new(&[HostResidency::Pinned; 3], 4, &BTreeSet::new(), false),
        Err(ResidencyError::LabelCountMismatch {
            labels: 3,
            num_layers: 4
        })
    );
}

/// The naive version attaches the banks and lets the layer's first
/// decode step index a device pointer that was never registered.
/// The relationship is checked here, at attach time, before a byte
/// moves.
#[test]
fn a_non_pinned_layer_that_is_not_a_cpu_layer_is_refused() {
    let labels = requested_labels(4, &set(&[0, 3]));
    assert_eq!(
        BankResidency::new(&labels, 4, &set(&[0]), false),
        Err(ResidencyError::UnpinnedLayerNotOnCpu { layers: vec![3] })
    );
    // Both routed to the CPU: fine.
    let attached = BankResidency::new(&labels, 4, &set(&[0, 3]), false).unwrap();
    assert_eq!(attached.unpinned_layers(), &set(&[0, 3]));
    // A CPU layer whose bank did get pinned is not a violation --
    // it reads a registered bank perfectly well, it just saved no
    // pin quota.
    assert!(
        BankResidency::new(&[HostResidency::Pinned; 4], 4, &set(&[0, 3]), true).is_ok(),
        "an all-pinned load keeps prefill overlap even with CPU layers"
    );
}

/// The naive version leaves the overlap on and lets it degrade per
/// layer. It cannot: the overlap path DMAs from a registered bank,
/// and a locked bank has no device address to DMA from, so the
/// configuration is refused and the caller turns the overlap off
/// on the same signal.
#[test]
fn prefill_overlap_with_any_unpinned_layer_is_refused() {
    let labels = requested_labels(4, &set(&[2]));
    assert_eq!(
        BankResidency::new(&labels, 4, &set(&[2]), true),
        Err(ResidencyError::PrefillOverlapWithUnpinned { layers: vec![2] })
    );
    assert!(BankResidency::new(&labels, 4, &set(&[2]), false).is_ok());
}

/// The naive version honors the LRU's chosen victim slot for an
/// unpinned layer. It cannot: only the whole-layer materialize's
/// `position == expert id` mapping works without a device alias for
/// the host rows, so a slot remap is an error rather than something
/// to quietly copy somewhere else.
#[test]
fn an_unpinned_layer_accepts_only_the_whole_layer_materialize() {
    let labels = requested_labels(3, &set(&[1]));
    let banks = BankResidency::new(&labels, 3, &set(&[1]), false).unwrap();
    assert_eq!(banks.copy_route(1, true), Ok(CopyRoute::WholeLayerPageable));
    assert_eq!(
        banks.copy_route(1, false),
        Err(ResidencyError::SlotRemapOnUnpinnedLayer { layer: 1 })
    );
}

/// A registered bank serves both shapes of copy, so a pinned layer
/// takes the indexed device path even for a whole-layer stage.
#[test]
fn a_pinned_layer_takes_the_indexed_device_copy_either_way() {
    let banks = BankResidency::all_pinned(3);
    assert!(!banks.has_unpinned());
    assert_eq!(banks.copy_route(0, true), Ok(CopyRoute::DeviceIndexed));
    assert_eq!(banks.copy_route(0, false), Ok(CopyRoute::DeviceIndexed));
    assert_eq!(banks.label(0), HostResidency::Pinned);
}

/// End to end: a lock fails, the achieved labels say so, and the
/// attach validates against those -- not against what was asked
/// for. The downgraded layer is still a CPU layer, so it still
/// attaches; it is merely pageable now.
#[test]
fn the_achieved_labels_are_what_the_banks_attach_with() {
    let cpu_layers = set(&[0, 5]);
    let mut plan = ResidencyPlan::new(requested_labels(6, &cpu_layers));
    assert_eq!(plan.settle_action(0), SettleAction::LockResident);
    plan.record_lock(0, false);
    assert_eq!(plan.settle_action(5), SettleAction::LeavePageable);
    plan.record(5, HostResidency::Pageable);
    let labels = plan.achieved_labels();
    assert_eq!(labels[0], HostResidency::Pageable);
    assert_eq!(labels[5], HostResidency::Pageable);
    let banks = BankResidency::new(&labels, 6, &cpu_layers, false).unwrap();
    assert_eq!(banks.unpinned_layers(), &cpu_layers);
    assert_eq!(banks.label(0), HostResidency::Pageable);
}

/// The naive version reports a WSL host as uncapped, which is the
/// one platform where the cap bites: `auto_cpu_layers` then hands
/// out no CPU layers and the load dies inside the page-lock call
/// after the whole checkpoint has been read.
#[test]
fn a_wsl_host_is_capped_at_forty_percent_of_ram() {
    let release = "5.15.153.1-microsoft-standard-WSL2";
    assert!(is_pin_capped_host(release));
    assert_eq!(
        pin_budget_bytes(release, 64 << 30),
        Some((64 << 30) * 2 / 5)
    );
    // Case-insensitive: distribution kernels spell the tag either way.
    assert!(is_pin_capped_host("5.10.16.3-Microsoft-standard-WSL2"));
}

/// And the consequence the budget exists for: with no budget every
/// layer stays pinned on the GPU path; with the WSL budget the
/// over-cap model gives layers to the CPU instead.
#[test]
fn the_wsl_budget_is_what_moves_layers_off_the_gpu_path() {
    let banks = 48u64 << 30;
    let budget = pin_budget_bytes("5.15.153.1-microsoft-standard-WSL2", 64 << 30);
    assert!(
        auto_cpu_layers(48, banks, None).is_empty(),
        "an uncapped host keeps everything pinned"
    );
    assert!(!auto_cpu_layers(48, banks, budget).is_empty());
}

#[test]
fn plain_linux_reports_no_pin_cap() {
    assert!(!is_pin_capped_host("6.8.0-45-generic"));
    assert_eq!(pin_budget_bytes("6.8.0-45-generic", 64 << 30), None);
    assert_eq!(pin_budget_bytes("", 64 << 30), None, "no readable release");
    assert_eq!(
        resolve_pin_budget("6.8.0-45-generic", 64 << 30, None),
        Ok(None)
    );
}

/// A capped host whose RAM figure could not be read must not come
/// back uncapped: budgeting nothing costs throughput, claiming no
/// cap costs the whole load.
#[test]
fn an_unreadable_ram_figure_on_a_capped_host_budgets_nothing() {
    assert_eq!(pin_budget_bytes("microsoft-standard-WSL2", 0), Some(0));
    assert_eq!(auto_cpu_layers(8, 1 << 30, Some(0)).len(), 8);
}

#[test]
fn the_environment_variable_overrides_on_any_host() {
    assert_eq!(
        resolve_pin_budget("6.8.0-45-generic", 64 << 30, Some("8")),
        Ok(Some(8 << 30)),
        "an uncapped host can still be told a budget"
    );
    assert_eq!(
        resolve_pin_budget("microsoft-standard-WSL2", 64 << 30, Some("1.5")),
        Ok(Some(1024 * 1024 * 1024 * 3 / 2)),
        "and a capped host's computed budget is replaced, not clamped"
    );
    assert_eq!(
        resolve_pin_budget("6.8.0-45-generic", 64 << 30, Some("-1")),
        Ok(Some(0)),
        "a negative budget means pin nothing"
    );
}

#[test]
fn an_empty_pin_budget_variable_counts_as_unset() {
    assert_eq!(parse_pin_budget_gb(""), Ok(None));
    assert_eq!(parse_pin_budget_gb("   "), Ok(None));
    assert_eq!(
        resolve_pin_budget("microsoft-standard-WSL2", 64 << 30, Some("")),
        Ok(Some((64 << 30) * 2 / 5)),
        "an empty value in a unit file means 'use the normal rule'"
    );
}

/// The naive version ignores a value it cannot read, which
/// silently uncaps the very host the variable was set to cap.
#[test]
fn an_unparsable_pin_budget_is_refused_rather_than_ignored() {
    for value in ["eight", "8GiB", "inf", "NaN"] {
        assert_eq!(
            parse_pin_budget_gb(value),
            Err(PinBudgetEnvError {
                value: value.to_string()
            }),
            "{value:?} must not read as 'no cap'"
        );
    }
    assert!(resolve_pin_budget("6.8.0-45-generic", 64 << 30, Some("eight")).is_err());
}

#[test]
fn mem_total_is_read_in_kilobytes() {
    let meminfo = "MemTotal:       65809172 kB\nMemFree:         1234 kB\n";
    assert_eq!(parse_mem_total_bytes(meminfo), Some(65809172 * 1024));
    assert_eq!(parse_mem_total_bytes("MemFree: 1234 kB\n"), None);
    assert_eq!(parse_mem_total_bytes("MemTotal: notanumber kB"), None);
    assert_eq!(parse_mem_total_bytes("MemTotal: 12 MB"), None);
}
