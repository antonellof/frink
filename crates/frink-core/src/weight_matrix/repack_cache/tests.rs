use super::super::tests::{f16_le, ForceIntDot};
use super::super::{QuantKind, WeightMatrix};
use super::*;
use std::sync::atomic::{AtomicUsize, Ordering};

/// `usize::MAX` means "no override": a real budget of `usize::MAX`
/// is not reachable, since it is a quarter of a byte count that
/// came out of a memory probe.
static BUDGET_OVERRIDE: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Set under [`ForceBudget`], whose lock serializes it.
pub(super) static FORCE_LOCK: std::sync::atomic::AtomicBool =
    std::sync::atomic::AtomicBool::new(false);

/// The budget [`super::budget_bytes`] should report, if a test has
/// pinned one.
pub(super) fn budget_override() -> Option<usize> {
    match BUDGET_OVERRIDE.load(Ordering::Acquire) {
        usize::MAX => None,
        bytes => Some(bytes),
    }
}

/// Pins the cache budget, and empties the cache, for the lifetime of
/// the guard.
///
/// Both halves are necessary and both are here rather than at the
/// call sites: the cache and the budget are process-wide, so a test
/// that asserts about either has to own both, and two tests holding
/// different budgets at once would see each other's. The mutex is
/// what serializes them, the same shape as
/// `weight_matrix::tests::ForceIntDot`.
pub(super) struct ForceBudget {
    _lock: std::sync::MutexGuard<'static, ()>,
}

impl ForceBudget {
    fn new(bytes: usize) -> Self {
        static LOCK: Mutex<()> = Mutex::new(());
        let lock = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        BUDGET_OVERRIDE.store(bytes, Ordering::Release);
        clear();
        ForceBudget { _lock: lock }
    }

    /// Enough for any fixture here: the budget is not what the test
    /// is about.
    fn generous() -> Self {
        Self::new(1 << 20)
    }
}

impl Drop for ForceBudget {
    fn drop(&mut self) {
        clear();
        BUDGET_OVERRIDE.store(usize::MAX, Ordering::Release);
    }
}

// -----------------------------------------------------------------
// Repack cache identity (see `MapId`)
//
// The bug these cover: the caches used to key on `(address, rows)`
// and gate on an `address_is_stable() -> bool`. Drop one mmap, make
// another, and the kernel hands the same address back, so the cache
// served the previous matrix's interleaved bytes -- an out-of-range
// panic when the shapes differed, silent wrong output when they
// matched.
//
// Address reuse is the OS's decision and cannot be demanded from a
// test, so these do not wait for it. They fabricate exactly what the
// cache would SEE in that moment -- a key that collides while the
// mapping behind it is gone, or while the width differs -- and
// assert the cache refuses to serve it.
// -----------------------------------------------------------------

/// Writes `bytes` to a temp file and maps it. The caller holds the
/// `Arc`, so when the mapping dies is explicit, which is the whole
/// subject of these tests.
fn mapped(tag: &str, bytes: &[u8]) -> (Arc<memmap2::Mmap>, WeightBytes) {
    let path = std::env::temp_dir().join(format!(
        "frink_repack_{tag}_{}_{:?}.bin",
        std::process::id(),
        std::thread::current().id()
    ));
    std::fs::write(&path, bytes).expect("write fixture");
    let file = std::fs::File::open(&path).expect("open fixture");
    // SAFETY: the file was written and closed above, is named for
    // this process and thread, and nothing mutates it while mapped.
    let mmap = Arc::new(unsafe { memmap2::Mmap::map(&file).expect("map fixture") });
    let _ = std::fs::remove_file(&path);
    let view = WeightBytes::Mapped {
        mmap: Arc::clone(&mmap),
        range: 0..bytes.len(),
    };
    (mmap, view)
}

/// Q8_0 bytes with finite scales, `rows * cols/32` blocks.
fn q8_0_matrix_bytes(rows: usize, cols: usize, seed: u32) -> Vec<u8> {
    let mut state = seed | 1;
    let mut next = move || {
        state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        (state >> 24) as u8
    };
    let mut data = Vec::with_capacity(rows * (cols / 32) * 34);
    for _ in 0..rows * (cols / 32) {
        data.extend_from_slice(&f16_le(0.02 + f32::from(next()) * 0.0004));
        for _ in 0..32 {
            data.push(next());
        }
    }
    data
}

/// A `MapId` is only an identity while its mapping is alive. This is
/// the check the old boolean could not express, and it is the one
/// thing standing between the cache and an ABA.
#[test]
fn map_id_stops_matching_once_its_mapping_is_dropped() {
    let (mmap, view) = mapped("live", &q8_0_matrix_bytes(4, 32, 7));
    let id = view.map_id().expect("Mapped bytes must have an identity");
    let held = id.clone();
    assert!(
        held.matches(&id),
        "a live mapping must match its own identity"
    );

    // Everything that could witness the mapping is gone: this is
    // precisely the moment the address becomes reusable.
    drop(view);
    drop(mmap);
    assert!(
        !held.matches(&id),
        "an identity whose mapping is dead must not match, or the \
         cache will trust an address the kernel has already reissued"
    );
}

/// A cache entry left behind by a dead mapping must be replaced, not
/// served. Fabricates the entry rather than waiting on the OS to
/// reissue an address; the entry is byte-for-byte what the old code
/// would have left there.
#[test]
fn stale_repack_entry_is_replaced_not_served() {
    let _budget = ForceBudget::generous();
    let (rows, cols) = (8usize, 64usize);
    let bytes = q8_0_matrix_bytes(rows, cols, 11);
    let (_mmap, view) = mapped("stale", &bytes);
    let id = view.map_id().expect("Mapped bytes must have an identity");

    // Some other matrix's packing, parked at the key this live
    // matrix will look up, under an identity that can never upgrade.
    let poison = vec![0xABu8; 16];
    {
        let mut cache = lock();
        cache.insert_within_budget(
            id.key(Format::Q8_0x4, rows, cols),
            MapId {
                map: std::sync::Weak::new(),
                id: id.id,
                offset: id.offset,
            },
            Arc::from(poison.clone().into_boxed_slice()),
        );
    }

    let got = get_or_repack_q8x4(&view, rows, cols);
    let want = frink_quant::pack_q8_0_matrix_x4(
        view.as_slice(),
        rows,
        cols,
        frink_quant::q8_0x4_interleave(),
    );
    assert_ne!(&got[..], &poison[..], "served a dead mapping's bytes");
    assert_eq!(&got[..], &want[..], "stale entry was not repacked");

    // And the dead entry is gone rather than pinning a control block.
    let cache = lock();
    let entry = cache
        .entries
        .get(&id.key(Format::Q8_0x4, rows, cols))
        .expect("the live packing should now be cached");
    assert!(
        entry.id.matches(&id),
        "the replacement entry must carry the LIVE identity"
    );
}

/// Two widths at one address are two matrices. The old key was
/// `(address, rows)`, so a 576x576 and a 576x1536 collided and the
/// second was served the first's shorter buffer.
///
/// Drives the primitive directly: the collision needs two byte
/// buffers under ONE identity, which is exactly what the typed
/// lookups exist to make impossible for production code.
#[test]
fn repack_key_separates_two_widths_at_one_address() {
    let _budget = ForceBudget::generous();
    let rows = 8usize;
    let narrow = q8_0_matrix_bytes(rows, 32, 3);
    let wide = q8_0_matrix_bytes(rows, 64, 5);
    let (_mmap, view) = mapped("widths", &narrow);
    let id = view.map_id().expect("Mapped bytes must have an identity");

    let il = frink_quant::q8_0x4_interleave();
    let a = get_or_repack(Format::Q8_0x4, Some(id.clone()), rows, 32, || {
        frink_quant::pack_q8_0_matrix_x4(&narrow, rows, 32, il)
    });
    let b = get_or_repack(Format::Q8_0x4, Some(id.clone()), rows, 64, || {
        frink_quant::pack_q8_0_matrix_x4(&wide, rows, 64, il)
    });
    assert_eq!(
        &a[..],
        &frink_quant::pack_q8_0_matrix_x4(&narrow, rows, 32, il)[..]
    );
    assert_eq!(
        &b[..],
        &frink_quant::pack_q8_0_matrix_x4(&wide, rows, 64, il)[..],
        "the wider matrix was served the narrower one's packing"
    );
    assert!(b.len() > a.len(), "widths must not share a cache entry");
}

/// Owned buffers and expert-store leases are never cacheable. The
/// lease is the interesting one: its allocation stays alive and keeps
/// its address while its CONTENTS are replaced by another expert's,
/// so no liveness check could rescue it.
#[test]
fn map_id_is_none_for_owned_and_shared_bytes() {
    let owned = WeightBytes::Owned(q8_0_matrix_bytes(4, 32, 9));
    assert!(owned.map_id().is_none(), "an owned Vec's address is reused");

    let buf = Arc::new(crate::expert_store::ExpertBytes::from(q8_0_matrix_bytes(
        4, 32, 13,
    )));
    let leased = WeightBytes::Shared {
        buf,
        range: 0..34 * 4,
    };
    assert!(
        leased.map_id().is_none(),
        "an expert lease keeps its address across a content swap"
    );
}

/// A mapped matrix is packed once, and a second lookup is a hit that
/// hands back the SAME allocation. An owned matrix is never cached.
/// Both halves are the contract the matvecs rely on.
#[test]
fn a_mapped_matrix_is_packed_once_and_an_owned_one_never_cached() {
    let _budget = ForceBudget::generous();
    let (rows, cols) = (8usize, 64usize);
    let bytes = q8_0_matrix_bytes(rows, cols, 17);
    let (_mmap, view) = mapped("once", &bytes);
    assert!(!q8x4_is_cached(&view, rows, cols));
    let first = get_or_repack_q8x4(&view, rows, cols);
    assert!(q8x4_is_cached(&view, rows, cols));
    let second = get_or_repack_q8x4(&view, rows, cols);
    assert!(
        Arc::ptr_eq(&first, &second),
        "a second lookup of a live mapping must be a cache hit"
    );

    let owned = WeightBytes::Owned(bytes);
    let a = get_or_repack_q8x4(&owned, rows, cols);
    let b = get_or_repack_q8x4(&owned, rows, cols);
    assert!(!q8x4_is_cached(&owned, rows, cols));
    assert!(
        !Arc::ptr_eq(&a, &b),
        "owned bytes have no identity and must repack every time"
    );
}

/// The #128 regression, at the call site that carried it.
///
/// `apply_cpu_q8` is the int-dot matvec the dense FFN gate/up and
/// every MoE expert take, and it repacked its matrix on EVERY call:
/// it passed a hand-written `None` identity where the other matvecs
/// passed `data.map_id()`. Measured at one thread on TinyLlama Q8_0,
/// that repack was ~85% of a decode token. The typed lookup now
/// derives the identity itself, and this asserts the packing of a
/// mapped matrix is in the cache after one call through that path.
///
/// Sabotage: make `get_or_repack_q8x4` pass `None` instead of
/// `data.map_id()` and this goes red.
///
/// The budget must be non-zero, or nothing is retained by design.
#[test]
fn apply_cpu_q8_caches_the_packing_of_a_mapped_matrix() {
    let _force = ForceIntDot::new(true);
    let _budget = ForceBudget::generous();
    let (rows, cols) = (8usize, 64usize);
    if frink_quant::q8_0x4_groups(rows) == 0 {
        return; // this host packs no Q8_0 weight
    }
    let bytes = q8_0_matrix_bytes(rows, cols, 23);
    let (_mmap, view) = mapped("apply_q8", &bytes);
    let m = WeightMatrix::Quantized {
        data: view,
        rows,
        cols,
        kind: QuantKind::Q8_0,
    };
    let WeightMatrix::Quantized { data, .. } = &m else {
        unreachable!()
    };
    assert!(!q8x4_is_cached(data, rows, cols), "fresh mapping");

    let x: Vec<f32> = (0..cols).map(|i| (i as f32) * 0.01 - 0.3).collect();
    let act = frink_quant::quantize_activations_q8(&x);
    let out = m
        .apply_cpu_q8(&act)
        .expect("Q8_0 with int-dot on takes the interleaved path");
    assert_eq!(out.len(), rows);
    assert!(
        q8x4_is_cached(data, rows, cols),
        "apply_cpu_q8 repacked a mapped matrix without caching it: \
         that is a full copy of the matrix per token (#128)"
    );
}

// -----------------------------------------------------------------
// The budget
//
// The cache retains a SECOND copy of a matrix that is already
// mapped. Measured at +527 MB of peak footprint on TinyLlama-1.1B
// Q8_0 for the dense FFN gate/up packings alone, and a resident MoE
// pays that once per expert ever routed to. These tests are the
// bound on that.
// -----------------------------------------------------------------

/// The interleave the Q8_0 fixtures pack with, spelled once.
fn il() -> usize {
    frink_quant::q8_0x4_interleave()
}

/// Ten distinct matrices under a budget that holds three of them.
///
/// Three separate properties, because a cache can fail each one on
/// its own:
///
/// 1. it never exceeds the budget, at any step;
/// 2. it still answers correctly for what it dropped;
/// 3. it EVICTS rather than stops caching. A cache that filled up
///    and then refused every later matrix would satisfy (1) and (2)
///    and be useless: decode walks every layer, so the first three
///    matrices would be cached forever and every other matrix would
///    repack per token, which is #128 again for all but three of
///    them.
///
/// Sabotage: insert unconditionally and (1) goes red; delete the
/// eviction loop and (3) goes red. Both were run.
#[test]
fn the_cache_never_exceeds_its_budget() {
    let (rows, cols) = (8usize, 64usize);
    let one_packing =
        frink_quant::pack_q8_0_matrix_x4(&q8_0_matrix_bytes(rows, cols, 1), rows, cols, il()).len();
    // Room for three packings, and not a byte more.
    let budget = one_packing * 3;
    let _guard = ForceBudget::new(budget);

    let mut held = Vec::new();
    for seed in 0..10u32 {
        let bytes = q8_0_matrix_bytes(rows, cols, seed + 1);
        let (mmap, view) = mapped(&format!("budget{seed}"), &bytes);
        let got = get_or_repack_q8x4(&view, rows, cols);
        assert_eq!(
            &got[..],
            &frink_quant::pack_q8_0_matrix_x4(&bytes, rows, cols, il())[..],
            "an evicting cache must still answer correctly"
        );
        assert!(
            resident_bytes() <= budget,
            "cache grew past its budget at matrix {seed}: {} > {budget}",
            resident_bytes()
        );
        // Hold the mappings so no address is reused mid-test, which
        // would make an eviction indistinguishable from an ABA drop.
        held.push((mmap, view));
    }
    assert!(resident_bytes() <= budget);
    assert!(
        resident_bytes() >= one_packing,
        "a budget that fits three packings must be holding some"
    );

    // (3): the LAST matrix is resident and the FIRST is not, which
    // only an evicting cache can manage under this budget.
    let (_, last) = held.last().expect("ten matrices were packed");
    assert!(
        q8x4_is_cached(last, rows, cols),
        "the most recent matrix must be cached: a cache that stops \
         caching once full leaves every later matrix repacking per \
         token, which is the #128 defect for all but the first few"
    );
    let (_, first) = &held[0];
    assert!(
        !q8x4_is_cached(first, rows, cols),
        "ten packings into a three-packing budget must have evicted \
         the least recently used one"
    );
}

/// The batched GEMM path answers the same with the cache holding its
/// packing and with the cache disabled.
///
/// This is where #152 and #158 have to compose. #152 put x86
/// prefill on the repacked GEMMs, so it repacks matrices that
/// nothing repacked before; #158 bounds what those packings may
/// retain. They meet at `get_or_repack_*`, which is the ONE budgeted
/// lookup the matvec and the batch both reach -- the batch path opens
/// no cache of its own, so there is one pool, not two.
///
/// What must hold across that meeting is that the budget decides
/// only where the interleaved bytes LIVE, never what they are. A
/// miss under a tight budget returns a fresh packing and the GEMM
/// must produce bit-identical output, or a memory-constrained host
/// would silently answer differently from a roomy one.
///
/// So the generous side runs the GEMM TWICE: once cold, which
/// misses and inserts, and once warm, which is served the retained
/// packing. Comparing warm against cold is what puts the hit path
/// under test; comparing either against the zero-budget run is what
/// puts the budget under test. A first draft compared one cold run
/// against one zero-budget run and survived zeroing the miss path,
/// because that corrupts both sides identically -- it asserted that
/// two equally wrong answers agreed.
///
/// Sabotage: return zeroed bytes from `Cache::take_hit`, and this
/// goes red where the miss-path version did not.
#[test]
fn the_batch_path_answers_the_same_with_the_cache_full_and_disabled() {
    let _force = ForceIntDot::new(true);
    // A device build would take the GEMM off the host, past the cache.
    let _host = super::super::host_pin::HostScope::new();
    // Row groups, a tail where a weight with one is repacked at all
    // (`q8_0x4_groups`), and a batch that straddles the 4-wide
    // activation quad, so the GEMM takes both its full-tile and
    // partial-tile paths under each budget.
    let rows = if cfg!(target_arch = "aarch64") {
        20
    } else {
        19usize
    };
    if frink_quant::q8_0x4_groups(rows) == 0 {
        return; // this host packs no Q8_0 weight
    }
    let (cols, batch) = (64usize, 6usize);
    let bytes = q8_0_matrix_bytes(rows, cols, 71);
    let (_mmap, view) = mapped("batch_budget", &bytes);
    let m = WeightMatrix::Quantized {
        data: view,
        rows,
        cols,
        kind: QuantKind::Q8_0,
    };
    let x: Vec<f32> = (0..batch * cols)
        .map(|i| ((i as f32) * 0.013 - 0.7).sin() * 1.4)
        .collect();

    let cached = {
        let _budget = ForceBudget::generous();
        let cold = m.apply_batch(&x, batch);
        assert!(
            resident_bytes() > 0,
            "a generous budget retained nothing, so the second call \
             below would miss too and the hit path would go untested"
        );
        let warm = m.apply_batch(&x, batch);
        assert_eq!(
            cold.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            warm.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            "the retained packing served a different answer than the \
             one that built it"
        );
        warm
    };
    let uncached = {
        let _budget = ForceBudget::new(0);
        let out = m.apply_batch(&x, batch);
        assert_eq!(resident_bytes(), 0, "a zero budget retained something");
        out
    };

    assert_eq!(
        cached.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        uncached.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
        "the repack budget changed the answer, not just where the \
         interleaved bytes live"
    );
}

/// A zero budget retains nothing, which is the behaviour before the
/// cache existed: every call repacks, into its own allocation, and
/// the answer is unchanged.
///
/// This is what makes the memory-constrained host expressible rather
/// than merely given a smaller number.
///
/// Sabotage: make `insert_within_budget` skip its `size > budget`
/// return and this goes red.
#[test]
fn a_zero_budget_retains_nothing_and_matches_the_pre_cache_behaviour() {
    let _guard = ForceBudget::new(0);
    let (rows, cols) = (8usize, 64usize);
    let bytes = q8_0_matrix_bytes(rows, cols, 29);
    let (_mmap, view) = mapped("zero_budget", &bytes);

    let first = get_or_repack_q8x4(&view, rows, cols);
    let second = get_or_repack_q8x4(&view, rows, cols);
    assert_eq!(resident_bytes(), 0, "a zero budget retained something");
    assert!(!q8x4_is_cached(&view, rows, cols));
    assert!(
        !Arc::ptr_eq(&first, &second),
        "a zero budget must repack every call, as the engine did \
         before this cache existed"
    );
    let want = frink_quant::pack_q8_0_matrix_x4(&bytes, rows, cols, il());
    assert_eq!(&first[..], &want[..]);
    assert_eq!(&second[..], &want[..], "same bytes, different allocation");
}

/// Every format spends the SAME budget. Five caches would be five
/// budgets over one pool of RAM, which is the defect
/// `expert_store`'s single-holder rule exists to prevent.
///
/// Sabotage: ignore the budget in `insert_within_budget`, or delete
/// its eviction loop, and this goes red. Collapsing `Format` out of
/// the key does NOT turn it red, and the doc on `Format` says why:
/// the two fixtures are two mappings, so their keys differ with or
/// without it.
#[test]
fn every_format_spends_one_budget() {
    let (rows, cols) = (8usize, 64usize);
    let bytes = q8_0_matrix_bytes(rows, cols, 31);
    let q8_len = frink_quant::pack_q8_0_matrix_x4(&bytes, rows, cols, il()).len();
    let _guard = ForceBudget::new(q8_len);

    let (_mmap, view) = mapped("one_budget_q8", &bytes);
    let _ = get_or_repack_q8x4(&view, rows, cols);
    assert!(q8x4_is_cached(&view, rows, cols), "the budget holds one");

    // A Q4_0 packing of a DIFFERENT mapping, into a budget with room
    // for exactly one entry.
    let q4_bytes = vec![7u8; rows * (cols / 32) * 18];
    let (_mmap4, view4) = mapped("one_budget_q4", &q4_bytes);
    let _ = get_or_repack_q4_0x4(&view4, rows, cols);

    assert!(
        resident_bytes() <= q8_len,
        "the two formats spent one budget, not two"
    );
    assert!(
        !q8x4_is_cached(&view, rows, cols),
        "the Q4_0 packing must have displaced the Q8_0 one"
    );
}

/// `--load-mode mlock`: a packing is locked as it is cached, which is
/// the memory the CPU computes from, and unlocked as it is evicted.
#[cfg(unix)]
#[test]
fn a_cached_packing_is_locked_until_it_is_evicted() {
    let _budget = ForceBudget::new(1 << 20);
    FORCE_LOCK.store(true, Ordering::Release);
    let map = memmap2::MmapMut::map_anon(64).unwrap();
    let map = Arc::new(map.make_read_only().unwrap());
    let id = MapId::of(&map, 0);
    let key = id.key(Format::Q8_0x4, 4, 32);
    let before = crate::load_mode::locked_bytes();
    lock().insert_within_budget(key, id, Arc::from(vec![1u8; 70_000]));
    let held = crate::load_mode::locked_bytes() - before;
    lock().evict(&key);
    let after = crate::load_mode::locked_bytes();
    FORCE_LOCK.store(false, Ordering::Release);
    assert_eq!((held, after), (70_000, before));
}
