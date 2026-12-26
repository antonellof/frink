//! A process-wide, byte-budgeted cache of interleaved ("repacked")
//! weight bytes, keyed by the identity of the mapping the bytes came
//! from.
//!
//! A repack rewrites a whole matrix into the row-interleaved layout the
//! `x4` / `x8` GEMV kernels read, so it costs a pass over every weight
//! byte. Done once per matrix that is the load-time cost llama.cpp pays
//! for its `repack` backend. Done once per CALL it is a full copy of the
//! matrix on every token, and that is what shipped: `apply_cpu_q8`, the
//! int-dot matvec the dense FFN gate/up and the MoE experts take, passed
//! a hand-written `/* uncacheable */ None` where every other matvec
//! passed `data.map_id()`. Profiled at one thread on TinyLlama Q8_0,
//! roughly 85% of a decode token was `pack_q8_0_matrix_x4` and the
//! `Arc` copy behind it, against under 10% in the GEMV it fed (#128).
//!
//! The `None` was a second, hand-restated copy of a decision
//! [`WeightBytes::map_id`] already makes: `Owned` and `Shared` bytes
//! answer `None` there, because their address is not an identity, and
//! `Mapped` bytes answer `Some`. Two places deciding one thing, with
//! nothing making them agree, is this repo's dominant bug shape, so the
//! typed lookups below take the [`WeightBytes`] and ask it themselves.
//! A call site can no longer say "uncacheable" on its own authority.
//!
//! # The budget
//!
//! Caching a packing RETAINS a second copy of a matrix that is already
//! mapped. Measured on TinyLlama-1.1B Q8_0, retaining the dense FFN
//! gate/up packings cost **+527 MB of peak footprint** (685 MB to 1213
//! MB), and that scales with gate/up bytes: an 8B checkpoint pays
//! several GB, and a resident MoE pays it once per expert that has ever
//! been routed to. Unbounded, it grows with the number of distinct
//! matrices the process touches, which for an MoE is unbounded in
//! practice.
//!
//! So there is ONE cache, not one per format, holding
//! [`budget_bytes`] at most, evicting least-recently-used entries to
//! stay under it. A matrix that does not fit is packed and returned
//! uncached, so pressure degrades to recomputation and never to a wrong
//! answer -- the same degradation
//! [`crate::expert_store::ExpertStore::acquire`] makes, for the same
//! reason.
//!
//! Five caches would be five budgets over one pool of RAM, which is the
//! defect the budget exists to close, so the format is part of the key
//! instead.
//!
//! The budget itself is DERIVED, in
//! [`crate::host_memory::derived_copy_budget`], from a live probe of the
//! host minus what `expert_store` has already committed. It can be zero,
//! and zero means nothing is ever retained: exactly the behaviour before
//! this cache existed.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};

use super::WeightBytes;

/// Identity of the memory mapping a repacked buffer was built from.
///
/// The repack caches key on a weight's **address**, and an address is
/// only a stable identity for as long as the mapping that published it
/// is alive. Unmap one file and map another and the kernel will hand
/// the same address straight back -- a textbook ABA. The cache then
/// serves one matrix another matrix's interleaved bytes, which panicked
/// with an out-of-range slice when the two shapes differed and was
/// SILENT, i.e. wrong output, when they matched.
///
/// Holding a [`std::sync::Weak`] is what closes it, and it closes both
/// halves at once:
///
/// * while the `Weak` lives, the `Arc`'s control block cannot be
///   recycled, so [`Self::id`] is a unique name for exactly one mapping
///   for as long as the cache entry exists; and
/// * `upgrade()` succeeding proves the mapping itself is still alive,
///   which is what makes the address it published still mean what it
///   meant when the entry was written.
///
/// A dead `Weak` is therefore a *stale entry*, not a hit, and is
/// repacked and replaced. The `Weak` holds no mapping open, so nothing
/// here keeps a file resident.
#[derive(Clone)]
pub struct MapId {
    map: std::sync::Weak<memmap2::Mmap>,
    id: usize,
    offset: usize,
}

impl MapId {
    /// The identity of `range.start` inside `mmap`. Only
    /// [`WeightBytes::map_id`] builds one, and only for `Mapped` bytes.
    pub(super) fn of(mmap: &Arc<memmap2::Mmap>, offset: usize) -> Self {
        MapId {
            map: Arc::downgrade(mmap),
            id: Arc::as_ptr(mmap) as usize,
            offset,
        }
    }

    /// True when `other` names the same, still-live mapping.
    fn matches(&self, other: &MapId) -> bool {
        self.id == other.id
            && self.offset == other.offset
            && self
                .map
                .upgrade()
                .is_some_and(|m| Arc::as_ptr(&m) as usize == other.id)
    }

    /// The cache key this identity contributes to, for `format` at
    /// `rows x cols`.
    fn key(&self, format: Format, rows: usize, cols: usize) -> RepackKey {
        (format, self.id, self.offset, rows, cols)
    }
}

/// Which interleaved layout a cached packing is in.
///
/// Part of the KEY rather than the identity of a separate cache: one
/// budget over one map is the whole point, and five maps would be five
/// budgets spending the same RAM.
///
/// Carrying it in the key is defensive rather than load-bearing, and
/// saying so is the honest version: one mapping offset is one tensor,
/// a tensor has one quant kind, and each kind reaches exactly one
/// packer, so no call site today can ask for two formats at one
/// address. The key names the packing anyway, so that invariant is not
/// something a future format has to rediscover. A test cannot
/// distinguish it for the same reason it cannot happen, so there is no
/// test claiming to.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum Format {
    /// `block_q4_Kx8`
    Q4Kx8,
    /// `block_q5_Kx8`
    Q5Kx8,
    /// `block_q6_Kx8`
    Q6Kx8,
    /// `block_q8_0x4`
    Q8_0x4,
    /// `block_q4_0x4`
    Q4_0x4,
}

/// `(format, mapping id, byte offset, rows, cols)`.
///
/// `cols` is in the key because two tensors of equal row count and
/// unequal width are different matrices with different repacked lengths,
/// and the old `(address, rows)` key called them the same one.
type RepackKey = (Format, usize, usize, usize, usize);

/// Interleaved bytes, beside the mapping identity that makes the key
/// meaningful ([`MapId`]) and the recency stamp eviction orders by.
struct Entry {
    id: MapId,
    packed: Arc<[u8]>,
    /// Monotonic; smallest is least recently used. A stamp per touch
    /// rather than an LRU list, which is what
    /// [`crate::expert_store`] does and for the same reason: an O(n)
    /// scan is cheap at the few-hundred entries a checkpoint produces,
    /// and a list is another structure to keep in agreement.
    last_used: u64,
    /// Locked in RAM (`--load-mode mlock`), to be unlocked with the entry.
    locked: bool,
}

/// The one cache. See the module docs for why it is one and not five.
#[derive(Default)]
struct Cache {
    entries: HashMap<RepackKey, Entry>,
    /// Sum of `entries[..].packed.len()`, maintained on every insert and
    /// every eviction so the budget check is O(1).
    resident_bytes: usize,
    clock: u64,
}

impl Cache {
    /// Drops one entry and un-accounts its bytes.
    ///
    /// The only way an entry leaves the map. A `remove` that forgot to
    /// subtract would leak budget until the cache stopped caching
    /// anything, which is exactly the kind of silent divergence this
    /// repo keeps paying for, so there is one of these and everything
    /// calls it.
    fn evict(&mut self, key: &RepackKey) {
        if let Some(entry) = self.entries.remove(key) {
            self.resident_bytes = self.resident_bytes.saturating_sub(entry.packed.len());
            if entry.locked {
                crate::load_mode::unlock(&entry.packed);
            }
        }
    }

    /// The least recently used key, or `None` when the map is empty.
    fn lru(&self) -> Option<RepackKey> {
        self.entries
            .iter()
            .min_by_key(|(_, e)| e.last_used)
            .map(|(k, _)| *k)
    }

    /// Serves `key` if it holds a live packing for `id`, dropping a
    /// stale entry rather than returning it.
    ///
    /// A dead `Weak` means the mapping that published this address is
    /// gone and the address has been handed to somebody else, so the
    /// entry is a textbook ABA and must not be served.
    fn take_hit(&mut self, key: &RepackKey, id: &MapId) -> Option<Arc<[u8]>> {
        match self.entries.get_mut(key) {
            Some(entry) if entry.id.matches(id) => {
                self.clock += 1;
                entry.last_used = self.clock;
                Some(Arc::clone(&entry.packed))
            }
            Some(_) => {
                self.evict(key);
                None
            }
            None => None,
        }
    }

    /// Retains `packed` under `key` if the budget can hold it, evicting
    /// least-recently-used entries to make room.
    ///
    /// Returns without inserting when one packing alone exceeds the
    /// budget -- including when the budget is zero, which is how "never
    /// retain anything" is expressed. The caller already holds the
    /// packing, so declining costs a recomputation next time and
    /// nothing else.
    fn insert_within_budget(&mut self, key: RepackKey, id: MapId, packed: Arc<[u8]>) {
        let budget = budget_bytes();
        let size = packed.len();
        if size > budget {
            return;
        }
        while self.resident_bytes + size > budget {
            let Some(victim) = self.lru() else { break };
            self.evict(&victim);
        }
        // The loop can only exit early when the map is empty, and an
        // empty map holds zero bytes, so this cannot fail after it --
        // but assert rather than assume, because the budget is the
        // property the tests pin.
        if self.resident_bytes + size > budget {
            return;
        }
        self.clock += 1;
        self.resident_bytes += size;
        let locked = locks_weights() && crate::load_mode::lock(&packed);
        self.entries.insert(
            key,
            Entry {
                locked,
                id,
                packed,
                last_used: self.clock,
            },
        );
    }
}

fn locks_weights() -> bool {
    #[cfg(test)]
    {
        if tests::FORCE_LOCK.load(std::sync::atomic::Ordering::Acquire) {
            return true;
        }
    }
    crate::load_mode::locks_weights()
}

/// The process-wide cache, built on first use.
fn cache() -> &'static Mutex<Cache> {
    static CACHE: OnceLock<Mutex<Cache>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(Cache::default()))
}

/// The one way any of this module takes the cache lock.
///
/// A poisoned lock is recovered from rather than propagated. The map
/// holds no invariant a panic can leave half-built: entries are
/// inserted whole, and every read re-checks the identity before trusting
/// the bytes. Propagating the poison instead would let one panic
/// anywhere in the process turn EVERY later matvec into a panic, which
/// is a much worse failure than serving a correct cached packing.
fn lock() -> MutexGuard<'static, Cache> {
    cache().lock().unwrap_or_else(|e| e.into_inner())
}

/// Bytes this cache may retain, decided once for the process.
///
/// `FRINK_REPACK_CACHE_BYTES` overrides it, and `0` is a legal value
/// meaning "never retain anything" -- the behaviour before this cache
/// existed, and the reason a memory-constrained host is expressible
/// rather than merely given a smaller number.
///
/// Otherwise it is DERIVED by
/// [`crate::host_memory::derived_copy_budget`] from what the host says
/// is available, less the standard fit headroom, less what
/// `expert_store` has already committed. That subtraction is the whole
/// relationship between this budget and the expert one: they are not
/// two independent numbers, they are one pool spent in a fixed order.
fn budget_bytes() -> usize {
    #[cfg(test)]
    {
        if let Some(bytes) = tests::budget_override() {
            return bytes;
        }
    }
    static BYTES: OnceLock<usize> = OnceLock::new();
    *BYTES.get_or_init(|| {
        if let Some(explicit) = std::env::var("FRINK_REPACK_CACHE_BYTES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
        {
            return usize::try_from(explicit).unwrap_or(usize::MAX);
        }
        let derived = crate::host_memory::derived_copy_budget(
            crate::host_memory::available_bytes(),
            crate::host_memory::FIT_HEADROOM_BYTES,
            crate::expert_store::committed_expert_bytes(),
        );
        usize::try_from(derived).unwrap_or(usize::MAX)
    })
}

/// The one lookup every format's repack shares.
///
/// `id` is `None` for bytes whose address may be recycled under us
/// (owned buffers, and an expert store's leases -- see
/// [`WeightBytes::map_id`]), and those always repack. Private: the only
/// way for a matvec to reach this is through a typed lookup below, which
/// derives `id` from the [`WeightBytes`] rather than accepting one.
fn get_or_repack(
    format: Format,
    id: Option<MapId>,
    rows: usize,
    cols: usize,
    repack: impl FnOnce() -> Vec<u8>,
) -> Arc<[u8]> {
    let Some(id) = id else {
        return Arc::from(repack().into_boxed_slice());
    };
    let key = id.key(format, rows, cols);
    if let Some(hit) = lock().take_hit(&key, &id) {
        return hit;
    }
    let arc: Arc<[u8]> = Arc::from(repack().into_boxed_slice());
    let mut cache = lock();
    // Another thread may have won the race; prefer the existing entry,
    // but only if it is one this caller would have accepted above.
    match cache.take_hit(&key, &id) {
        Some(hit) => hit,
        None => {
            cache.insert_within_budget(key, id, Arc::clone(&arc));
            arc
        }
    }
}

/// Whether the packing of `data` (as `format` at `rows x cols`) is
/// currently held under a live identity. Tests only.
#[cfg(test)]
fn is_cached(format: Format, data: &WeightBytes, rows: usize, cols: usize) -> bool {
    let Some(id) = data.map_id() else {
        return false;
    };
    lock()
        .entries
        .get(&id.key(format, rows, cols))
        .is_some_and(|e| e.id.matches(&id))
}

/// Bytes the cache currently holds. Diagnostics and tests.
#[cfg(test)]
fn resident_bytes() -> usize {
    lock().resident_bytes
}

/// Empties the cache. Tests only: the cache is process-wide, so a test
/// that asserts about the budget has to start from a known footprint.
#[cfg(test)]
fn clear() {
    let mut cache = lock();
    cache.entries.clear();
    cache.resident_bytes = 0;
}

pub(super) fn get_or_repack_q4k(data: &WeightBytes, rows: usize, cols: usize) -> Arc<[u8]> {
    get_or_repack(Format::Q4Kx8, data.map_id(), rows, cols, || {
        frink_quant::pack_q4_k_matrix_x8(
            data.as_slice(),
            rows,
            cols,
            frink_quant::q4_kx8_interleave(),
        )
    })
}

pub(super) fn get_or_repack_q5k(data: &WeightBytes, rows: usize, cols: usize) -> Arc<[u8]> {
    get_or_repack(Format::Q5Kx8, data.map_id(), rows, cols, || {
        frink_quant::pack_q5_k_matrix_x8(
            data.as_slice(),
            rows,
            cols,
            frink_quant::q5_kx8_interleave(),
        )
    })
}

pub(super) fn get_or_repack_q6k(data: &WeightBytes, rows: usize, cols: usize) -> Arc<[u8]> {
    get_or_repack(Format::Q6Kx8, data.map_id(), rows, cols, || {
        frink_quant::pack_q6_k_matrix_x8(
            data.as_slice(),
            rows,
            cols,
            frink_quant::q6_kx8_interleave(),
        )
    })
}

pub(super) fn get_or_repack_q8x4(data: &WeightBytes, rows: usize, cols: usize) -> Arc<[u8]> {
    get_or_repack(Format::Q8_0x4, data.map_id(), rows, cols, || {
        frink_quant::pack_q8_0_matrix_x4(
            data.as_slice(),
            rows,
            cols,
            frink_quant::q8_0x4_interleave(),
        )
    })
}

pub(super) fn get_or_repack_q4_0x4(data: &WeightBytes, rows: usize, cols: usize) -> Arc<[u8]> {
    get_or_repack(Format::Q4_0x4, data.map_id(), rows, cols, || {
        frink_quant::pack_q4_0_matrix_x4(
            data.as_slice(),
            rows,
            cols,
            frink_quant::q4_0x4_interleave(),
        )
    })
}

/// Whether the `Q8_0x4` packing of `data` is held in the cache. What
/// the `apply_cpu_q8` test below asks after one call.
#[cfg(test)]
pub(super) fn q8x4_is_cached(data: &WeightBytes, rows: usize, cols: usize) -> bool {
    is_cached(Format::Q8_0x4, data, rows, cols)
}

#[cfg(test)]
mod tests;
