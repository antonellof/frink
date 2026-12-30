//! A bounded, lease-protected cache for routed-expert weights: the
//! storage under a MoE checkpoint whose experts do not all fit in RAM
//! (stream cold experts from SSD, keep hot ones resident under one
//! global byte budget).
//!
//! Status: wired into both decode paths as an opt-in
//! (`Decoder::from_gguf_with_expert_cache` for GGUF,
//! `load_kimi_checkpoint_with_expert_cache` for Kimi safetensors, both
//! behind `FRINK_EXPERT_CACHE_BYTES` or `FRINK_SSD_STREAMING=1`, which
//! defaults the cache to 2 GiB), each proven bit-identical to its
//! resident path on the committed fixtures at generous, quarter and
//! smaller-than-one-expert budgets. With neither set, the binaries
//! stream a GGUF that does not fit in memory
//! (`frink_models::expert_fit`) and load any other resident (mmap). Reference clone: `.scratch/ds4`
//! (gitignored).
//!
//! Design:
//!
//! - [`ExpertSource`] abstracts where bytes come from (a file with
//!   positional reads, a shard set, an in-memory test source). The
//!   store never caches a partial expert: one `(layer, expert)` key
//!   maps to one complete byte buffer (gate+up+down and any auxiliary
//!   tensors, concatenated by the source in a layout the consumer
//!   defines).
//! - Two storage modes behind ONE policy. [`ExpertStore::new`] keeps
//!   each entry in its own heap buffer, bounded by bytes.
//!   [`ExpertStore::with_slots`] keeps entries in the fixed slots of a
//!   [`SlotMemory`] pool ([`crate::expert_slab`]: host RAM, or on Apple
//!   silicon one Shared `MTLBuffer` the GPU reads in place), bounded by
//!   slot count. Which entry is evicted, and whether a miss is admitted
//!   at all, is decided by the same code for both.
//! - The policy is hotness first, recency second. With an
//!   [`ExpertHotness`] attached ([`ExpertStore::with_hotness`]), the
//!   victim is the unpinned entry with the lowest score from real
//!   routing selections (the decoder's fades with tokens routed), ties
//!   broken by least recent use, and a miss that is
//!   COLDER than every evictable entry is served without being
//!   admitted, so one cold expert cannot push out a hot one. Without
//!   it every expert reads as equally hot and the policy is plain LRU.
//!   Selections are counted by the caller at routing time, misses
//!   included, which is what keeps an expert that is routed to
//!   constantly but evicted before its second hit from looking cold.
//! - [`ExpertStore::acquire`] returns an [`ExpertLease`]: a cheap `Arc`
//!   handle that *pins* the entry. Eviction skips any entry with an
//!   outstanding lease, so a slot can never be reused while CPU or GPU
//!   work still reads it. This is the slot-reuse-corruption guard,
//!   enforced structurally (an `Arc` with `strong_count > 1` is simply
//!   not freeable), not by convention. [`ExpertStore::acquire_many`]
//!   pins a whole top-k before reading any of it, so a miss on the last
//!   expert cannot evict the first.
//! - When an expert doesn't fit even after evicting every unleased
//!   entry (a cache configured smaller than one decode step's expert
//!   union, or a slot smaller than this expert), `acquire` still
//!   succeeds: the bytes are read and returned as an *uncached*
//!   pass-through lease. Capacity pressure degrades to more I/O, never
//!   to a wrong answer or a deadlock.
//! - Every read runs on the store's reader pool (`readers.rs`,
//!   `FRINK_EXPERT_READERS` threads, started on the first miss), with
//!   positional reads that bypass the OS file cache ([`RangeFile`],
//!   `FRINK_EXPERT_IO`) and outside the store lock. An acquire submits
//!   all of its misses before it waits on any, so the misses of one
//!   top-k are read at once rather than one after another. A reader
//!   only fills a heap buffer; the acquiring thread then places the
//!   reads in key order under the store lock, exactly as a synchronous
//!   load did, so which entry is admitted or evicted does not depend
//!   on which read finished first. A read error is that acquire's
//!   `io::Error`, and nothing is admitted for it.
//! - [`ExpertStore::prefetch`] starts the reads for keys the caller is
//!   about to acquire (right after the router), and returns a
//!   [`Prefetch`]. An acquire of an in-flight key takes the read over
//!   instead of starting a second one; dropping the handle forgets the
//!   reads nobody took. An in-flight read holds no slot, so there is
//!   nothing of it to evict or hand out twice: a slot is claimed and
//!   written only at placement, under the store lock and the pool's
//!   device lock. In-flight prefetch bytes are capped at the budget.
//! - A GPU launch reads the pool as one range ([`ExpertStore::slab`]), and
//!   of it the slots it has pinned. Placement goes on meanwhile, in the
//!   slots nobody has pinned.
//! - The pool has two classes (`readers.rs`). Reads of experts a router
//!   chose go first; [`ExpertStore::prefetch_predicted`]'s guesses start
//!   only when none of those is queued, and leave one reader free. A
//!   guess the router confirms is promoted; one dropped before a reader
//!   started it is cancelled.
//! - [`ExpertStore::warm`] fills empty slots in the background with
//!   experts expected to be used, on a thread apart from the pool and
//!   only while the pool is idle (`warm.rs`).
//! - [`ExpertStore::lock_in_ram`] keeps filled slots out of swap, from a
//!   thread that follows them as they fill (`slot_lock.rs`).
//! - Two concurrent misses on the *same* expert that no prefetch
//!   started may both read it; the first to insert wins and the
//!   loser's buffer becomes that caller's private pass-through copy:
//!   duplicated work under a rare race, never wrong bytes.
//!
//! Bounded work per token: a decode step acquires each layer's top-k
//! once, so it reads at most `top_k` experts per routed layer and
//! admits (and so evicts) at most that many. A prefetch names keys the
//! router already chose, or guesses within their own byte bound; which
//! experts are acquired, placed and evicted never depends on a guess.

use std::collections::HashMap;
use std::io;
use std::marker::PhantomData;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::expert_slab::SlotMemory;

mod bytes;
pub use bytes::ExpertBytes;
use bytes::SlotPool;
mod readers;
pub use readers::{expert_readers_from_env, DEFAULT_EXPERT_READERS, MAX_EXPERT_READERS};
use readers::{PendingRead, Priority, ReadPool};
mod prefetch;
mod run_ahead;
use prefetch::InFlight;
pub use prefetch::{gate_ahead_from_env, Prefetch};
mod range_file;
pub use range_file::{expert_io_from_env, ExpertIo, RangeFile};
mod slot_lock;
mod warm;
mod watch;
pub use watch::{Residents, StoreCounters, StoreWatch};

/// Stable identity of one routed expert within a checkpoint.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ExpertKey {
    pub layer: u32,
    pub expert: u32,
}

/// Where expert bytes come from. Implementations must be cheap to call
/// concurrently (positional reads, not a shared seek cursor): the
/// store's reader threads call [`Self::read_expert`] for different keys
/// at once, which is also why a source must own what it reads from
/// (`'static`).
pub trait ExpertSource: Send + Sync + 'static {
    /// The exact byte length of this expert, or `None` if the key does
    /// not exist. Used for budget accounting *before* reading.
    fn expert_len(&self, key: ExpertKey) -> Option<usize>;

    /// Reads this expert's complete bytes.
    fn read_expert(&self, key: ExpertKey) -> io::Result<Vec<u8>>;
}

/// How hot each expert's ROUTING is, larger being hotter: what the
/// eviction policy ranks by. The unit and how fast old selections fade
/// are the implementor's. Implemented by whoever routes (the decoder's
/// per-layer activation counters), so the store reads the one count
/// the rest of the engine already keeps rather than a second tally of
/// its own that could disagree with it.
pub trait ExpertHotness: Send + Sync {
    fn selections(&self, key: ExpertKey) -> u64;
}

/// A pinned handle to one expert's bytes. While any lease for an entry
/// is alive, the store cannot evict or reuse that entry's memory.
#[derive(Clone)]
pub struct ExpertLease {
    data: Arc<ExpertBytes>,
}

impl ExpertLease {
    pub fn bytes(&self) -> &[u8] {
        &self.data
    }

    /// The shared buffer behind this lease, for building
    /// `WeightBytes::Shared` sub-range views (one per matrix packed
    /// into the expert's combined bytes). Every clone extends the
    /// entry's pin: the store cannot evict while any of these views is
    /// alive.
    pub fn shared_buf(&self) -> Arc<ExpertBytes> {
        Arc::clone(&self.data)
    }

    /// The slot this lease reads, or `None` for heap bytes (heap mode,
    /// or an uncached pass-through).
    pub fn slot(&self) -> Option<u32> {
        self.data.slot_index()
    }
}

/// Whether a miss may be served uncached because the policy ranks it
/// colder than everything it could evict.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Admission {
    /// The hotness policy decides (see the module docs): a miss colder
    /// than every evictable entry is served without admission.
    Ranked,
    /// Admit whenever an unpinned entry can be evicted, however hot it
    /// is. For a caller that can only use bytes that are IN a slot: a
    /// GPU launch that reads a whole slab through one binding has no
    /// way to reach a pass-through's heap copy. A pinned entry is still
    /// never evicted, so with every slot pinned the miss is served
    /// uncached exactly as under `Ranked`, and the caller must check
    /// [`ExpertLease::slot`].
    Required,
    /// Only into a slot nothing holds: evicts nothing. For bytes no step
    /// asked for ([`ExpertStore::warm`]).
    Vacant,
}

/// Where a whole slot pool lies: slot `s` is the `slot_bytes` at
/// `s * slot_bytes`. Given by [`ExpertStore::slab`].
///
/// An address and a length, not a `&[u8]`: reads go on landing in slots
/// nobody has pinned while a launch reads the pinned ones, and a slice over
/// the whole would claim that none does.
#[derive(Clone, Copy)]
pub struct SlabView<'a> {
    base: NonNull<u8>,
    len: usize,
    pub slot_bytes: usize,
    /// [`ExpertStore::slot_memory_kind`] of the pool.
    pub kind: &'static str,
    _pool: PhantomData<&'a ()>,
}

impl<'a> SlabView<'a> {
    /// Slots of a caller's own, outside any store. `None` where they are not
    /// back to back.
    pub fn of(memory: &'a dyn SlotMemory) -> Option<Self> {
        let (slots, slot_bytes) = (memory.geometry().slots, memory.geometry().row_bytes[0]);
        let base = memory.slot_ptr(0);
        let first = base.as_ptr() as usize;
        let len = slots.checked_mul(slot_bytes)?;
        let place = |s: usize| memory.slot_ptr(s as u32).as_ptr() as usize;
        let tiled = (0..slots).all(|s| place(s).checked_sub(first) == Some(s * slot_bytes));
        tiled.then_some(Self {
            base,
            len,
            slot_bytes,
            kind: memory.kind(),
            _pool: PhantomData,
        })
    }

    pub fn slots(&self) -> usize {
        self.len / self.slot_bytes
    }

    /// The first byte and the length of what lies from `offset` on, or
    /// `None` past the end.
    pub fn from(&self, offset: usize) -> Option<(NonNull<u8>, usize)> {
        let len = self.len.checked_sub(offset).filter(|&len| len > 0)?;
        let at = self.base.as_ptr().wrapping_add(offset);
        Some((NonNull::new(at)?, len))
    }
}

/// Monotonic counters, readable at any time without taking the store
/// lock. `resident_bytes` is a gauge (current cache footprint) and
/// `peak_resident_bytes` its high-water mark.
#[derive(Debug, Clone, Copy, Default)]
pub struct ExpertStoreStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    /// Acquires that were not cached and were served as uncached
    /// pass-throughs: the entry was larger than what the budget could
    /// free, or every resident entry was pinned, or the policy refused
    /// to admit it (`refused_admissions` counts that last case alone).
    pub pass_throughs: u64,
    /// Misses the policy declined to admit because every evictable
    /// entry was hotter.
    pub refused_admissions: u64,
    /// Bytes of the reads acquires used, counted when an acquire takes
    /// them. A discarded prefetch's reads are not in it.
    pub bytes_read: u64,
    pub resident_bytes: u64,
    pub peak_resident_bytes: u64,
    /// Reads a [`ExpertStore::prefetch`] started.
    pub prefetched: u64,
    /// Of those, reads an acquire took over (a miss that did not wait
    /// for the whole read).
    pub prefetch_used: u64,
    /// Of those, reads dropped with their [`Prefetch`] untaken.
    pub prefetch_discarded: u64,
    /// Calls of [`ExpertStore::prefetch_predicted`]: each is one extra
    /// router run by the decoder.
    pub predictions: u64,
    /// Reads a [`ExpertStore::prefetch_predicted`] started: guesses at a
    /// layer's routing made before it routed. None of them is in
    /// `prefetched`. Once no handle is left, each is in exactly one of
    /// the next three.
    pub predicted: u64,
    /// Of those, reads an acquire took over: the guess was right.
    pub predicted_used: u64,
    /// Of those, reads a reader had started when the guess was dropped:
    /// I/O for nothing.
    pub predicted_wasted: u64,
    /// Of those, reads dropped before any reader started them: no I/O.
    pub predicted_cancelled: u64,
    /// Experts [`ExpertStore::warm`] put in empty slots. In no other
    /// counter: nobody had asked for them.
    pub warmed: u64,
}

struct Entry {
    data: Arc<ExpertBytes>,
    /// Bytes this entry holds against the budget: its length in heap
    /// mode, one whole slot in slot mode.
    charge: usize,
    /// Monotonic recency stamp; smallest = least recently used. A
    /// stamp per touch is simpler and cheaper than reshuffling a
    /// dedicated LRU list under the same lock, at the cost of an O(n)
    /// scan on eviction: fine for the hundreds-to-low-thousands of
    /// entries a real expert cache holds.
    last_used: u64,
}

struct Inner {
    entries: HashMap<ExpertKey, Entry>,
    resident_bytes: usize,
    peak_resident_bytes: usize,
    clock: u64,
    /// Slot mode only: slots no entry occupies.
    free_slots: Vec<u32>,
    /// Reads a [`Prefetch`] started that no acquire has taken yet. A key
    /// is here or in `entries`, never both at
    /// the start of a read, and an acquire that takes it removes it.
    in_flight: HashMap<ExpertKey, InFlight>,
    /// Sum of the lengths of the reads in `in_flight` that no prediction
    /// started, capped at the budget. Predicted reads are bounded apart
    /// (`ExpertStore::predicted_bytes`).
    in_flight_bytes: usize,
}

/// Where admitted entries live.
enum Storage {
    Heap,
    Slots(Arc<SlotPool>),
}

/// Bytes every live [`ExpertStore`] in this process has committed to
/// holding expert weights.
///
/// This module is the SINGLE holder of the expert byte budget, because
/// on unified memory two budgets are the same RAM counted twice. That
/// rule only bites when something *else* also wants to retain weight
/// bytes, and two things do: `weight_matrix::repack_cache` keeps
/// interleaved copies of matrices it has packed, and subtracts this
/// gauge rather than restating it (see
/// [`crate::host_memory::derived_copy_budget`]); and the Metal weight
/// cache, which charges nothing for a slice of a Metal slot slab
/// because it aliases the slab instead of copying it.
static COMMITTED_EXPERT_BYTES: AtomicU64 = AtomicU64::new(0);

/// Bytes currently committed to expert caches across the process. See
/// [`COMMITTED_EXPERT_BYTES`].
pub fn committed_expert_bytes() -> u64 {
    COMMITTED_EXPERT_BYTES.load(Ordering::Relaxed)
}

/// The bounded cache. See the module docs for the design contract.
pub struct ExpertStore<S: ExpertSource> {
    source: Arc<S>,
    budget_bytes: usize,
    storage: Storage,
    hotness: Option<Arc<dyn ExpertHotness>>,
    inner: Mutex<Inner>,
    /// Reader threads to start, and the pool once the first read
    /// started it. A store that never misses starts none.
    readers: usize,
    pool: OnceLock<ReadPool>,
    hits: AtomicU64,
    misses: AtomicU64,
    evictions: AtomicU64,
    pass_throughs: AtomicU64,
    refused_admissions: AtomicU64,
    bytes_read: AtomicU64,
    prefetched: AtomicU64,
    prefetch_used: AtomicU64,
    prefetch_discarded: AtomicU64,
    predictions: AtomicU64,
    predicted: AtomicU64,
    predicted_used: AtomicU64,
    predicted_wasted: AtomicU64,
    predicted_cancelled: AtomicU64,
    warmed: AtomicU64,
    /// Bytes predicted reads hold or will hold, until claimed or freed.
    predicted_bytes: Arc<AtomicUsize>,
    /// The next [`Prefetch`]'s id.
    next_prefetch: AtomicU64,
    /// See [`ExpertStore::set_gate_ahead`].
    gate_ahead: AtomicBool,
}

impl<S: ExpertSource> Drop for ExpertStore<S> {
    fn drop(&mut self) {
        COMMITTED_EXPERT_BYTES.fetch_sub(self.budget_bytes as u64, Ordering::Relaxed);
    }
}

/// What one miss turns into once its bytes are read.
enum Placement {
    /// Admitted: the entry's bytes, now resident.
    Cached(Arc<ExpertBytes>),
    /// Not admitted: the reader's own copy, gone when its lease drops.
    PassThrough(Vec<u8>),
}

impl<S: ExpertSource> ExpertStore<S> {
    /// Heap mode: each entry its own buffer, `budget_bytes` in total.
    pub fn new(source: S, budget_bytes: usize) -> Self {
        Self::build(source, budget_bytes, Storage::Heap, Vec::new())
    }

    /// Slot mode: entries live in `memory`'s slots, one expert per
    /// slot, and the budget is the pool's size. An expert larger than a
    /// slot is served uncached.
    pub fn with_slots(source: S, memory: Box<dyn SlotMemory>) -> Self {
        let pool = Arc::new(SlotPool::new(memory));
        let budget = pool.slots() * pool.slot_bytes;
        // Popped from the back, so slot 0 is used first.
        let free: Vec<u32> = (0..pool.slots() as u32).rev().collect();
        Self::build(source, budget, Storage::Slots(pool), free)
    }

    fn build(source: S, budget_bytes: usize, storage: Storage, free_slots: Vec<u32>) -> Self {
        COMMITTED_EXPERT_BYTES.fetch_add(budget_bytes as u64, Ordering::Relaxed);
        ExpertStore {
            source: Arc::new(source),
            budget_bytes,
            storage,
            hotness: None,
            inner: Mutex::new(Inner {
                entries: HashMap::new(),
                resident_bytes: 0,
                peak_resident_bytes: 0,
                clock: 0,
                free_slots,
                in_flight: HashMap::new(),
                in_flight_bytes: 0,
            }),
            readers: DEFAULT_EXPERT_READERS,
            pool: OnceLock::new(),
            hits: AtomicU64::new(0),
            misses: AtomicU64::new(0),
            evictions: AtomicU64::new(0),
            pass_throughs: AtomicU64::new(0),
            refused_admissions: AtomicU64::new(0),
            bytes_read: AtomicU64::new(0),
            prefetched: AtomicU64::new(0),
            prefetch_used: AtomicU64::new(0),
            prefetch_discarded: AtomicU64::new(0),
            predictions: AtomicU64::new(0),
            predicted: AtomicU64::new(0),
            predicted_used: AtomicU64::new(0),
            predicted_wasted: AtomicU64::new(0),
            predicted_cancelled: AtomicU64::new(0),
            warmed: AtomicU64::new(0),
            predicted_bytes: Arc::new(AtomicUsize::new(0)),
            next_prefetch: AtomicU64::new(0),
            gate_ahead: AtomicBool::new(false),
        }
    }

    /// Reads at most `readers` misses at once (at least one), in place
    /// of [`DEFAULT_EXPERT_READERS`]. The pool starts on the first read,
    /// so this is free before it.
    pub fn with_readers(mut self, readers: usize) -> Self {
        self.readers = readers.max(1);
        self.pool = OnceLock::new();
        self
    }

    /// Reader threads running: 0 before the first miss.
    pub fn readers_running(&self) -> usize {
        self.pool.get().map_or(0, ReadPool::readers)
    }

    fn pool(&self) -> &ReadPool {
        self.pool.get_or_init(|| ReadPool::spawn(self.readers))
    }

    /// Starts reading `key` on the pool into `read`: the one way any
    /// read starts, for an acquire and a prefetch alike.
    fn start_read(&self, key: ExpertKey, read: &Arc<PendingRead>, priority: Priority) {
        let source = Arc::clone(&self.source);
        self.pool()
            .submit(read, priority, move || source.read_expert(key));
    }

    /// Ranks eviction by `hotness` (see the module docs). Without it
    /// the policy is plain LRU.
    pub fn with_hotness(mut self, hotness: Arc<dyn ExpertHotness>) -> Self {
        self.hotness = Some(hotness);
        self
    }

    /// Asks whoever decodes through this store to predict each layer's
    /// experts a layer early ([`Self::prefetch_predicted`]). Off unless
    /// `FRINK_EXPERT_GATE_AHEAD=1` ([`gate_ahead_from_env`]).
    pub fn set_gate_ahead(&self, on: bool) {
        self.gate_ahead.store(on, Ordering::Relaxed);
    }

    pub fn gate_ahead(&self) -> bool {
        self.gate_ahead.load(Ordering::Relaxed)
    }

    pub fn budget_bytes(&self) -> usize {
        self.budget_bytes
    }

    /// Slots in the pool, or `None` in heap mode.
    pub fn slot_count(&self) -> Option<usize> {
        match &self.storage {
            Storage::Heap => None,
            Storage::Slots(pool) => Some(pool.slots()),
        }
    }

    /// Where the slots live (`"host"`, `"metal"`), or `None` in heap
    /// mode.
    pub fn slot_memory_kind(&self) -> Option<&'static str> {
        match &self.storage {
            Storage::Heap => None,
            Storage::Slots(pool) => Some(pool.kind),
        }
    }

    pub fn stats(&self) -> ExpertStoreStats {
        let (resident, peak) = {
            let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            (
                inner.resident_bytes as u64,
                inner.peak_resident_bytes as u64,
            )
        };
        ExpertStoreStats {
            hits: self.hits.load(Ordering::Relaxed),
            misses: self.misses.load(Ordering::Relaxed),
            evictions: self.evictions.load(Ordering::Relaxed),
            pass_throughs: self.pass_throughs.load(Ordering::Relaxed),
            refused_admissions: self.refused_admissions.load(Ordering::Relaxed),
            bytes_read: self.bytes_read.load(Ordering::Relaxed),
            resident_bytes: resident,
            peak_resident_bytes: peak,
            prefetched: self.prefetched.load(Ordering::Relaxed),
            prefetch_used: self.prefetch_used.load(Ordering::Relaxed),
            prefetch_discarded: self.prefetch_discarded.load(Ordering::Relaxed),
            predictions: self.predictions.load(Ordering::Relaxed),
            predicted: self.predicted.load(Ordering::Relaxed),
            predicted_used: self.predicted_used.load(Ordering::Relaxed),
            predicted_wasted: self.predicted_wasted.load(Ordering::Relaxed),
            predicted_cancelled: self.predicted_cancelled.load(Ordering::Relaxed),
            warmed: self.warmed.load(Ordering::Relaxed),
        }
    }

    /// The whole slot pool as one range, or `None` in heap mode (or for a
    /// pool whose slots are not back to back, which no
    /// [`crate::expert_slab::SlotSlab`] is).
    ///
    /// This is how a GPU launch reads many streamed experts through ONE
    /// binding: the packed MoE kernels index `plane + id * stride`, and
    /// with the slab as the plane and the slot size as the stride, a
    /// slot index is an expert index.
    ///
    /// A launch may read exactly the slots whose [`ExpertLease`]s its
    /// caller holds until its command buffer has completed. Those are
    /// never written: a write goes to a slot off the free list, and an
    /// entry's slot returns there only once the store holds its last `Arc`
    /// ([`Self::victim`]). A lease exists only for an entry whose slot was
    /// written whole, so a launch sees no write in progress either. Every
    /// other slot may be written at any time, launch or no launch.
    pub fn slab(&self) -> Option<SlabView<'_>> {
        let Storage::Slots(pool) = &self.storage else {
            return None;
        };
        let (base, len) = pool.span()?;
        Some(SlabView {
            base,
            len,
            slot_bytes: pool.slot_bytes,
            kind: pool.kind,
            _pool: PhantomData,
        })
    }

    /// True when `key` is cached right now. For tests and reports.
    pub fn is_resident(&self, key: ExpertKey) -> bool {
        self.inner
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .entries
            .contains_key(&key)
    }

    /// True when every key of `keys` is cached right now, so reading
    /// any of them ahead would read nothing.
    pub fn all_resident(&self, keys: impl IntoIterator<Item = ExpertKey>) -> bool {
        let inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
        keys.into_iter().all(|k| inner.entries.contains_key(&k))
    }

    /// Returns a pinned lease on `key`'s bytes, reading them from the
    /// source on a miss. Never blocks waiting for other leases to be
    /// released: if the entry cannot be cached right now, the bytes are
    /// returned uncached (see module docs).
    pub fn acquire(&self, key: ExpertKey) -> io::Result<ExpertLease> {
        let mut leases = self.acquire_many(&[key])?;
        Ok(leases.pop().expect("one key, one lease"))
    }

    /// Leases for every key, `out[i]` being `keys[i]`'s, all pinned at
    /// once: hits are pinned before any miss is read, so admitting a
    /// later miss can never evict an earlier key of the same batch. A
    /// key repeated in `keys` is read once and shares one lease.
    pub fn acquire_many(&self, keys: &[ExpertKey]) -> io::Result<Vec<ExpertLease>> {
        self.acquire_many_with(keys, Admission::Ranked)
    }

    /// [`Self::acquire_many`] under an explicit [`Admission`].
    pub fn acquire_many_with(
        &self,
        keys: &[ExpertKey],
        admission: Admission,
    ) -> io::Result<Vec<ExpertLease>> {
        let mut out: Vec<Option<ExpertLease>> = vec![None; keys.len()];
        // Indices of the first occurrence of each missed key, and the
        // reads a prefetch already started for some of them.
        let mut missed: Vec<usize> = Vec::new();
        let mut reads: Vec<(usize, Arc<PendingRead>)> = Vec::new();
        {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            for (i, key) in keys.iter().enumerate() {
                if keys[..i].contains(key) {
                    continue; // resolved from its first occurrence below
                }
                inner.clock += 1;
                let clock = inner.clock;
                if let Some(entry) = inner.entries.get_mut(key) {
                    entry.last_used = clock;
                    self.hits.fetch_add(1, Ordering::Relaxed);
                    out[i] = Some(ExpertLease {
                        data: Arc::clone(&entry.data),
                    });
                } else if let Some(flight) = inner.in_flight.remove(key) {
                    if flight.predicted {
                        self.predicted_used.fetch_add(1, Ordering::Relaxed);
                    } else {
                        inner.in_flight_bytes -= flight.len;
                        self.prefetch_used.fetch_add(1, Ordering::Relaxed);
                    }
                    reads.push((i, flight.read));
                } else {
                    missed.push(i);
                }
            }
        }

        // Every miss is submitted before any is waited on, so a top-k's
        // reads run at once on the pool, outside the lock. They are then
        // taken in key order, which keeps the first error, and the
        // placement below, what a one-at-a-time load gave.
        self.misses
            .fetch_add((reads.len() + missed.len()) as u64, Ordering::Relaxed);
        // A guess nobody confirmed until now is waited on like any miss.
        for (_, read) in &reads {
            self.pool().promote(read);
        }
        reads.extend(missed.iter().map(|&i| {
            let read = PendingRead::new(None);
            self.start_read(keys[i], &read, Priority::Demand);
            (i, read)
        }));
        reads.sort_unstable_by_key(|&(i, _)| i);
        let mut read: Vec<(usize, Vec<u8>)> = Vec::with_capacity(reads.len());
        for (i, pending) in reads {
            let data = pending.wait()?;
            self.bytes_read
                .fetch_add(data.len() as u64, Ordering::Relaxed);
            read.push((i, data));
        }

        if !read.is_empty() {
            let mut inner = self.inner.lock().unwrap_or_else(|p| p.into_inner());
            for (i, data) in read {
                let lease = match self.place(&mut inner, keys[i], data, admission) {
                    Placement::Cached(data) => ExpertLease { data },
                    Placement::PassThrough(data) => {
                        self.pass_throughs.fetch_add(1, Ordering::Relaxed);
                        ExpertLease {
                            data: Arc::new(ExpertBytes::from(data)),
                        }
                    }
                };
                out[i] = Some(lease);
            }
        }

        for i in 0..keys.len() {
            if out[i].is_none() {
                let first = keys[..i]
                    .iter()
                    .position(|k| *k == keys[i])
                    .expect("an unresolved index is a repeat of an earlier key");
                out[i] = out[first].clone();
            }
        }
        Ok(out
            .into_iter()
            .map(|l| l.expect("every key resolved"))
            .collect())
    }

    fn selections(&self, key: ExpertKey) -> u64 {
        self.hotness.as_ref().map_or(0, |h| h.selections(key))
    }

    /// The entry the policy would evict to admit `candidate`, or `None`
    /// when nothing may go: every entry is pinned, or (under
    /// [`Admission::Ranked`]) every evictable entry is hotter than
    /// `candidate` (counted as a refusal), or under
    /// [`Admission::Vacant`].
    fn victim(
        &self,
        inner: &Inner,
        candidate: ExpertKey,
        admission: Admission,
    ) -> Option<ExpertKey> {
        if admission == Admission::Vacant {
            return None;
        }
        let (key, hot) = inner
            .entries
            .iter()
            .filter(|(_, e)| Arc::strong_count(&e.data) == 1)
            .map(|(k, e)| (*k, (self.selections(*k), e.last_used)))
            .min_by_key(|(_, rank)| *rank)
            .map(|(k, (hot, _))| (k, hot))?;
        if admission == Admission::Ranked && hot > self.selections(candidate) {
            self.refused_admissions.fetch_add(1, Ordering::Relaxed);
            return None;
        }
        Some(key)
    }

    fn evict(&self, inner: &mut Inner, key: ExpertKey) {
        let e = inner.entries.remove(&key).expect("victim key just found");
        inner.resident_bytes -= e.charge;
        if let Some(slot) = e.data.slot_index() {
            // The map held the only `Arc` (the victim filter), so no
            // reader can see this slot any more.
            inner.free_slots.push(slot);
        }
        self.evictions.fetch_add(1, Ordering::Relaxed);
    }

    /// Admits `key` under the lock, or says why not.
    fn place(
        &self,
        inner: &mut Inner,
        key: ExpertKey,
        mut data: Vec<u8>,
        admission: Admission,
    ) -> Placement {
        // Someone else may have inserted this key while we read: use
        // theirs (exactly one cached copy); our read is the rare-race
        // duplicate the module docs describe. Already counted as a
        // miss, so no hit is recorded here.
        if let Some(entry) = inner.entries.get(&key) {
            return Placement::Cached(Arc::clone(&entry.data));
        }
        let size = data.len();
        let (bytes, charge) = match &self.storage {
            Storage::Heap => {
                if size > self.budget_bytes {
                    return Placement::PassThrough(data);
                }
                while inner.resident_bytes + size > self.budget_bytes {
                    match self.victim(inner, key, admission) {
                        Some(v) => self.evict(inner, v),
                        None => return Placement::PassThrough(data),
                    }
                }
                (Arc::new(ExpertBytes::from(data)), size)
            }
            Storage::Slots(pool) => {
                if size > pool.slot_bytes {
                    return Placement::PassThrough(data);
                }
                if inner.free_slots.is_empty() {
                    match self.victim(inner, key, admission) {
                        Some(v) => self.evict(inner, v),
                        None => return Placement::PassThrough(data),
                    }
                }
                let device = pool.device.lock().unwrap_or_else(|p| p.into_inner());
                let slot = inner.free_slots.pop().expect("a slot was just freed");
                // A slot is written whole: the padding replaces whatever
                // the previous occupant left past this expert's end.
                data.resize(pool.slot_bytes, 0);
                let written = pool.write(device, slot, &data);
                data.truncate(size);
                if let Err(e) = written {
                    eprintln!("frink: expert slot write failed, serving uncached: {e}");
                    inner.free_slots.push(slot);
                    return Placement::PassThrough(data);
                }
                (
                    Arc::new(ExpertBytes::slot(Arc::clone(pool), slot, size)),
                    pool.slot_bytes,
                )
            }
        };
        inner.clock += 1;
        let clock = inner.clock;
        inner.resident_bytes += charge;
        inner.peak_resident_bytes = inner.peak_resident_bytes.max(inner.resident_bytes);
        inner.entries.insert(
            key,
            Entry {
                data: Arc::clone(&bytes),
                charge,
                last_used: clock,
            },
        );
        Placement::Cached(bytes)
    }
}

mod file_source;
pub use file_source::FileRangeSource;

#[cfg(test)]
mod tests;

#[cfg(test)]
mod async_tests;

#[cfg(test)]
mod policy_tests;

#[cfg(test)]
mod run_ahead_tests;
#[cfg(test)]
mod warm_tests;
