//! Which bytes of a mapped checkpoint the GPU sees, and the lookup from
//! a weight slice to the `MTLBuffer` and offset that alias it.
//!
//! # Why not the whole file
//!
//! A no-copy `MTLBuffer` is resident as a unit: the first command buffer
//! that binds it makes every page under it resident, whatever the
//! kernels read. One buffer over a whole checkpoint is the cheapest
//! thing to do for a model that fits, and it defeats expert streaming,
//! whose experts sit in the same file and are read past the page cache
//! into slots of their own (`frink_core::expert_store`, #406). Nor can a
//! file longer than `MTLDevice.maxBufferLength` be wrapped at all.
//!
//! So the loader says what each tensor is for: [`register_weight_tensor`]
//! for one the GPU may bind, [`note_streamed_tensor`] for one whose bytes
//! only the expert store reads. [`plan_regions`] turns a file's lists
//! into page-rounded ranges, one buffer each:
//!
//! - nothing streamed and the file fits one buffer: the whole file, as
//!   llama.cpp maps it;
//! - otherwise the registered tensors only, those whose pages touch
//!   sharing a buffer while it stays within `maxBufferLength`. A tensor
//!   never straddles two buffers, because a kernel binds one.
//!
//! A page that holds the end of a resident tensor and the start of a
//! streamed one is mapped with the resident one: pages are what can be
//! wrapped. [`WeightMmapStats::shared_pages`] counts them.
//!
//! Buffers are built at the first lookup, when the loader has named
//! every tensor, so they need no closing call a loader could forget.
//! Each split of a multi-file GGUF is a mapping of its own here.

use std::collections::HashMap;
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use memmap2::Mmap;
use objc2::rc::Retained;
use objc2::runtime::ProtocolObject;
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

/// VM page size a no-copy buffer is aligned to. Apple Silicon uses
/// 16 KiB pages; Intel Macs use 4 KiB. Over-aligning is never wrong (a
/// 16 KiB boundary is also a 4 KiB boundary); under-aligning makes
/// `newBufferWithBytesNoCopy` return nil, and the tensor is copied.
#[cfg(target_arch = "aarch64")]
const VM_PAGE: usize = 16384;
#[cfg(not(target_arch = "aarch64"))]
const VM_PAGE: usize = 4096;

/// Host bytes one `MTLBuffer` aliases: a page-rounded range of a mapped
/// checkpoint, or an expert slot slab.
pub(crate) struct AliasRegion {
    /// Declared before `_mmap`: fields drop in order, so the buffer is
    /// released while the pages it wraps are still mapped.
    pub(crate) buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    /// The mapping under `buffer`, held for as long as any weight aliases
    /// it. `None` for a region whose memory `buffer` itself owns
    /// ([`crate::expert_slab`]), where retaining the buffer is the
    /// keepalive.
    _mmap: Option<Arc<Mmap>>,
    base_ptr: usize,
    len: usize,
}

// SAFETY: the buffer is created once and never resized, and compute
// kernels only read it; `_mmap` is an immutable file mapping. A slab's
// bytes are written by the host under the expert store's rule that no
// launch reads a slot being written. Threads that share this each build
// their own command buffers.
unsafe impl Send for AliasRegion {}
// SAFETY: as above.
unsafe impl Sync for AliasRegion {}

impl AliasRegion {
    /// True when the buffer owns its bytes (a slab), false for a mapping.
    pub(crate) fn is_owned(&self) -> bool {
        self._mmap.is_none()
    }

    fn offset_of(&self, start: usize, end: usize) -> Option<usize> {
        (start >= self.base_ptr && end <= self.base_ptr + self.len).then(|| start - self.base_ptr)
    }
}

/// One mapped checkpoint file.
struct MappedFile {
    mmap: Arc<Mmap>,
    /// Byte ranges of the file the GPU may bind.
    tensors: Vec<Range<usize>>,
    /// Byte ranges only the expert store reads.
    streamed: Vec<Range<usize>>,
    /// `None` until a lookup needs them, and again when a range named
    /// later changes the answer. An alias already handed out keeps its
    /// own region, so replanning never takes a buffer from a launch.
    regions: Option<Vec<Arc<AliasRegion>>>,
}

#[derive(Default)]
struct Aliases {
    /// By the mapping's address, which its `Arc` keeps from being reused.
    files: HashMap<usize, MappedFile>,
    /// By the address of the buffer's contents.
    owned: HashMap<usize, Arc<AliasRegion>>,
}

static ALIASES: Mutex<Option<Aliases>> = Mutex::new(None);

fn with_aliases<T>(f: impl FnOnce(&mut Aliases) -> T) -> T {
    let mut guard: MutexGuard<'_, Option<Aliases>> =
        ALIASES.lock().unwrap_or_else(|p| p.into_inner());
    f(guard.get_or_insert_with(Aliases::default))
}

/// Says the GPU may bind `range` of `mmap`, so a weight slice inside it
/// aliases the file instead of being copied. Naming a range twice is
/// harmless. The loader calls this for every matrix it leaves mapped.
pub fn register_weight_tensor(mmap: &Arc<Mmap>, range: Range<usize>) {
    note(mmap, range, |file| &mut file.tensors);
}

/// Says `range` of `mmap` is streamed: the expert store reads it from
/// the file, and no launch binds it. Its pages are then left out of what
/// Metal makes resident, except those a registered tensor shares.
pub fn note_streamed_tensor(mmap: &Arc<Mmap>, range: Range<usize>) {
    note(mmap, range, |file| &mut file.streamed);
}

fn note(
    mmap: &Arc<Mmap>,
    range: Range<usize>,
    list: impl FnOnce(&mut MappedFile) -> &mut Vec<Range<usize>>,
) {
    assert!(
        range.start <= range.end && range.end <= mmap.len(),
        "tensor {range:?} outside its {}-byte mapping",
        mmap.len()
    );
    if range.is_empty() {
        return;
    }
    with_aliases(|a| {
        let file = a
            .files
            .entry(mmap.as_ptr() as usize)
            .or_insert_with(|| MappedFile {
                mmap: Arc::clone(mmap),
                tensors: Vec::new(),
                streamed: Vec::new(),
                regions: None,
            });
        let list = list(file);
        if !list.contains(&range) {
            list.push(range);
            file.regions = None;
        }
    });
}

/// What one mapped file comes to on the device.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WeightMmapStats {
    /// No-copy buffers over the file.
    pub buffers: usize,
    /// Bytes under them, page-rounded; a page in two buffers counts twice.
    pub mapped_bytes: usize,
    /// Pages under them that also hold bytes of a streamed tensor.
    pub shared_pages: usize,
}

/// [`WeightMmapStats`] of `mmap`, or `None` before its first lookup.
pub fn weight_mmap_stats(mmap: &Arc<Mmap>) -> Option<WeightMmapStats> {
    with_aliases(|a| {
        let file = a.files.get(&(mmap.as_ptr() as usize))?;
        let base = file.mmap.as_ptr() as usize;
        let ranges: Vec<Range<usize>> = file
            .regions
            .as_ref()?
            .iter()
            .map(|r| r.base_ptr - base..r.base_ptr - base + r.len)
            .collect();
        Some(stats_of(&ranges, &file.streamed))
    })
}

fn stats_of(ranges: &[Range<usize>], streamed: &[Range<usize>]) -> WeightMmapStats {
    let mut shared: Vec<usize> = Vec::new();
    for r in ranges {
        for s in streamed {
            let (from, to) = (r.start.max(s.start), r.end.min(s.end));
            if from < to {
                shared.extend(from / VM_PAGE..to.div_ceil(VM_PAGE));
            }
        }
    }
    shared.sort_unstable();
    shared.dedup();
    WeightMmapStats {
        buffers: ranges.len(),
        mapped_bytes: ranges.iter().map(Range::len).sum(),
        shared_pages: shared.len(),
    }
}

/// The page-rounded ranges of a `len`-byte file to wrap, and the tensors
/// longer than one buffer may be, which nothing can alias.
fn plan_regions(
    len: usize,
    tensors: &[Range<usize>],
    streamed: &[Range<usize>],
    max_buffer: usize,
) -> (Vec<Range<usize>>, Vec<Range<usize>>) {
    let up = |n: usize| n.div_ceil(VM_PAGE) * VM_PAGE;
    let whole = 0..up(len);
    if streamed.is_empty() && whole.len() <= max_buffer {
        return (vec![whole], Vec::new());
    }
    let mut sorted = tensors.to_vec();
    sorted.sort_unstable_by_key(|r| (r.start, r.end));
    let mut regions: Vec<Range<usize>> = Vec::new();
    let mut too_long = Vec::new();
    for t in sorted {
        let pages = t.start / VM_PAGE * VM_PAGE..up(t.end);
        if pages.len() > max_buffer {
            too_long.push(t);
            continue;
        }
        match regions.last_mut() {
            Some(last)
                if pages.start <= last.end
                    && pages.end.max(last.end) - last.start <= max_buffer =>
            {
                last.end = last.end.max(pages.end);
            }
            _ => regions.push(pages),
        }
    }
    (regions, too_long)
}

/// A test's ceiling on one buffer's length, below the device's.
static BUFFER_LIMIT: AtomicUsize = AtomicUsize::new(usize::MAX);

/// Caps the length of a checkpoint buffer at `bytes` for files not yet
/// looked up, so a test can split a small file the way a file over
/// `maxBufferLength` (tens of gigabytes) is split.
#[doc(hidden)]
pub fn limit_weight_buffer_length(bytes: usize) {
    BUFFER_LIMIT.store(bytes, Ordering::Relaxed);
}

impl MappedFile {
    fn contains(&self, start: usize, end: usize) -> bool {
        let base = self.mmap.as_ptr() as usize;
        start >= base && end <= base + self.mmap.len()
    }

    fn regions(&mut self, device: &ProtocolObject<dyn MTLDevice>) -> &[Arc<AliasRegion>] {
        if self.regions.is_none() {
            self.regions = Some(self.wrap(device));
        }
        self.regions.as_deref().unwrap_or_default()
    }

    fn wrap(&self, device: &ProtocolObject<dyn MTLDevice>) -> Vec<Arc<AliasRegion>> {
        let max = device
            .maxBufferLength()
            .min(BUFFER_LIMIT.load(Ordering::Relaxed));
        let (ranges, too_long) = plan_regions(self.mmap.len(), &self.tensors, &self.streamed, max);
        let mut regions = Vec::with_capacity(ranges.len());
        for r in &ranges {
            match wrap_range(device, &self.mmap, r) {
                Some(region) => regions.push(Arc::new(region)),
                None => eprintln!(
                    "frink: Metal would not map bytes {r:?} of the checkpoint; the tensors \
                     there are copied instead"
                ),
            }
        }
        for t in &too_long {
            eprintln!(
                "frink: the tensor at bytes {t:?} is longer than Metal's largest buffer \
                 ({max} bytes), so it cannot be mapped"
            );
        }
        if !self.streamed.is_empty() || ranges.len() > 1 {
            let s = stats_of(&ranges, &self.streamed);
            eprintln!(
                "frink: Metal maps {} of the file's {} bytes in {} buffers; {} pages are \
                 shared with streamed experts",
                s.mapped_bytes,
                self.mmap.len(),
                s.buffers,
                s.shared_pages
            );
        }
        regions
    }
}

/// One no-copy buffer over the page-aligned `range` of `mmap`.
fn wrap_range(
    device: &ProtocolObject<dyn MTLDevice>,
    mmap: &Arc<Mmap>,
    range: &Range<usize>,
) -> Option<AliasRegion> {
    let base_ptr = mmap.as_ptr() as usize + range.start;
    // SAFETY: `mmap` maps a file from offset 0, so its address is
    // page-aligned, and `range` is whole pages of it: its end is at most
    // the file length rounded up to a page, and the kernel maps the
    // file's last page whole. The region built below holds `mmap` beside
    // the buffer and drops the buffer first, so the pages outlive it. The
    // mapping is read-only and weights are bound read-only. No
    // deallocator: Metal never frees these pages.
    let buffer = unsafe {
        device.newBufferWithBytesNoCopy_length_options_deallocator(
            NonNull::new(base_ptr as *mut std::ffi::c_void)?,
            range.len(),
            MTLResourceOptions::StorageModeShared,
            None,
        )
    }?;
    Some(AliasRegion {
        buffer,
        _mmap: Some(Arc::clone(mmap)),
        base_ptr,
        len: range.len(),
    })
}

/// Registers a Shared buffer the process allocated (an expert slot
/// slab) so a weight slice inside its contents aliases it exactly as a
/// slice inside a mapped checkpoint does: no copy, and no bytes charged
/// to the weight cache. On unified memory that is what keeps the slab's
/// bytes counted once, by the expert store that owns them.
pub(crate) fn register_owned_region(
    buffer: Retained<ProtocolObject<dyn MTLBuffer>>,
    base_ptr: usize,
    len: usize,
) {
    let region = Arc::new(AliasRegion {
        buffer,
        _mmap: None,
        base_ptr,
        len,
    });
    with_aliases(|a| a.owned.insert(base_ptr, region));
}

/// Undoes [`register_owned_region`], and drops the process-wide weight
/// cache's aliases of it so they stop retaining the region's buffer.
/// A thread-local mirror may still hold an alias until its thread
/// exits; that keeps the memory allocated (so its address cannot be
/// handed to anything else) and is never served for other bytes.
pub(crate) fn unregister_owned_region(base_ptr: usize) {
    if let Some(region) = with_aliases(|a| a.owned.remove(&base_ptr)) {
        crate::gpu::forget_aliases_of(&region);
    }
}

/// The region `weights` lies in and its offset there, or `None` for
/// bytes nothing registered: an owned slice, or a mapped tensor no
/// loader named.
pub(crate) fn find_alias(
    device: &ProtocolObject<dyn MTLDevice>,
    weights: &[u8],
) -> Option<(Arc<AliasRegion>, usize)> {
    let start = weights.as_ptr() as usize;
    let end = start + weights.len();
    let within = |r: &Arc<AliasRegion>| Some((Arc::clone(r), r.offset_of(start, end)?));
    with_aliases(|a| {
        if let Some(hit) = a.owned.values().find_map(within) {
            return Some(hit);
        }
        let file = a.files.values_mut().find(|f| f.contains(start, end))?;
        file.regions(device).iter().find_map(within)
    })
}

#[cfg(test)]
mod tests;
