//! llama.cpp's `--load-mode`: whether weights stay mapped from their file
//! or are read into memory of their own, and whether they are locked in
//! RAM.
//!
//! The mode is applied to one tensor at a time, where a loader keeps it
//! ([`place`]), and not when a file is opened: a file is opened more than
//! once per load, for its metadata too. A streamed expert never comes
//! here, so it is neither copied nor locked, as llama.cpp leaves its lazy
//! tensors. The expert store's slots, where the ones in use are kept, are
//! locked unless a mode without a lock is asked for
//! ([`LoadMode::locks_expert_slots`]).
//!
//! Locking the file alone would miss the bytes the CPU computes from, so
//! the packings of `weight_matrix::repack_cache` and the matrices widened
//! to f32 are locked too. A lock the OS refuses is a warning, as upstream.

use std::io;
use std::ops::Range;
use std::ptr::NonNull;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};

use memmap2::{Mmap, MmapMut};

/// The variable `-lm` / `--load-mode` sets.
pub const LOAD_MODE_ENV: &str = "FRINK_LOAD_MODE";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum LoadMode {
    /// What [`Self::Mmap`] is: every host frink runs on can map.
    #[default]
    Auto,
    /// Read into memory of its own.
    None,
    Mmap,
    /// [`Self::None`], locked.
    Mlock,
    /// [`Self::Mmap`], locked.
    MmapMlock,
}

impl LoadMode {
    pub fn parse(value: &str) -> Result<Self, String> {
        Ok(match value {
            "auto" => Self::Auto,
            "none" => Self::None,
            "mmap" => Self::Mmap,
            "mlock" => Self::Mlock,
            "mmap+mlock" => Self::MmapMlock,
            "dio" => {
                return Err(
                    "frink does not load a model with direct I/O. Use none, which \
                            also reads it into memory of its own"
                        .to_string(),
                )
            }
            _ => return Err("expected auto, none, mmap, mlock or mmap+mlock".to_string()),
        })
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::None => "none",
            Self::Mmap => "mmap",
            Self::Mlock => "mlock",
            Self::MmapMlock => "mmap+mlock",
        }
    }

    /// The mode of this process, from [`LOAD_MODE_ENV`].
    pub fn from_env() -> Result<Self, String> {
        match std::env::var(LOAD_MODE_ENV) {
            Ok(v) => Self::parse(&v).map_err(|e| format!("{LOAD_MODE_ENV}={v}: {e}")),
            Err(_) => Ok(Self::Auto),
        }
    }

    fn maps(self) -> bool {
        matches!(self, Self::Auto | Self::Mmap | Self::MmapMlock)
    }

    fn locks(self) -> bool {
        matches!(self, Self::Mlock | Self::MmapMlock)
    }

    /// Whether the slots of streamed experts are locked. Unasked too:
    /// they are the cache of a model that does not fit, and swapped out
    /// they cost the read they are there to save.
    pub fn locks_expert_slots(self) -> bool {
        self == Self::Auto || self.locks()
    }
}

/// The bytes a loader keeps for a tensor at `range` of `file`: those, or a
/// private page-aligned copy, locked if `mode` says so.
pub fn place(
    mode: LoadMode,
    file: Arc<Mmap>,
    range: Range<usize>,
) -> io::Result<(Arc<Mmap>, Range<usize>)> {
    let (map, range) = if mode.maps() || range.is_empty() {
        (file, range)
    } else {
        let mut own = MmapMut::map_anon(range.len())?;
        own.copy_from_slice(&file[range.clone()]);
        (Arc::new(own.make_read_only()?), 0..range.len())
    };
    if mode.locks() {
        lock(&map[range.clone()]);
    }
    Ok((map, range))
}

/// Whether this process locks its weights, asked once: the packings are
/// made long after the load.
pub(crate) fn locks_weights() -> bool {
    static LOCKS: OnceLock<bool> = OnceLock::new();
    *LOCKS.get_or_init(|| LoadMode::from_env().is_ok_and(LoadMode::locks))
}

/// Locks a matrix that was widened to f32 as it was loaded.
pub fn hold_widened(mode: LoadMode, data: &[f32]) {
    if mode.locks() {
        // SAFETY: an f32 has no padding, and the view covers exactly
        // `data`, whose borrow outlives it.
        let bytes = unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), std::mem::size_of_val(data))
        };
        lock(bytes);
    }
}

static LOCKED: AtomicUsize = AtomicUsize::new(0);

/// Weight bytes the OS agreed to lock, less those unlocked since.
pub fn locked_bytes() -> usize {
    LOCKED.load(Ordering::Relaxed)
}

/// Locks the pages under `bytes`. Dropping a mapping unlocks its pages.
/// Returns whether the OS agreed; the first refusal is printed.
pub(crate) fn lock(bytes: &[u8]) -> bool {
    let agreed = lock_at(NonNull::from(bytes).cast(), bytes.len());
    if agreed {
        LOCKED.fetch_add(bytes.len(), Ordering::Relaxed);
    }
    agreed
}

/// [`lock`] for memory other threads may be writing, which nothing here
/// reads. Not in [`locked_bytes`].
pub(crate) fn lock_at(start: NonNull<u8>, len: usize) -> bool {
    let Err(e) = os::lock(start.as_ptr() as usize, len) else {
        return true;
    };
    static SAID: AtomicBool = AtomicBool::new(false);
    if !SAID.swap(true, Ordering::Relaxed) {
        eprintln!(
            "frink: warning: could not lock {len} bytes of weights in RAM, after {}: {e}. \
             The model runs, and may be swapped out. Raise the limit (ulimit -l)",
            locked_bytes()
        );
    }
    false
}

/// Undoes [`lock`] for heap memory about to be freed, which the allocator
/// may keep.
pub(crate) fn unlock(bytes: &[u8]) {
    unlock_at(NonNull::from(bytes).cast(), bytes.len());
    LOCKED.fetch_sub(bytes.len(), Ordering::Relaxed);
}

/// Undoes [`lock_at`].
pub(crate) fn unlock_at(start: NonNull<u8>, len: usize) {
    os::unlock(start.as_ptr() as usize, len);
}

#[cfg(unix)]
mod os {
    use std::io;

    fn page() -> usize {
        // SAFETY: reads a constant of the system.
        usize::try_from(unsafe { libc::sysconf(libc::_SC_PAGESIZE) }).unwrap_or(4096)
    }

    pub(super) fn lock(start: usize, len: usize) -> io::Result<()> {
        if len == 0 {
            return Ok(());
        }
        let from = start / page() * page();
        // SAFETY: an address is all it takes: locking changes no contents,
        // and pages that are not mapped are an error.
        match unsafe { libc::mlock(from as *const _, start + len - from) } {
            0 => Ok(()),
            _ => Err(io::Error::last_os_error()),
        }
    }

    /// Only the pages the range fills: one at either end may hold bytes of
    /// another locked matrix.
    pub(super) fn unlock(start: usize, len: usize) {
        let from = start.div_ceil(page()) * page();
        let to = (start + len) / page() * page();
        if from < to {
            // SAFETY: as in `lock`, on whole pages inside the range.
            unsafe { libc::munlock(from as *const _, to - from) };
        }
    }
}

#[cfg(not(unix))]
mod os {
    use std::io;

    pub(super) fn lock(_: usize, _: usize) -> io::Result<()> {
        Err(io::ErrorKind::Unsupported.into())
    }

    pub(super) fn unlock(_: usize, _: usize) {}
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn llama_cpps_modes_parse_and_direct_io_is_refused_by_name() {
        for mode in ["auto", "none", "mmap", "mlock", "mmap+mlock"] {
            assert_eq!(LoadMode::parse(mode).unwrap().name(), mode);
        }
        assert!(LoadMode::parse("dio").unwrap_err().contains("direct I/O"));
        assert!(LoadMode::parse("MMAP").unwrap_err().contains("expected"));
    }

    /// `none` and `mlock` keep a copy, the mapped modes the file, and all
    /// of them the same bytes.
    #[test]
    fn a_mode_decides_where_a_tensor_lives_and_not_what_it_holds() {
        let mut file = MmapMut::map_anon(40_000).unwrap();
        for (i, b) in file.iter_mut().enumerate() {
            *b = (i % 251) as u8;
        }
        let file = Arc::new(file.make_read_only().unwrap());
        let range = 33..39_001;
        for (mode, mapped) in [
            (LoadMode::Auto, true),
            (LoadMode::Mmap, true),
            (LoadMode::MmapMlock, true),
            (LoadMode::None, false),
            (LoadMode::Mlock, false),
        ] {
            let (map, at) = place(mode, Arc::clone(&file), range.clone()).unwrap();
            assert_eq!(Arc::ptr_eq(&map, &file), mapped, "{mode:?}");
            assert_eq!(map[at.clone()], file[range.clone()], "{mode:?}");
            assert!(mapped || at.start == 0, "{mode:?}");
        }
    }
}
