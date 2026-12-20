//! [`RangeFile`]: the positional reads every file-backed
//! [`ExpertSource`](super::ExpertSource) makes, past the OS file cache.
//!
//! A buffered read leaves a second copy of the expert in the page cache,
//! which competes with the slot slab for the RAM the model is already
//! short of. So reads go through a second descriptor that bypasses it:
//! `O_DIRECT` on Linux, `F_NOCACHE` (read-ahead off) on macOS. A direct
//! read must start, end and land on a block boundary, and a GGUF tensor
//! starts on 32 bytes, so [`read_aligned`] reads the enclosing aligned
//! span into an aligned scratch buffer and copies the range out.
//!
//! Where the filesystem refuses (tmpfs, some network and FUSE mounts, a
//! block size above [`ALIGN`]), the file is read through the cache from
//! then on. On Linux each read's pages are dropped after it, and the
//! descriptor has read-ahead off ([`no_read_ahead`]), or the pages the
//! kernel read past the range would stay. The bytes are the same
//! whichever way they came.
//!
//! A page some mapping of the same file has already faulted in stays
//! cached: neither flag evicts it. `docs/plans/out-of-core-moe.md` says
//! what that means for the loader's mapping.

use std::fs::File;
use std::io;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};

/// What a direct read's offset, length and buffer are multiples of:
/// macOS's largest page (below which `F_NOCACHE` goes through the cache
/// for the ragged ends), and on Linux 4 KiB, a multiple of the logical
/// block size of any disk with sectors of 512 to 4096 bytes.
#[cfg(target_os = "macos")]
const ALIGN: usize = 16384;
#[cfg(not(target_os = "macos"))]
const ALIGN: usize = 4096;

/// How expert bytes are read from disk (`FRINK_EXPERT_IO`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum ExpertIo {
    /// Past the OS file cache, or through it where the filesystem
    /// refuses.
    #[default]
    Direct,
    /// Through the OS file cache, keeping the pages.
    Cached,
}

/// `FRINK_EXPERT_IO`, read once by whoever opens a source. Unset is
/// [`ExpertIo::Direct`]; an unknown value is refused.
pub fn expert_io_from_env() -> Result<ExpertIo, String> {
    match std::env::var("FRINK_EXPERT_IO") {
        Err(std::env::VarError::NotPresent) => Ok(ExpertIo::default()),
        Err(e) => Err(format!("FRINK_EXPERT_IO: {e}")),
        Ok(v) => parse_io(&v),
    }
}

fn parse_io(v: &str) -> Result<ExpertIo, String> {
    match v.trim() {
        "direct" => Ok(ExpertIo::Direct),
        "cached" => Ok(ExpertIo::Cached),
        _ => Err(format!("FRINK_EXPERT_IO={v:?} is not `direct` or `cached`")),
    }
}

/// One checkpoint file, read by range.
pub struct RangeFile {
    cached: File,
    /// The descriptor that bypasses the file cache; `None` when asked
    /// for cached reads, or when opening one was refused.
    direct: Option<File>,
    /// Direct reads were asked for and this filesystem refused one:
    /// every read since goes through `cached`, dropping its pages.
    refused: AtomicBool,
    /// Without positional reads, seek and read are one critical section.
    #[cfg(not(unix))]
    seek_lock: std::sync::Mutex<()>,
}

impl RangeFile {
    pub fn open(path: &Path, io: ExpertIo) -> io::Result<Self> {
        let cached = File::open(path)?;
        // Only a fallback then, so none of its pages are wanted.
        #[cfg(target_os = "linux")]
        if io == ExpertIo::Direct {
            no_read_ahead(&cached);
        }
        let (direct, refused) = match io {
            ExpertIo::Cached => (None, false),
            ExpertIo::Direct => match open_direct(path) {
                Ok(f) => (Some(f), false),
                Err(e) if refuses_direct(&e) => (None, true),
                Err(e) => return Err(e),
            },
        };
        Ok(RangeFile {
            cached,
            direct,
            refused: AtomicBool::new(refused),
            #[cfg(not(unix))]
            seek_lock: std::sync::Mutex::new(()),
        })
    }

    /// Whether the next read bypasses the file cache.
    pub fn is_direct(&self) -> bool {
        self.direct.is_some() && !self.refused.load(Ordering::Relaxed)
    }

    /// Fills `dst` from `offset`, or fails as `read_exact` does.
    pub fn read_exact_at(&self, dst: &mut [u8], offset: u64) -> io::Result<()> {
        match &self.direct {
            Some(file) if self.is_direct() => {
                self.read_with(|buf, at| read_at(file, buf, at), dst, offset)
            }
            _ => self.read_cached(dst, offset),
        }
    }

    /// [`Self::read_exact_at`] over `direct`, the one uncached
    /// positional read, so a test can stand in a filesystem that refuses.
    fn read_with(
        &self,
        direct: impl FnMut(&mut [u8], u64) -> io::Result<usize>,
        dst: &mut [u8],
        offset: u64,
    ) -> io::Result<()> {
        match read_aligned(direct, dst, offset) {
            Ok(true) => Ok(()),
            // The file ended, or the read stopped off a block boundary:
            // the cached read serves the bytes or names the error.
            Ok(false) => self.read_cached(dst, offset),
            Err(e) if refuses_direct(&e) => {
                if !self.refused.swap(true, Ordering::Relaxed) {
                    eprintln!(
                        "frink: this filesystem refuses uncached reads ({e}); reading \
                         experts through the file cache"
                    );
                }
                self.read_cached(dst, offset)
            }
            Err(e) => Err(e),
        }
    }

    fn read_cached(&self, dst: &mut [u8], offset: u64) -> io::Result<()> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.cached.read_exact_at(dst, offset)?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Read, Seek, SeekFrom};
            let _guard = self.seek_lock.lock().unwrap_or_else(|p| p.into_inner());
            let mut f = &self.cached;
            f.seek(SeekFrom::Start(offset))?;
            f.read_exact(dst)?;
        }
        #[cfg(target_os = "linux")]
        if self.refused.load(Ordering::Relaxed) {
            drop_pages(&self.cached, offset, dst.len());
        }
        Ok(())
    }

    /// Reads `segments`, each `(index into files, offset, len)`, and
    /// concatenates them: one expert's matrices, in its layout's order.
    pub fn read_segments(
        files: &[RangeFile],
        segments: &[(usize, u64, usize)],
    ) -> io::Result<Vec<u8>> {
        let total: usize = segments.iter().map(|&(_, _, len)| len).sum();
        let mut buf = vec![0u8; total];
        let mut rest = buf.as_mut_slice();
        for &(file, offset, len) in segments {
            let (dst, tail) = rest.split_at_mut(len);
            if len > 0 {
                files[file].read_exact_at(dst, offset)?;
            }
            rest = tail;
        }
        Ok(buf)
    }
}

/// The aligned span that holds `len` bytes at `offset`: its start and
/// its length, or `None` past the end of the address space.
fn enclosing(offset: u64, len: usize) -> Option<(u64, usize)> {
    let align = ALIGN as u64;
    let start = offset - offset % align;
    let end = offset
        .checked_add(u64::try_from(len).ok()?)?
        .checked_next_multiple_of(align)?;
    Some((start, usize::try_from(end - start).ok()?))
}

/// Fills `dst` from `offset` with reads whose offset, length and buffer
/// are multiples of [`ALIGN`]. `Ok(false)` when `read` stopped before
/// the range was whole and no aligned read can continue it; `dst` is
/// then untouched.
fn read_aligned(
    mut read: impl FnMut(&mut [u8], u64) -> io::Result<usize>,
    dst: &mut [u8],
    offset: u64,
) -> io::Result<bool> {
    let too_long = || io::Error::new(io::ErrorKind::InvalidInput, "expert range overflows");
    let (start, span) = enclosing(offset, dst.len()).ok_or_else(too_long)?;
    let head = (offset - start) as usize;
    let need = head + dst.len();
    let mut raw = vec![0u8; span.checked_add(ALIGN).ok_or_else(too_long)?];
    let pad = raw.as_ptr().align_offset(ALIGN);
    let buf = &mut raw[pad..pad + span];
    let mut filled = 0;
    while filled < need {
        let got = match read(&mut buf[filled..], start + filled as u64) {
            Ok(n) => filled + n,
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(e),
        };
        if got >= need {
            break;
        }
        // Short of the range: go on from the last whole block.
        let whole = got - got % ALIGN;
        if whole <= filled {
            return Ok(false);
        }
        filled = whole;
    }
    dst.copy_from_slice(&buf[head..need]);
    Ok(true)
}

/// Whether `e` says this file cannot be read past the cache, rather
/// than that the read failed.
fn refuses_direct(e: &io::Error) -> bool {
    #[cfg(unix)]
    {
        matches!(
            e.raw_os_error(),
            Some(libc::EINVAL) | Some(libc::ENOTSUP) | Some(libc::ENOTTY)
        )
    }
    #[cfg(not(unix))]
    {
        e.kind() == io::ErrorKind::Unsupported
    }
}

#[cfg(unix)]
fn read_at(file: &File, buf: &mut [u8], offset: u64) -> io::Result<usize> {
    std::os::unix::fs::FileExt::read_at(file, buf, offset)
}

#[cfg(not(unix))]
fn read_at(_: &File, _: &mut [u8], _: u64) -> io::Result<usize> {
    Err(io::ErrorKind::Unsupported.into())
}

#[cfg(target_os = "linux")]
fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::unix::fs::OpenOptionsExt;
    std::fs::OpenOptions::new()
        .read(true)
        .custom_flags(libc::O_DIRECT)
        .open(path)
}

#[cfg(target_os = "macos")]
fn open_direct(path: &Path) -> io::Result<File> {
    use std::os::fd::AsRawFd;
    let file = File::open(path)?;
    for (flag, value) in [(libc::F_NOCACHE, 1), (libc::F_RDAHEAD, 0)] {
        // SAFETY: both commands take an int and set a flag on a
        // descriptor `file` owns and keeps open across the call.
        if unsafe { libc::fcntl(file.as_raw_fd(), flag, value) } == -1 {
            return Err(io::Error::last_os_error());
        }
    }
    Ok(file)
}

#[cfg(not(any(target_os = "linux", target_os = "macos")))]
fn open_direct(_: &Path) -> io::Result<File> {
    #[cfg(unix)]
    return Err(io::Error::from_raw_os_error(libc::ENOTSUP));
    #[cfg(not(unix))]
    return Err(io::ErrorKind::Unsupported.into());
}

/// Turns read-ahead off for `file`: a cached read then brings in the
/// pages it asks for and no others, still in requests as large as the
/// device takes (`force_page_cache_ra` in Linux's `mm/readahead.c`).
/// Advice: a refusal costs cache, never bytes.
#[cfg(target_os = "linux")]
fn no_read_ahead(file: &File) {
    use std::os::fd::AsRawFd;
    // SAFETY: advice on a descriptor `file` keeps open across the call;
    // it reads and writes no memory of this process.
    unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, 0, libc::POSIX_FADV_RANDOM) };
}

/// Asks the kernel to forget the pages a cached read of this range
/// filled. Advice: a refusal costs cache, never bytes.
#[cfg(target_os = "linux")]
fn drop_pages(file: &File, offset: u64, len: usize) {
    use std::os::fd::AsRawFd;
    let Some((start, span)) = enclosing(offset, len) else {
        return;
    };
    let (Ok(start), Ok(span)) = (libc::off_t::try_from(start), libc::off_t::try_from(span)) else {
        return;
    };
    // SAFETY: advice on a descriptor `file` keeps open across the call;
    // it reads and writes no memory of this process.
    unsafe { libc::posix_fadvise(file.as_raw_fd(), start, span, libc::POSIX_FADV_DONTNEED) };
}

#[cfg(test)]
mod tests;
