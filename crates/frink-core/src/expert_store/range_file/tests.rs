//! Uncached reads: the same bytes as the buffered read at every ragged
//! offset, length and tail, the fallback where a filesystem refuses, and
//! what each way of reading leaves in the file cache.

use super::*;
use std::path::PathBuf;

/// A file under `target/` (a real disk, where `/tmp` may be tmpfs),
/// removed on drop.
struct TempFile(PathBuf);

impl TempFile {
    fn new(tag: &str, bytes: &[u8]) -> Self {
        let exe = std::env::current_exe().expect("the test binary has a path");
        let path = exe.with_file_name(format!("range_file_{tag}-{}.bin", std::process::id()));
        let mut f = File::create(&path).unwrap();
        io::Write::write_all(&mut f, bytes).unwrap();
        f.sync_all().unwrap();
        TempFile(path)
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        std::fs::remove_file(&self.0).ok();
    }
}

fn pattern(len: usize) -> Vec<u8> {
    (0..len)
        .map(|i| (i.wrapping_mul(2_654_435_761) >> 11) as u8)
        .collect()
}

/// Offsets and lengths on, before and after block boundaries, and tails
/// that end at an EOF which is itself off a boundary.
fn ranges(len: usize) -> Vec<(u64, usize)> {
    let mut out = Vec::new();
    for offset in [0, 1, 31, ALIGN - 1, ALIGN, ALIGN + 32, 2 * ALIGN + 17] {
        for n in [0, 1, 32, ALIGN - 1, ALIGN, ALIGN + 1, 2 * ALIGN + 5] {
            out.push((offset as u64, n));
        }
        out.push((offset as u64, len - offset));
    }
    out.push((len as u64 - 1, 1));
    out
}

#[test]
fn an_uncached_read_returns_the_buffered_bytes_at_every_ragged_range() {
    let want = pattern(5 * ALIGN + 777);
    let tmp = TempFile::new("ragged", &want);
    for io in [ExpertIo::Direct, ExpertIo::Cached] {
        let f = RangeFile::open(&tmp.0, io).unwrap();
        for (offset, n) in ranges(want.len()) {
            let mut got = vec![0xAAu8; n];
            f.read_exact_at(&mut got, offset).unwrap();
            let at = offset as usize;
            assert!(got == want[at..at + n], "{io:?} {offset}+{n}");
        }
        let mut past = [0u8; 2];
        let err = f
            .read_exact_at(&mut past, want.len() as u64 - 1)
            .unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::UnexpectedEof, "{io:?}");
    }
}

/// Every read handed to the kernel is aligned in offset, length and
/// address (`O_DIRECT` fails with `EINVAL` otherwise), and a read that
/// comes back short is continued from a block boundary. Checked on every
/// platform, since only Linux would refuse a ragged one.
#[test]
fn every_direct_read_is_aligned_and_a_short_one_is_continued() {
    let file = pattern(6 * ALIGN + 100);
    for most in [usize::MAX, 2 * ALIGN, ALIGN + 512] {
        for (offset, n) in ranges(file.len()) {
            let mut got = vec![0u8; n];
            let whole = read_aligned(
                |buf, at| {
                    assert_eq!(at % ALIGN as u64, 0);
                    assert_eq!(buf.len() % ALIGN, 0);
                    assert_eq!(buf.as_ptr() as usize % ALIGN, 0);
                    let at = (at as usize).min(file.len());
                    let take = buf.len().min(most).min(file.len() - at);
                    buf[..take].copy_from_slice(&file[at..at + take]);
                    Ok(take)
                },
                &mut got,
                offset,
            )
            .unwrap();
            let at = offset as usize;
            assert!(whole, "{offset}+{n} at most {most}");
            assert!(
                got == file[at..at + n],
                "{offset}+{n} at most {most}: wrong bytes"
            );
        }
    }
}

/// A read that stops inside a block cannot be continued aligned: it must
/// be finished by the cached read, never returned half-filled.
#[test]
fn a_read_that_stops_inside_a_block_is_finished_through_the_cache() {
    let want = pattern(3 * ALIGN);
    let tmp = TempFile::new("stalled", &want);
    let f = RangeFile::open(&tmp.0, ExpertIo::Direct).unwrap();
    let mut got = vec![0u8; 2 * ALIGN];
    f.read_with(|_, _| Ok(512), &mut got, 40).unwrap();
    assert!(got == want[40..40 + 2 * ALIGN]);
}

/// A filesystem that refuses direct I/O serves the same bytes, and is
/// not asked again; an I/O error is the caller's, not a refusal.
#[test]
fn a_refusal_falls_back_to_cached_reads_and_an_error_does_not() {
    let want = pattern(3 * ALIGN);
    let tmp = TempFile::new("refused", &want);
    let f = RangeFile::open(&tmp.0, ExpertIo::Direct).unwrap();
    let mut got = vec![0u8; 100];
    #[cfg(unix)]
    {
        let eio = |_: &mut [u8], _: u64| Err(io::Error::from_raw_os_error(libc::EIO));
        let err = f.read_with(eio, &mut got, 50).unwrap_err();
        assert_eq!(err.raw_os_error(), Some(libc::EIO));
        assert!(!f.refused.load(Ordering::Relaxed));
        let einval = |_: &mut [u8], _: u64| Err(io::Error::from_raw_os_error(libc::EINVAL));
        f.read_with(einval, &mut got, 50).unwrap();
        assert!(got == want[50..150]);
        assert!(!f.is_direct(), "a refused file must not be asked again");
    }
    f.read_exact_at(&mut got, 70).unwrap();
    assert!(got == want[70..170]);
}

#[test]
fn an_unknown_io_mode_is_refused_not_defaulted() {
    assert_eq!(parse_io("direct"), Ok(ExpertIo::Direct));
    assert_eq!(parse_io(" cached "), Ok(ExpertIo::Cached));
    for bad in ["", "1", "Direct", "nocache"] {
        assert!(parse_io(bad).is_err(), "{bad:?} accepted");
    }
}

/// Pages of `map` in the file cache.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn pages_cached(map: &memmap2::Mmap) -> (usize, usize) {
    // SAFETY: no arguments beyond a constant name.
    let page = unsafe { libc::sysconf(libc::_SC_PAGESIZE) } as usize;
    let mut state = vec![0u8; map.len().div_ceil(page)];
    // SAFETY: `state` holds one byte per page of the live mapping.
    let rc = unsafe {
        libc::mincore(
            map.as_ptr() as *mut libc::c_void,
            map.len(),
            state.as_mut_ptr().cast(),
        )
    };
    assert_eq!(rc, 0, "mincore: {}", io::Error::last_os_error());
    (state.iter().filter(|s| *s & 1 != 0).count(), state.len())
}

/// Evicts `path`'s clean pages.
#[cfg(any(target_os = "linux", target_os = "macos"))]
fn evict(path: &Path) {
    let file = File::open(path).unwrap();
    #[cfg(target_os = "linux")]
    drop_pages(&file, 0, file.metadata().unwrap().len() as usize);
    #[cfg(target_os = "macos")]
    {
        // SAFETY: a read-only mapping of a file only this test writes.
        let map = unsafe { memmap2::Mmap::map(&file) }.unwrap();
        // SAFETY: the live mapping's own range; it was never written.
        let rc = unsafe {
            libc::msync(
                map.as_ptr() as *mut libc::c_void,
                map.len(),
                libc::MS_INVALIDATE,
            )
        };
        assert_eq!(rc, 0, "msync: {}", io::Error::last_os_error());
    }
}

/// What step 1 of the Magnitude comparison is for: a cached read leaves
/// the file in the page cache, an uncached one leaves nothing, and a page
/// a mapping already faulted in stays there through an uncached read.
/// Skips, saying so, on a filesystem that refuses direct I/O or will not
/// let go of its pages.
#[cfg(any(target_os = "linux", target_os = "macos"))]
#[test]
fn an_uncached_read_leaves_no_pages_in_the_file_cache() {
    let want = pattern(64 * ALIGN);
    let tmp = TempFile::new("pages", &want);
    let file = File::open(&tmp.0).unwrap();
    // SAFETY: a read-only mapping of a file only this test writes.
    let map = unsafe { memmap2::Mmap::map(&file) }.unwrap();
    let direct = RangeFile::open(&tmp.0, ExpertIo::Direct).unwrap();
    let cached = RangeFile::open(&tmp.0, ExpertIo::Cached).unwrap();
    let mut got = vec![0u8; want.len()];

    evict(&tmp.0);
    let (left, pages) = pages_cached(&map);
    if left > 0 || !direct.is_direct() {
        eprintln!("skipped: {left}/{pages} pages stay cached on this filesystem");
        return;
    }
    direct.read_exact_at(&mut got, 0).unwrap();
    assert!(got == want);
    if !direct.is_direct() {
        eprintln!("skipped: this filesystem refuses direct reads");
        return;
    }
    assert_eq!(pages_cached(&map).0, 0, "an uncached read filled the cache");

    // A page faulted in by a mapping is not evicted by reading past it.
    assert_eq!(map[0], want[0]);
    let faulted = pages_cached(&map).0;
    assert!(faulted > 0);
    direct.read_exact_at(&mut got, 0).unwrap();
    assert!(pages_cached(&map).0 >= faulted);

    // The control: the same read through the cache fills it.
    cached.read_exact_at(&mut got, 0).unwrap();
    assert_eq!(pages_cached(&map).0, pages);
}
