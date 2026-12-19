//! Uncached reads: the same bytes as the buffered read at every ragged
//! offset, length and tail, the fallback where a filesystem refuses, and
//! what each way of reading leaves in the file cache.

use super::*;
use std::path::PathBuf;

#[cfg(any(target_os = "linux", target_os = "macos"))]
mod page_cache;
#[cfg(any(target_os = "linux", target_os = "macos"))]
use page_cache::{evict, pages_cached};

/// A file under `target/` (a real disk, where `/tmp` may be tmpfs),
/// removed on drop. In a hidden directory, which Spotlight does not
/// index: on macOS it reads the first and last MiB of a new file through
/// the page cache (#893, #935).
struct TempFile(PathBuf);

impl TempFile {
    fn new(tag: &str, bytes: &[u8]) -> Self {
        let exe = std::env::current_exe().expect("the test binary has a path");
        let dir = exe.with_file_name(".unindexed");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join(format!("range_file_{tag}-{}.bin", std::process::id()));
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

    evict(&file, &map);
    let pages = pages_cached(&map).len();
    let cached_now = || pages_cached(&map).into_iter().filter(|&c| c).count();
    let left = cached_now();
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
    assert_eq!(cached_now(), 0, "an uncached read filled the cache");

    // A page faulted in by a mapping is not evicted by reading past it.
    assert_eq!(map[0], want[0]);
    let faulted = cached_now();
    assert!(faulted > 0);
    direct.read_exact_at(&mut got, 0).unwrap();
    assert!(cached_now() >= faulted);

    // The control: the same read through the cache fills it.
    cached.read_exact_at(&mut got, 0).unwrap();
    assert_eq!(cached_now(), pages);
}

/// Where Linux refuses `O_DIRECT`, a run of small reads leaves no page
/// behind either: not its own, and none the kernel read ahead.
/// Skips, saying so, where the pages cannot be evicted.
#[cfg(target_os = "linux")]
#[test]
fn a_refused_file_keeps_no_page_of_what_is_read() {
    let want = pattern(256 * ALIGN);
    let tmp = TempFile::new("refused-pages", &want);
    let file = File::open(&tmp.0).unwrap();
    // SAFETY: a read-only mapping of a file only this test writes.
    let map = unsafe { memmap2::Mmap::map(&file) }.unwrap();
    let f = RangeFile::open(&tmp.0, ExpertIo::Direct).unwrap();
    evict(&file, &map);
    if pages_cached(&map).contains(&true) {
        eprintln!("skipped: pages stay cached on this filesystem");
        return;
    }
    let refuse = |_: &mut [u8], _: u64| Err(io::Error::from_raw_os_error(libc::EINVAL));
    for start in [0, 40 * ALIGN, 100 * ALIGN + 64] {
        for row in 0..100 {
            let (mut got, at) = ([0u8; 128], start + row * 128);
            f.read_with(refuse, &mut got, at as u64).unwrap();
            assert!(got == want[at..at + 128]);
        }
    }
    let cached = pages_cached(&map);
    let left: Vec<usize> = (0..cached.len()).filter(|&p| cached[p]).collect();
    assert!(
        left.is_empty(),
        "pages in core after refused reads: {left:?}"
    );
}
