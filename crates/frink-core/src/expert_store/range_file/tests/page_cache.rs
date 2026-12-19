//! Which pages of a file are in core, for the tests that hold expert
//! streaming to what it leaves there. `frink-models`'s
//! `tests/metal_expert_pages.rs` compiles this same file by path.

use std::fs::File;
use std::io;

/// For each VM page of `map`, a live mapping of a file, whether the file
/// cache holds it.
pub fn pages_cached(map: &[u8]) -> Vec<bool> {
    let mut state = vec![0u8; map.len().div_ceil(page_size())];
    // SAFETY: `state` holds one byte per page of the live mapping.
    let rc = unsafe {
        libc::mincore(
            map.as_ptr() as *mut libc::c_void,
            map.len(),
            state.as_mut_ptr().cast(),
        )
    };
    assert_eq!(rc, 0, "mincore: {}", io::Error::last_os_error());
    state.iter().map(|s| s & 1 != 0).collect()
}

pub fn page_size() -> usize {
    // SAFETY: no arguments beyond a constant name.
    unsafe { libc::sysconf(libc::_SC_PAGESIZE) as usize }
}

/// Evicts the clean pages of `file`, which `map` maps whole.
pub fn evict(file: &File, map: &[u8]) {
    #[cfg(target_os = "linux")]
    {
        use std::os::fd::AsRawFd;
        let len = map.len() as libc::off_t;
        // SAFETY: advice on an open descriptor; it touches no memory.
        unsafe { libc::posix_fadvise(file.as_raw_fd(), 0, len, libc::POSIX_FADV_DONTNEED) };
    }
    #[cfg(target_os = "macos")]
    {
        let _ = file;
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
