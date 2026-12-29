//! What the host is, how much memory it has free, and whether a model fits.
//!
//! Lives here rather than in a binary because both `frink-cli` and
//! `frink-server` need the same answer, and two copies of a
//! platform probe drift.

/// Bytes a new allocation can reasonably expect to get.
///
/// On macOS this counts free plus INACTIVE pages, because inactive
/// pages are reclaimable and counting only free ones understates what
/// is available by many gigabytes on a machine that has been up for a
/// while. On Linux it is `MemAvailable`, which the kernel computes for
/// exactly this question. `None` when the platform will not say, which
/// callers must treat as "unknown", never as zero.
pub fn available_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    {
        let out = std::process::Command::new("vm_stat").output().ok()?;
        if !out.status.success() {
            return None;
        }
        parse_vm_stat(&String::from_utf8_lossy(&out.stdout))
    }
    #[cfg(target_os = "linux")]
    {
        let text = std::fs::read_to_string("/proc/meminfo").ok()?;
        text.lines()
            .find(|l| l.starts_with("MemAvailable:"))
            .and_then(|l| l.split_whitespace().nth(1)?.parse::<u64>().ok())
            .map(|kb| kb * 1024)
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// One `sysctl` value as text, or `None` where there is none.
#[cfg(target_os = "macos")]
fn sysctl(name: &str) -> Option<String> {
    let out = std::process::Command::new("sysctl")
        .args(["-n", name])
        .output()
        .ok()?;
    let text = String::from_utf8_lossy(&out.stdout).trim().to_string();
    (out.status.success() && !text.is_empty()).then_some(text)
}

/// The memory this machine has, used or not.
pub fn total_bytes() -> Option<u64> {
    #[cfg(target_os = "macos")]
    return sysctl("hw.memsize")?.parse().ok();
    #[cfg(not(target_os = "macos"))]
    crate::residency::host_phys_ram_bytes()
}

/// The processor's own name, as its maker writes it.
pub fn processor_name() -> Option<String> {
    #[cfg(target_os = "macos")]
    return sysctl("machdep.cpu.brand_string");
    #[cfg(not(target_os = "macos"))]
    parse_cpuinfo_name(&std::fs::read_to_string("/proc/cpuinfo").ok()?)
}

#[cfg(any(not(target_os = "macos"), test))]
fn parse_cpuinfo_name(cpuinfo: &str) -> Option<String> {
    let line = cpuinfo.lines().find(|l| l.starts_with("model name"))?;
    let name = line.split_once(':')?.1.trim();
    (!name.is_empty()).then(|| name.to_string())
}

/// Bytes this user may still write to the disk that holds `path`.
#[cfg(unix)]
pub fn free_disk_bytes(path: &std::path::Path) -> Option<u64> {
    use std::os::unix::ffi::OsStrExt;
    let path = std::ffi::CString::new(path.as_os_str().as_bytes()).ok()?;
    let mut stat = std::mem::MaybeUninit::<libc::statvfs>::uninit();
    // SAFETY: `path` is NUL-terminated and `stat` is writable room for the
    // one struct the call fills. It is read only when the call says it did.
    let stat = unsafe {
        if libc::statvfs(path.as_ptr(), stat.as_mut_ptr()) != 0 {
            return None;
        }
        stat.assume_init()
    };
    // The two fields are 32 bits wide on some systems.
    #[allow(clippy::unnecessary_cast)]
    (stat.f_bavail as u64).checked_mul(stat.f_frsize as u64)
}

#[cfg(not(unix))]
pub fn free_disk_bytes(_path: &std::path::Path) -> Option<u64> {
    None
}

/// Free plus inactive pages from `vm_stat` output, in bytes.
pub fn parse_vm_stat(text: &str) -> Option<u64> {
    let page = text
        .lines()
        .next()?
        .split("page size of ")
        .nth(1)?
        .split(' ')
        .next()?
        .parse::<u64>()
        .ok()?;
    let field = |name: &str| -> Option<u64> {
        text.lines()
            .find(|l| l.starts_with(name))
            .and_then(|l| l.split(':').nth(1))
            .and_then(|v| v.trim().trim_end_matches('.').parse::<u64>().ok())
    };
    Some((field("Pages free")? + field("Pages inactive")?) * page)
}

/// Bytes to leave for everything that is not weights: the KV cache,
/// activations, and the pages of the checkpoint not yet touched.
///
/// Named here rather than at the call site because two consumers
/// subtract it, `frink_models::expert_fit` and
/// [`derived_copy_budget`], and two spellings of one headroom is this
/// repo's dominant defect shape.
pub const FIT_HEADROOM_BYTES: u64 = 4 * 1024 * 1024 * 1024;

/// One in this many usable bytes may be spent on retained *derived*
/// copies of weights that are already resident.
///
/// A share, not a byte count: the budget itself is derived from a live
/// probe of the host, so it shrinks on a small machine instead of being
/// a number somebody picked once and nobody revisited.
///
/// A quarter, because a repacked matrix is a second copy of weights the
/// process has already mapped: spending more of what is left than the
/// weights themselves could plausibly want is how a cache turns into
/// the reason a model stops fitting.
const DERIVED_COPY_SHARE: u64 = 4;

/// Bytes a process-wide cache of DERIVED copies of already-resident
/// weights may retain -- today, `weight_matrix::repack_cache`, which
/// holds the interleaved (`repacked`) form of matrices the GEMV kernels
/// read.
///
/// Three properties, and each one is why this function exists rather
/// than a constant next to that cache:
///
/// 1. **It is derived, not restated.** The byte figure comes from
///    [`available_bytes`] at the moment the cache first needs one.
/// 2. **It subtracts the expert budget instead of competing with it.**
///    `expert_store` is the SINGLE holder of the expert byte budget,
///    because on unified memory two budgets are the same RAM counted
///    twice. `committed_bytes`
///    ([`crate::expert_store::committed_expert_bytes`]) comes out of
///    the pool BEFORE the share is taken, so the two numbers are one
///    subtraction rather than two opinions.
/// 3. **It can be zero.** A host under `headroom + committed` yields
///    zero, and a zero budget means nothing is retained -- the
///    behaviour before the repack cache existed, which is the
///    memory-constrained case being expressible rather than merely
///    smaller.
///
/// `available` of `None` means the platform would not say, and that
/// resolves to **zero**, the opposite of `expert_fit`'s answer to the
/// same unknown. The asymmetry is deliberate: guessing wrong there puts
/// a user on a slow path, guessing wrong here retains unbounded copies
/// of a checkpoint. Slow and correct beats unbounded.
pub fn derived_copy_budget(
    available: Option<u64>,
    headroom_bytes: u64,
    committed_bytes: u64,
) -> u64 {
    let Some(available) = available else {
        return 0;
    };
    available
        .saturating_sub(headroom_bytes)
        .saturating_sub(committed_bytes)
        / DERIVED_COPY_SHARE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_processor_is_named_by_its_first_core() {
        let two =
            "processor\t: 0\nmodel name\t: Some CPU @ 3 GHz\nprocessor\t: 1\nmodel name\t: other\n";
        assert_eq!(parse_cpuinfo_name(two).as_deref(), Some("Some CPU @ 3 GHz"));
        assert_eq!(parse_cpuinfo_name("processor\t: 0\nmodel name\t:\n"), None);
    }

    #[cfg(unix)]
    #[test]
    fn a_disk_is_measured_and_a_path_that_is_not_there_is_not() {
        let here = free_disk_bytes(std::path::Path::new(".")).expect("the build's own disk");
        assert!(here > 1 << 20, "{here}");
        assert_eq!(
            free_disk_bytes(std::path::Path::new("/no/such/place")),
            None
        );
    }

    #[cfg(any(target_os = "macos", target_os = "linux"))]
    #[test]
    fn what_is_available_is_part_of_what_there_is() {
        let total = total_bytes().expect("a size");
        assert!(total >= available_bytes().expect("a share of it"));
    }

    const GB: u64 = 1024 * 1024 * 1024;

    /// The expert budget comes out of the pool BEFORE the derived-copy
    /// share is taken. `expert_store` is the single holder of the expert
    /// byte budget, and on unified memory a repacked byte and an expert
    /// byte are the same RAM: if this subtraction is dropped, the two
    /// budgets are one pool counted twice.
    ///
    /// Sabotage: remove the `committed_bytes` subtraction and the second
    /// assertion goes red.
    #[test]
    fn the_expert_budget_is_subtracted_before_the_derived_copy_share() {
        // 32 GiB, 4 GiB headroom, nothing committed: a quarter of 28.
        assert_eq!(
            derived_copy_budget(Some(32 * GB), 4 * GB, 0),
            7 * GB,
            "a quarter of what is usable"
        );
        // The same host with a 20 GiB expert cache has 8 GiB usable.
        assert_eq!(
            derived_copy_budget(Some(32 * GB), 4 * GB, 20 * GB),
            2 * GB,
            "the expert budget must come out of the pool first"
        );
    }

    /// Zero is reachable, and it has to be: it is how the memory-
    /// constrained case is expressed rather than merely made smaller.
    /// A zero budget retains nothing, which is the behaviour before the
    /// repack cache existed.
    #[test]
    fn a_host_with_no_room_left_gets_a_zero_budget() {
        assert_eq!(derived_copy_budget(Some(4 * GB), 4 * GB, 0), 0, "no slack");
        assert_eq!(
            derived_copy_budget(Some(32 * GB), 4 * GB, 100 * GB),
            0,
            "committed more than exists: saturates to zero, never wraps"
        );
    }

    /// The opposite of `expert_fit`'s answer to the same unknown, on
    /// purpose: guessing wrong there is slow, guessing wrong here is
    /// unbounded.
    #[test]
    fn an_unknown_amount_of_memory_retains_nothing() {
        assert_eq!(derived_copy_budget(None, 4 * GB, 0), 0);
    }

    #[test]
    fn vm_stat_counts_reclaimable_pages_not_just_free_ones() {
        let sample = "Mach Virtual Memory Statistics: (page size of 16384 bytes)\n\
                      Pages free:                          100000.\n\
                      Pages active:                        900000.\n\
                      Pages inactive:                       50000.\n";
        // (100000 + 50000) * 16384
        assert_eq!(parse_vm_stat(sample), Some(150_000 * 16_384));
    }
}
