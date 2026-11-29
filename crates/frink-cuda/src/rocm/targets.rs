//! The AMD architectures frink compiles for. Any other is refused.
//!
//! RDNA GPUs run HIP code as wave32 and CDNA (Instinct) as wave64. Both
//! are served by one kernel body: every `frink-cuda` kernel reduces over
//! a logical warp of 32 lanes and passes that width to each shuffle
//! (`crate::warp`, llama.cpp's `WARP_SIZE` and `warp_reduce_sum<width>`),
//! so on wave64 two logical warps share a wavefront and neither reads
//! the other's lanes. `wave` is the hardware's width: the device must
//! report it when it opens (`crate::drv::hip`), and the HIP prelude
//! fails the compile when the compiler's disagrees
//! (`crate::rocm::prelude`). The families follow llama.cpp's
//! `GGML_CUDA_CC_*` table (`ggml/src/ggml-cuda/common.cuh:69-101`).

/// One `gfx` target.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AmdArch {
    /// The LLVM target, as `hipDeviceProp_t::gcnArchName` reports it
    /// before its `:feature` suffixes.
    pub gfx: &'static str,
    /// The product family, for messages.
    pub family: &'static str,
    /// Lanes per wavefront under HIP's default.
    pub wave: u32,
}

/// Every architecture frink compiles for. RDNA2 is the oldest RDNA: it
/// is the first with `dp4a`, and the oldest ROCm still lists. CDNA2
/// (gfx90a) is the oldest Instinct here; MI100 (gfx908) is not listed.
pub const ARCHS: &[AmdArch] = &[
    AmdArch {
        gfx: "gfx1030",
        family: "RDNA2 (RX 6800/6900)",
        wave: 32,
    },
    AmdArch {
        gfx: "gfx1100",
        family: "RDNA3 (RX 7900)",
        wave: 32,
    },
    AmdArch {
        gfx: "gfx1101",
        family: "RDNA3 (RX 7800/7700)",
        wave: 32,
    },
    AmdArch {
        gfx: "gfx1102",
        family: "RDNA3 (RX 7600)",
        wave: 32,
    },
    AmdArch {
        gfx: "gfx1150",
        family: "RDNA3.5 (Radeon 890M, Strix Point)",
        wave: 32,
    },
    AmdArch {
        gfx: "gfx1151",
        family: "RDNA3.5 (Radeon 8060S, Strix Halo)",
        wave: 32,
    },
    AmdArch {
        gfx: "gfx1200",
        family: "RDNA4 (RX 9060)",
        wave: 32,
    },
    AmdArch {
        gfx: "gfx1201",
        family: "RDNA4 (RX 9070)",
        wave: 32,
    },
    AmdArch {
        gfx: "gfx90a",
        family: "CDNA2 (MI210/MI250)",
        wave: 64,
    },
    AmdArch {
        gfx: "gfx942",
        family: "CDNA3 (MI300)",
        wave: 64,
    },
    AmdArch {
        gfx: "gfx950",
        family: "CDNA4 (MI350/MI355)",
        wave: 64,
    },
];

/// An architecture frink does not compile for.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
#[error(
    "{0} is not an architecture frink compiles for: RDNA2-4 (gfx1030, gfx110x, gfx115x, \
     gfx120x) and CDNA2-4 (gfx90a, gfx942, gfx950) are"
)]
pub struct ArchRefused(pub String);

/// The entry for `gcn_arch_name`, which may carry feature suffixes
/// (`gfx1100:sramecc-:xnack-`), or the refusal naming it.
pub fn lookup(gcn_arch_name: &str) -> Result<&'static AmdArch, ArchRefused> {
    let gfx = gcn_arch_name.split(':').next().unwrap_or("").trim();
    ARCHS
        .iter()
        .find(|a| a.gfx == gfx)
        .ok_or_else(|| ArchRefused(gfx.to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// RDNA at wave32 and CDNA at wave64: the logical warp of 32 tiles
    /// both, which is what lets one kernel body serve them.
    #[test]
    fn rdna_is_wave32_cdna_is_wave64_and_the_logical_warp_tiles_both() {
        for a in ARCHS {
            let want = if a.family.starts_with("CDNA") { 64 } else { 32 };
            assert_eq!(a.wave, want, "{} ({})", a.gfx, a.family);
            assert!(
                (a.wave as usize).is_multiple_of(crate::warp::WARP_SIZE),
                "{}",
                a.gfx
            );
        }
        assert_eq!(ARCHS.iter().filter(|a| a.wave == 64).count(), 3);
        assert!(ARCHS.len() >= 11);
    }

    #[test]
    fn feature_suffixes_are_ignored_and_a_refusal_names_the_target() {
        assert_eq!(lookup("gfx1100:sramecc-:xnack-").unwrap().gfx, "gfx1100");
        assert_eq!(
            lookup("gfx1151").unwrap().family,
            "RDNA3.5 (Radeon 8060S, Strix Halo)"
        );
        let mi300 = lookup("gfx942:sramecc+:xnack-").unwrap();
        assert_eq!((mi300.gfx, mi300.wave), ("gfx942", 64));
        // MI100 (CDNA1) is not in the table.
        let err = lookup("gfx908:sramecc+").unwrap_err();
        assert_eq!(err, ArchRefused("gfx908".into()));
        assert!(err.to_string().contains("gfx942"), "{err}");
        assert!(lookup("gfx803").is_err());
    }

    #[test]
    fn every_target_is_listed_once() {
        let mut g: Vec<&str> = ARCHS.iter().map(|a| a.gfx).collect();
        g.sort_unstable();
        let n = g.len();
        g.dedup();
        assert_eq!(g.len(), n);
    }
}
