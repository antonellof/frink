//! Runtime hardware capability detection: probe once, report a plain
//! struct, and let every performance-relevant decision (thread pool
//! width, SIMD kernel selection, GPU residency) derive from the
//! *detected* machine rather than being hardcoded. Frink
//! today only has a CPU execution path, so `HardwareProfile::detect()`
//! is honest about that: the CUDA fields are always populated (zero /
//! false / None) unless built with `--features cuda`, and even then
//! they report exactly what `frink-cuda`'s device probe finds, no
//! more.
//!
//! Everything in this module is real and testable in any environment,
//! including one with no GPU: CPU core count and SIMD flags are always
//! detectable, and "zero CUDA devices found" is itself a correct,
//! verifiable answer on a CPU-only host, not a stand-in for an
//! untested code path.

/// CPU SIMD instruction-set availability (runtime-detected via
/// `is_x86_feature_detected!`, not compile-time `#[cfg]`), matching
/// the fields `frink_quant`'s kernel dispatch actually checks.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct SimdCaps {
    pub avx2: bool,
    pub avx512f: bool,
    pub fma: bool,
    pub neon: bool,
}

impl SimdCaps {
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            SimdCaps {
                avx2: is_x86_feature_detected!("avx2"),
                avx512f: is_x86_feature_detected!("avx512f"),
                fma: is_x86_feature_detected!("fma"),
                neon: false,
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            SimdCaps {
                avx2: false,
                avx512f: false,
                fma: false,
                neon: std::arch::is_aarch64_feature_detected!("neon"),
            }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            SimdCaps::default()
        }
    }

    /// Short human label of the widest available SIMD path frink
    /// actually has a kernel for today (Q8_0/Q4_0 dispatch in
    /// `frink-quant` currently only implements the AVX2+FMA path, so
    /// `avx512f` is reported here as detected-but-unused -- no
    /// AVX-512 kernel exists yet).
    pub fn label(&self) -> &'static str {
        if self.avx2 && self.fma {
            "AVX2+FMA (frink's fastest implemented CPU kernel)"
        } else if self.neon {
            "NEON (frink Q4_K/Q6_K/Q8_0/Q4_0 fused dots live)"
        } else {
            "scalar (no SIMD kernel available for this host)"
        }
    }
}

/// A snapshot of the host's inference-relevant capabilities. CPU/RAM
/// fields are always real; CUDA fields are always present but only
/// ever non-default when built with `--features cuda` on a host that
/// actually has a CUDA-capable device.
#[derive(Debug, Clone)]
pub struct HardwareProfile {
    pub cpu_logical_cores: usize,
    pub host_ram_total_bytes: u64,
    pub simd: SimdCaps,
    pub cuda_available: bool,
    pub cuda_device_count: usize,
    pub cuda_device_name: Option<String>,
    pub cuda_vram_total_bytes: u64,
    /// Free device memory at probe time (`cuMemGetInfo`'s first half).
    /// Zero without `--features cuda` or without a device, exactly like
    /// the other CUDA fields. A memory budget should be drawn against
    /// this rather than the total -- see
    /// `frink_models::device_budget`.
    pub cuda_vram_free_bytes: u64,
    /// Whose GPU the `cuda_*` fields describe: `frink-cuda`'s stack is
    /// one body of code compiled for NVIDIA (`cuda`) or for AMD
    /// (`rocm`), as ggml-cuda is, so on a `rocm` build those fields are
    /// the AMD GPU it drives. `None` on a build with neither.
    pub gpu_vendor: Option<GpuVendor>,
    /// The device's architecture where the vendor names one the user
    /// needs to see (`gfx1100` on AMD); `None` on CUDA.
    pub gpu_arch: Option<String>,
}

/// The GPU vendor a build drives. One per binary: `cuda` and `rocm`
/// together are a compile error (`crate::drv`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GpuVendor {
    Nvidia,
    Amd,
}

impl GpuVendor {
    /// The backend name llama.cpp prints for the vendor
    /// (`GGML_CUDA_NAME` in `ggml/include/ggml-cuda.h`): devices are
    /// `CUDA0`, `ROCm0`, ...
    pub const fn backend_name(self) -> &'static str {
        match self {
            GpuVendor::Nvidia => "CUDA",
            GpuVendor::Amd => "ROCm",
        }
    }
}

/// The kernel bodies written in NVIDIA's instruction set: inline PTX
/// `mma.sync` / `ldmatrix` / `cvt` that no other vendor's compiler
/// takes. Each has a generic body beside it that every device runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NvidiaOnlyBody {
    /// `mul_mm_tc`: the f16 tensor-core GEMM (generic: `mul_mm`).
    MulMmTensorCore,
    /// `prefill_attn_tc`: tensor-core prefill attention (generic: the
    /// SIMT causal GQA).
    PrefillAttnTensorCore,
    /// `mmq`: the int8 tensor-core GEMM and its q8_1 quantizer
    /// (generic: `mul_mm`).
    Mmq,
}

impl NvidiaOnlyBody {
    pub const ALL: [NvidiaOnlyBody; 3] = [
        NvidiaOnlyBody::MulMmTensorCore,
        NvidiaOnlyBody::PrefillAttnTensorCore,
        NvidiaOnlyBody::Mmq,
    ];

    /// The lowest compute capability major the body runs on (`sm_80`:
    /// `mma.m16n8k16` with f16 and `mma.m16n8k32` with s8 operands).
    pub fn min_cc_major(self) -> i32 {
        match self {
            NvidiaOnlyBody::MulMmTensorCore
            | NvidiaOnlyBody::PrefillAttnTensorCore
            | NvidiaOnlyBody::Mmq => crate::mul_mm_tc::MIN_CC_MAJOR,
        }
    }
}

/// Whether `body` may be selected on a device of `vendor` with compute
/// capability major `cc_major`. Never on AMD, whatever number HIP
/// reports as a compute capability (gfx1100 reports 11): the rule names
/// the vendor, so it cannot pass by an accident of a number.
pub fn nvidia_only_body_runs(vendor: GpuVendor, body: NvidiaOnlyBody, cc_major: i32) -> bool {
    match vendor {
        GpuVendor::Nvidia => cc_major >= body.min_cc_major(),
        GpuVendor::Amd => false,
    }
}

impl HardwareProfile {
    /// Probe the machine. Cheap and side-effect-free on the CPU side;
    /// the CUDA probe (when built with `--features cuda`) opens a
    /// driver context to enumerate devices and degrades to "no CUDA"
    /// cleanly on hosts without one, in the exact form the fields
    /// below already represent for a CPU-only build.
    pub fn detect() -> Self {
        let cpu_logical_cores = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1);
        let host_ram_total_bytes = detect_total_ram_bytes();
        let simd = SimdCaps::detect();

        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let (
            cuda_available,
            cuda_device_count,
            cuda_device_name,
            cuda_vram_total_bytes,
            cuda_vram_free_bytes,
        ) = {
            match crate::gpu::probe() {
                Some(info) => (
                    true,
                    info.device_count,
                    info.first_device_name,
                    info.total_vram_bytes,
                    info.free_vram_bytes,
                ),
                None => (false, 0, None, 0, 0),
            }
        };
        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        let (
            cuda_available,
            cuda_device_count,
            cuda_device_name,
            cuda_vram_total_bytes,
            cuda_vram_free_bytes,
        ) = (false, 0, None, 0, 0);

        HardwareProfile {
            cpu_logical_cores,
            host_ram_total_bytes,
            simd,
            cuda_available,
            cuda_device_count,
            cuda_device_name,
            cuda_vram_total_bytes,
            cuda_vram_free_bytes,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            gpu_vendor: Some(crate::drv::VENDOR),
            #[cfg(not(any(feature = "cuda", feature = "rocm")))]
            gpu_vendor: None,
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            gpu_arch: cuda_available.then(crate::drv::first_device_arch).flatten(),
            #[cfg(not(any(feature = "cuda", feature = "rocm")))]
            gpu_arch: None,
        }
    }
}

/// Reads total physical RAM from `/proc/meminfo` on Linux (no external
/// `sysinfo`-style crate dependency, keeping this pure-Rust and
/// dependency-light). Returns 0 on any parse failure or non-Linux host
/// rather than panicking -- this is diagnostic information, not
/// something correctness depends on.
fn detect_total_ram_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        if let Ok(contents) = std::fs::read_to_string("/proc/meminfo") {
            for line in contents.lines() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    let kb: u64 = rest
                        .trim()
                        .trim_end_matches(" kB")
                        .trim()
                        .parse()
                        .unwrap_or(0);
                    return kb * 1024;
                }
            }
        }
        0
    }
    #[cfg(target_os = "macos")]
    {
        // `sysctl -n hw.memsize` rather than a new libc/sysinfo-style
        // dependency, matching this module's existing dependency-light
        // stance for /proc/meminfo above. Real gap found via actually
        // running `frink inspect-plan` on this dev machine: without
        // this, host_ram_total_bytes silently stayed 0 on every macOS
        // host, making --strict always report "DOES NOT FIT" regardless
        // of real available RAM.
        std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|out| String::from_utf8(out.stdout).ok())
            .and_then(|s| s.trim().parse().ok())
            .unwrap_or(0)
    }
    #[cfg(not(any(target_os = "linux", target_os = "macos")))]
    {
        0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_never_panics_and_reports_at_least_one_core() {
        let profile = HardwareProfile::detect();
        assert!(profile.cpu_logical_cores >= 1);
    }

    #[test]
    fn detect_reports_plausible_ram_on_linux_or_macos() {
        let profile = HardwareProfile::detect();
        // Any real Linux or macOS host will always have at least, say,
        // 128 MB, so treat 0 as "couldn't detect" (unsupported OS) and
        // anything absurdly small as a parsing bug, not assert an
        // exact value that would break on other hosts.
        if profile.host_ram_total_bytes > 0 {
            assert!(profile.host_ram_total_bytes > 128 * 1024 * 1024);
        }
    }

    #[test]
    fn simd_caps_label_is_never_empty() {
        let caps = SimdCaps::detect();
        assert!(!caps.label().is_empty());
    }

    /// The tensor-core and int8 MMA bodies are NVIDIA's PTX. On AMD they
    /// are never selected at any compute capability HIP could report
    /// (gfx1100 reports 11, gfx1201 12), and on NVIDIA from `sm_80`.
    #[test]
    fn an_nvidia_only_body_is_never_selected_on_amd_at_any_capability() {
        for body in NvidiaOnlyBody::ALL {
            for cc in 0..=20 {
                assert!(
                    !nvidia_only_body_runs(GpuVendor::Amd, body, cc),
                    "{body:?} cc {cc}"
                );
            }
            assert!(
                !nvidia_only_body_runs(GpuVendor::Nvidia, body, 7),
                "{body:?}"
            );
            assert!(
                nvidia_only_body_runs(GpuVendor::Nvidia, body, 8),
                "{body:?}"
            );
            assert!(
                nvidia_only_body_runs(GpuVendor::Nvidia, body, 12),
                "{body:?}"
            );
        }
    }

    /// The list is the bodies whose text is NVIDIA's instruction set:
    /// every kernel source carrying `mma.sync` or `ldmatrix` belongs to
    /// one of them, and the census AMD compiles carries none.
    #[test]
    fn every_kernel_spelling_nvidia_tensor_core_ptx_is_a_listed_body() {
        let listed = [
            (
                NvidiaOnlyBody::MulMmTensorCore,
                crate::mul_mm_tc::tc_kernel_src(&crate::mul_mm::KINDS[0]),
            ),
            (
                NvidiaOnlyBody::PrefillAttnTensorCore,
                crate::prefill_attn_tc::VARIANTS[0].kernel_src(),
            ),
            (
                NvidiaOnlyBody::Mmq,
                crate::mmq::kernel::MmqKind::Q8_0.source().0,
            ),
        ];
        for (body, src) in &listed {
            assert!(
                src.contains("mma.sync"),
                "{body:?}: its text has no mma.sync, so it may not need to be listed"
            );
        }
        for k in crate::rocm::census::kernels() {
            assert!(
                !k.source.contains("mma.sync") && !k.source.contains("ldmatrix"),
                "{} carries NVIDIA tensor-core PTX but is not a listed body",
                k.name
            );
        }
    }

    #[test]
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    fn without_cuda_feature_profile_always_reports_no_cuda() {
        let profile = HardwareProfile::detect();
        assert!(!profile.cuda_available);
        assert_eq!(profile.cuda_device_count, 0);
        assert_eq!(profile.cuda_device_name, None);
        assert_eq!(profile.cuda_vram_free_bytes, 0);
        assert_eq!(profile.gpu_vendor, None);
    }
}
