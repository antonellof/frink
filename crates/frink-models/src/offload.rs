//! `-dev` / `--device` and `-ngl 0`, turned into the backend switches,
//! in one place.
//!
//! `frink`, `frink-server` and `frink bench` each set `FRINK_METAL`,
//! `FRINK_METAL_ATTN` and `FRINK_CUDA` from their own copy of this
//! match. None of the copies knew `FRINK_VULKAN`, so `-ngl 0` and
//! `-dev cpu` left a user's `FRINK_VULKAN=1` in force and the "CPU" run
//! did its matvecs on the GPU. One copy, and [`SWITCHES`] lists every
//! variable it writes, so a fourth backend is one arm here.

use std::fmt;
use std::str::FromStr;

use crate::gpu_layers::GpuLayers;

/// Where `-dev` asked the model to run.
///
/// llama.cpp's `-dev` takes a device list (`CUDA0,Vulkan1`); frink
/// places a model on one backend and takes its name. `docs/CLI.md`
/// lists that deviation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OffloadDevice {
    Auto,
    None,
    Cpu,
    Metal,
    Cuda,
    /// An AMD GPU through HIP: `frink-cuda`'s stack compiled for ROCm,
    /// as ggml-hip is ggml-cuda compiled for HIP. Its switch is the
    /// CUDA backend's, `FRINK_CUDA`, because it is that backend's code;
    /// a build drives one vendor, so the two cannot both be present.
    Rocm,
    Vulkan,
}

impl OffloadDevice {
    /// Every value, in the order `--help` lists them.
    pub const ALL: [OffloadDevice; 7] = [
        OffloadDevice::Auto,
        OffloadDevice::None,
        OffloadDevice::Cpu,
        OffloadDevice::Metal,
        OffloadDevice::Cuda,
        OffloadDevice::Rocm,
        OffloadDevice::Vulkan,
    ];

    /// The spelling `-dev` accepts.
    pub fn as_str(self) -> &'static str {
        match self {
            OffloadDevice::Auto => "auto",
            OffloadDevice::None => "none",
            OffloadDevice::Cpu => "cpu",
            OffloadDevice::Metal => "metal",
            OffloadDevice::Cuda => "cuda",
            OffloadDevice::Rocm => "rocm",
            OffloadDevice::Vulkan => "vulkan",
        }
    }

    /// `-ngl 0` overrides `-dev`: no layer on a device means no device.
    pub fn with_offload(device: Option<Self>, offload_enabled: bool) -> Self {
        if offload_enabled {
            device.unwrap_or(OffloadDevice::Auto)
        } else {
            OffloadDevice::None
        }
    }
}

/// Whether `-ngl` and `-dev` name an offload, which an engine that cannot
/// do it refuses. `auto` and no flag leave the place to the engine, and
/// `-ngl 0`, `-dev cpu` and `-dev none` each mean the host.
pub fn asks_for_a_device(layers: Option<GpuLayers>, device: Option<OffloadDevice>) -> bool {
    match (layers, device) {
        (Some(GpuLayers::Count(0)), _) => false,
        (_, Some(OffloadDevice::Cpu | OffloadDevice::None)) => false,
        (Some(GpuLayers::All | GpuLayers::Count(_)), _) => true,
        (None | Some(GpuLayers::Auto), device) => device.is_some_and(|d| d != OffloadDevice::Auto),
    }
}

/// Refuses an offload of `model`, which runs whole on Metal or on the CPU,
/// when it was asked for and this process or `refusal` cannot give it.
pub(crate) fn whole_on_metal(
    model: &str,
    refusal: impl FnOnce() -> Option<&'static str>,
) -> Result<(), String> {
    #[cfg(feature = "metal")]
    let why = match frink_core::weight_matrix::metal_dense_enabled() {
        false => Some("Metal is off in this process (FRINK_METAL=0, or no device)"),
        true => refusal(),
    };
    #[cfg(not(feature = "metal"))]
    let why = refusal().or(Some("this build has no Metal"));
    why.map_or(Ok(()), |why| {
        Err(format!(
            "-ngl: {model} runs whole on Metal or on the CPU, and this run cannot be on Metal: \
             {why}. Pass -ngl 0"
        ))
    })
}

impl fmt::Display for OffloadDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for OffloadDevice {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::ALL
            .into_iter()
            .find(|d| d.as_str().eq_ignore_ascii_case(s.trim()))
            .ok_or_else(|| {
                let names: Vec<&str> = Self::ALL.iter().map(|d| d.as_str()).collect();
                format!("expected one of {}", names.join(", "))
            })
    }
}

/// Every environment variable [`select`] writes.
pub const SWITCHES: [&str; 4] = [
    "FRINK_METAL",
    "FRINK_METAL_ATTN",
    "FRINK_CUDA",
    "FRINK_VULKAN",
];

/// What [`select`] writes for `device`, as `(variable, value)`. `None`
/// as the value means "leave it as the user set it". Pure, so a test
/// can hold every arm without touching the process environment.
pub fn switches_for(device: OffloadDevice) -> [(&'static str, Option<&'static str>); 4] {
    let [metal, attn, cuda, vulkan] = SWITCHES;
    match device {
        OffloadDevice::None | OffloadDevice::Cpu => [
            (metal, Some("0")),
            (attn, Some("0")),
            (cuda, Some("0")),
            (vulkan, Some("0")),
        ],
        // Vulkan stays opt-in under `auto`: unset means off, and a
        // user's `FRINK_VULKAN=1` is honoured. It is last in the
        // precedence, so CUDA or Metal still wins where present.
        OffloadDevice::Auto => [
            (metal, Some("auto")),
            (attn, None),
            (cuda, Some("auto")),
            (vulkan, None),
        ],
        OffloadDevice::Metal => [
            (metal, Some("1")),
            (attn, None),
            (cuda, Some("0")),
            (vulkan, Some("0")),
        ],
        OffloadDevice::Cuda | OffloadDevice::Rocm => [
            (metal, Some("0")),
            (attn, Some("0")),
            (cuda, Some("1")),
            (vulkan, Some("0")),
        ],
        OffloadDevice::Vulkan => [
            (metal, Some("0")),
            (attn, Some("0")),
            (cuda, Some("0")),
            (vulkan, Some("1")),
        ],
    }
}

/// Refuse a named device this build or machine cannot run on, by name.
/// [`select`] calls it; so does `frink verify`, which routes its
/// children's switches itself and must refuse the same devices.
pub fn check_available(device: OffloadDevice) -> anyhow::Result<()> {
    match device {
        OffloadDevice::Metal => {
            #[cfg(not(feature = "metal"))]
            anyhow::bail!("Metal requested but this binary was built without --features metal");
            #[cfg(feature = "metal")]
            if !frink_metal::MetalProfile::detect().available {
                anyhow::bail!("Metal requested but no Metal device is available");
            }
        }
        OffloadDevice::Cuda => {
            #[cfg(not(feature = "cuda"))]
            anyhow::bail!(
                "CUDA requested but this binary was built without --features cuda{}",
                if cfg!(feature = "rocm") {
                    " (it drives AMD GPUs: -dev rocm)"
                } else {
                    ""
                }
            );
            #[cfg(feature = "cuda")]
            if !frink_cuda::HardwareProfile::detect().cuda_available {
                anyhow::bail!("CUDA requested but no CUDA device is available");
            }
        }
        OffloadDevice::Rocm => {
            #[cfg(not(feature = "rocm"))]
            anyhow::bail!(
                "ROCm requested but this binary was built without --features rocm{}",
                if cfg!(feature = "cuda") {
                    " (it drives NVIDIA GPUs: -dev cuda)"
                } else {
                    ""
                }
            );
            #[cfg(feature = "rocm")]
            if !frink_cuda::HardwareProfile::detect().cuda_available {
                anyhow::bail!(
                    "ROCm requested but no served AMD GPU is available (frink runs on RDNA2-4; \
                     `--list-devices` says what the HIP runtime sees, and HIP_VISIBLE_DEVICES \
                     chooses among them)"
                );
            }
        }
        OffloadDevice::Vulkan => {
            #[cfg(not(feature = "vulkan"))]
            anyhow::bail!("Vulkan requested but this binary was built without --features vulkan");
            #[cfg(feature = "vulkan")]
            if let Err(e) = frink_vulkan::device::probe() {
                anyhow::bail!("Vulkan requested but no Vulkan device is usable: {e}");
            }
        }
        OffloadDevice::Auto | OffloadDevice::None | OffloadDevice::Cpu => {}
    }
    Ok(())
}

/// The backends deciding `true` in this process, by [`OffloadDevice`]
/// name. Asking fixes each answer for the life of the process.
fn backends_on() -> Vec<OffloadDevice> {
    #[allow(unused_mut)] // a build without a GPU backend pushes nothing
    let mut on = Vec::new();
    #[cfg(feature = "metal")]
    if frink_core::weight_matrix::metal_dense_enabled() {
        on.push(OffloadDevice::Metal);
    }
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    if frink_core::weight_matrix::cuda_dense_enabled() {
        on.push(OffloadDevice::Cuda);
    }
    #[cfg(feature = "vulkan")]
    if frink_core::weight_matrix::vulkan_dense_enabled() {
        on.push(OffloadDevice::Vulkan);
    }
    on
}

/// Why a process whose backends answer `on` is not running on `device`,
/// or `None` when it is. `auto` names no device, so nothing contradicts
/// it.
fn conflict(device: OffloadDevice, on: &[OffloadDevice]) -> Option<String> {
    let wanted: &[OffloadDevice] = match device {
        OffloadDevice::Auto => return None,
        OffloadDevice::None | OffloadDevice::Cpu => &[],
        OffloadDevice::Metal => &[OffloadDevice::Metal],
        OffloadDevice::Cuda | OffloadDevice::Rocm => &[OffloadDevice::Cuda],
        OffloadDevice::Vulkan => &[OffloadDevice::Vulkan],
    };
    if on == wanted {
        return None;
    }
    let names = |d: &[OffloadDevice]| match d {
        [] => "the CPU".to_string(),
        d => d
            .iter()
            .map(|d| d.as_str())
            .collect::<Vec<_>>()
            .join(" and "),
    };
    Some(format!(
        "the device flags ask for {} but this process already settled on {}. The backend is \
         decided once per process, and something asked for it before the flags were applied; \
         refusing rather than running on the wrong device (#126, #872)",
        names(wanted),
        names(on)
    ))
}

/// Check `device` is usable, set the backend switches for it, and check
/// that they took.
///
/// The last step is the one that was missing. Each backend's answer is
/// cached the first time anything asks, so a switch written after that is
/// read by nobody: `frink bench` (#126) and then `frink run` (#872)
/// registered the process, which asks, before they applied `-ngl 0`, and
/// ran on Metal. Asking here fixes the answer while the switches are
/// fresh, and refuses when it was already fixed to another.
///
/// # Safety
///
/// Writes the process environment. Call before any thread that reads
/// it exists: before the rayon pool, the server runtime and any model
/// load.
pub unsafe fn select(device: OffloadDevice) -> anyhow::Result<()> {
    check_available(device)?;
    for (name, value) in switches_for(device) {
        match value {
            // SAFETY: the caller guarantees no other thread exists.
            Some(v) => unsafe { std::env::set_var(name, v) },
            // `FRINK_METAL_ATTN` defaults on with Metal, but a pre-set
            // value is an ablation (`FRINK_METAL_ATTN=0 -ngl 99`) and
            // must hold.
            None if name == "FRINK_METAL_ATTN" && std::env::var_os(name).is_none() => {
                // SAFETY: as above.
                unsafe { std::env::set_var(name, "1") }
            }
            None => {}
        }
    }
    // `auto` is left unasked: its probe opens a device, and nothing it
    // could answer contradicts the flags.
    if device != OffloadDevice::Auto {
        if let Some(why) = conflict(device, &backends_on()) {
            anyhow::bail!(why);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn value(device: OffloadDevice, name: &str) -> Option<&'static str> {
        switches_for(device)
            .into_iter()
            .find(|(n, _)| *n == name)
            .unwrap()
            .1
    }

    #[test]
    fn every_value_round_trips_and_ignores_case() {
        for d in OffloadDevice::ALL {
            assert_eq!(d.as_str().parse::<OffloadDevice>(), Ok(d));
            assert_eq!(d.as_str().to_uppercase().parse::<OffloadDevice>(), Ok(d));
        }
        assert_eq!("ROCm".parse::<OffloadDevice>(), Ok(OffloadDevice::Rocm));
        assert!("hip".parse::<OffloadDevice>().is_err());
    }

    /// Sabotage: drop the `Count(0)` arm.
    #[test]
    fn a_named_device_or_count_asks_for_an_offload() {
        use GpuLayers::{All, Auto, Count};
        for (layers, device) in [
            (Some(All), None),
            (Some(Count(1)), Some(OffloadDevice::Auto)),
            (None, Some(OffloadDevice::Metal)),
            (Some(Auto), Some(OffloadDevice::Cuda)),
        ] {
            assert!(asks_for_a_device(layers, device), "{layers:?} {device:?}");
        }
        for (layers, device) in [
            (None, None),
            (Some(Auto), Some(OffloadDevice::Auto)),
            (Some(Count(0)), Some(OffloadDevice::Metal)),
            (Some(All), Some(OffloadDevice::Cpu)),
            (None, Some(OffloadDevice::None)),
        ] {
            assert!(!asks_for_a_device(layers, device), "{layers:?} {device:?}");
        }
    }

    #[test]
    fn every_arm_writes_every_switch() {
        for d in OffloadDevice::ALL {
            let names: Vec<&str> = switches_for(d).iter().map(|(n, _)| *n).collect();
            assert_eq!(names, SWITCHES, "{d}");
        }
    }

    /// The bug this module exists for: `-ngl 0` and `-dev cpu` must
    /// turn Vulkan off as they turn Metal and CUDA off.
    #[test]
    fn the_host_turns_every_gpu_off_including_vulkan() {
        for d in [OffloadDevice::None, OffloadDevice::Cpu] {
            for name in SWITCHES {
                assert_eq!(value(d, name), Some("0"), "{d} {name}");
            }
        }
        assert_eq!(
            OffloadDevice::with_offload(Some(OffloadDevice::Vulkan), false),
            OffloadDevice::None
        );
    }

    #[test]
    fn a_named_gpu_turns_the_other_gpus_off() {
        let on = [
            (OffloadDevice::Metal, "FRINK_METAL"),
            (OffloadDevice::Cuda, "FRINK_CUDA"),
            (OffloadDevice::Vulkan, "FRINK_VULKAN"),
        ];
        // ROCm is the CUDA backend's code compiled for HIP: it turns on
        // that backend's switch and turns the others off, as `cuda` does.
        assert_eq!(
            switches_for(OffloadDevice::Rocm),
            switches_for(OffloadDevice::Cuda)
        );
        for (device, own) in on {
            assert_eq!(value(device, own), Some("1"), "{device}");
            for (other, other_name) in on {
                if other != device {
                    assert_eq!(
                        value(device, other_name),
                        Some("0"),
                        "{device} {other_name}"
                    );
                }
            }
        }
    }

    /// A switch written after the backend was decided changes nothing, so
    /// a decision that differs from the flags must be refused, whichever
    /// way it differs.
    #[test]
    fn a_backend_settled_before_the_flags_is_refused() {
        use OffloadDevice::{Auto, Cpu, Cuda, Metal, None, Rocm, Vulkan};
        for (device, on) in [
            (None, &[][..]),
            (Cpu, &[]),
            (Metal, &[Metal]),
            (Cuda, &[Cuda]),
            (Rocm, &[Cuda]),
            (Vulkan, &[Vulkan]),
            (Auto, &[]),
            (Auto, &[Metal]),
        ] {
            assert_eq!(conflict(device, on), Option::None, "{device} on {on:?}");
        }
        for (device, on) in [
            (None, &[Metal][..]),
            (Cpu, &[Vulkan]),
            (Metal, &[]),
            (Vulkan, &[Metal, Vulkan]),
            (Cuda, &[Metal]),
        ] {
            assert!(conflict(device, on).is_some(), "{device} on {on:?}");
        }
        let why = conflict(None, &[Metal]).unwrap();
        assert!(why.contains("the CPU") && why.contains("metal"), "{why}");
    }

    #[test]
    fn auto_leaves_vulkan_opt_in() {
        assert_eq!(value(OffloadDevice::Auto, "FRINK_VULKAN"), None);
    }
}
