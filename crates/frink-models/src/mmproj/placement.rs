//! Where the vision encoder runs, as llama.cpp decides it
//! (docs/plans/multimodal.md, step 6b).
//!
//! At the pin, `--mmproj-offload` / `--no-mmproj-offload`
//! (`LLAMA_ARG_MMPROJ_OFFLOAD`, `common/arg.cpp:2621`) sets
//! `mmproj_use_gpu`, on by default (`common/common.h:647`). After
//! parsing, a `-dev` list sets the projector's device to its first
//! entry, and `-dev none` (a list of one null device) turns the GPU off
//! for it (`common/arg.cpp:914-917`). `mtmd_select_device`
//! (`tools/mtmd/mtmd-subcontext.cpp:59`) then takes no device without
//! `use_gpu`, the named one if there is one, else the first GPU, else
//! the first integrated GPU, and with no device the encoder runs on the
//! CPU backend. `-ngl` is not read: a run with every layer on the host
//! still encodes its image on the GPU.

use crate::offload::OffloadDevice;

/// The backend an image is encoded on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EncoderDevice {
    /// The host CPU, in ggml's CPU arithmetic (steps 1 to 3).
    Cpu,
    /// The Metal device (`super::metal`).
    Metal,
}

impl EncoderDevice {
    /// llama.cpp's choice for `--mmproj-offload` (`offload`) and `-dev`
    /// (`device`, `None` when not given), on this build and machine.
    ///
    /// frink's `-dev cpu` is llama.cpp's `-dev none`. A CUDA, ROCm or
    /// Vulkan device has no encoder here, so an image is encoded on the
    /// CPU there (and those builds do not decode one yet, step 6).
    pub fn resolve(offload: bool, device: Option<OffloadDevice>) -> Self {
        Self::resolve_with(offload, device, metal_available())
    }

    /// [`Self::resolve`] with the Metal device's presence stated, so a
    /// test can hold every arm on any host.
    pub fn resolve_with(offload: bool, device: Option<OffloadDevice>, metal: bool) -> Self {
        if !offload {
            return Self::Cpu;
        }
        match device {
            Some(OffloadDevice::None | OffloadDevice::Cpu) => Self::Cpu,
            Some(OffloadDevice::Metal) => Self::Metal,
            Some(OffloadDevice::Cuda | OffloadDevice::Rocm | OffloadDevice::Vulkan) => Self::Cpu,
            Some(OffloadDevice::Auto) | None if metal => Self::Metal,
            Some(OffloadDevice::Auto) | None => Self::Cpu,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Metal => "Metal",
        }
    }
}

/// A Metal device this build can run the encoder on.
fn metal_available() -> bool {
    #[cfg(feature = "metal")]
    {
        frink_metal::MetalProfile::detect().available
    }
    #[cfg(not(feature = "metal"))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `--no-mmproj-offload` and `-dev none` (frink's `cpu` too) keep the
    /// encoder on the CPU; `-dev metal` puts it on Metal; with no `-dev`
    /// or `-dev auto` it goes to the GPU when there is one, as
    /// `mtmd_select_device` picks the first GPU, and to the CPU when
    /// there is none.
    #[test]
    fn the_encoder_goes_where_mtmd_select_device_puts_it() {
        use EncoderDevice::{Cpu, Metal};
        use OffloadDevice as D;
        let r = EncoderDevice::resolve_with;
        assert_eq!(r(true, None, true), Metal);
        assert_eq!(r(true, Some(D::Auto), true), Metal);
        assert_eq!(r(true, None, false), Cpu);
        assert_eq!(r(false, None, true), Cpu);
        assert_eq!(r(false, Some(D::Metal), true), Cpu);
        assert_eq!(r(true, Some(D::Metal), true), Metal);
        assert_eq!(r(true, Some(D::None), true), Cpu);
        assert_eq!(r(true, Some(D::Cpu), true), Cpu);
        assert_eq!(r(true, Some(D::Cuda), true), Cpu);
        assert_eq!(r(true, Some(D::Vulkan), true), Cpu);
    }
}
