//! What `--list-devices` prints, in one place.
//!
//! `frink --list-devices` and `frink-server --list-devices` are the
//! same llama.cpp-style flag and printed the same text from two
//! byte-identical copies, one in `frink-cli/src/run.rs` and one in
//! `frink-server/src/cli/mod.rs`. A backend added to one would have been
//! missing from the other, silently, and the user-visible symptom
//! would be two binaries of the same engine disagreeing about what
//! hardware exists.
//!
//! Vulkan is listed by a `--features vulkan` build, which can load the
//! Vulkan loader and ask it (`frink_vulkan::device::list`): one row per
//! device llama.cpp's rule makes visible, named `Vulkan<i>` as llama.cpp
//! names them, so `GGML_VK_VISIBLE_DEVICES` reads the same on both. A
//! build without the feature has no loader to ask, so it lists nothing
//! for Vulkan rather than guessing.

/// Print the detected devices, one per line, after a header.
pub fn print_available_devices() {
    println!("Available devices:");
    println!("  CPU");

    let metal = frink_metal::MetalProfile::detect();
    if let Some(name) = metal.device_name {
        println!("  Metal: {name}");
    }

    let cuda = frink_cuda::HardwareProfile::detect();
    #[cfg(not(feature = "rocm"))]
    if cuda.cuda_available {
        let name = cuda.cuda_device_name.as_deref().unwrap_or("unknown device");
        println!("  CUDA: {name}");
        if cuda.cuda_device_count > 1 {
            println!("        ({} devices detected)", cuda.cuda_device_count);
        }
    }
    #[cfg(feature = "rocm")]
    for line in rocm_lines(frink_cuda::drv::hip::api::devices()) {
        println!("  {line}");
    }
    #[cfg(feature = "rocm")]
    let _ = cuda;

    #[cfg(feature = "vulkan")]
    for line in vulkan_lines(frink_vulkan::device::list()) {
        println!("  {line}");
    }

    // Listed so a Ryzen AI machine is not silent about its NPU, and says
    // plainly that frink does not use it yet.
    for npu in crate::amd_npu::detect() {
        println!("  {}", crate::amd_npu::describe(&npu));
    }
}

/// The `--list-devices` rows for what the Vulkan loader answered: each
/// visible device, or why there is none, so a Vulkan build on a machine
/// without a driver says so rather than printing nothing. frink runs on
/// `Vulkan0`.
#[cfg(feature = "vulkan")]
fn vulkan_lines(
    list: Result<Vec<frink_vulkan::device::Listed>, frink_vulkan::device::VulkanError>,
) -> Vec<String> {
    match list {
        Ok(devices) => devices
            .iter()
            .map(|d| {
                let (major, minor, patch) = d.api_version;
                let used = if d.index == 0 { ", used" } else { "" };
                format!(
                    "Vulkan{}: {} ({}, Vulkan {major}.{minor}.{patch}{used})",
                    d.index,
                    d.name,
                    d.kind.name()
                )
            })
            .collect(),
        Err(e) => vec![format!("Vulkan: none usable ({e})")],
    }
}

/// The `--list-devices` rows for what the HIP runtime answered: every
/// visible AMD GPU, named `ROCm<i>` as llama.cpp names them
/// (`GGML_CUDA_NAME` is `ROCm` under HIP), with its `gfx` target and
/// whether frink serves it. frink runs on `ROCm0`; `HIP_VISIBLE_DEVICES`
/// is the runtime's, so the indices are the visible ones, as in
/// llama.cpp. A GPU frink does not compile for is listed with the
/// reason it is refused.
#[cfg(feature = "rocm")]
fn rocm_lines(
    list: Result<Vec<frink_cuda::drv::hip::api::DeviceProps>, frink_cuda::drv::DriverError>,
) -> Vec<String> {
    match list {
        Ok(devices) if devices.is_empty() => vec!["ROCm: no AMD GPU visible".to_string()],
        Ok(devices) => devices
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let gfx = d.gcn_arch.split(':').next().unwrap_or("");
                let verdict = match frink_cuda::rocm::targets::lookup(&d.gcn_arch) {
                    Ok(_) if i == 0 => ", used".to_string(),
                    Ok(_) => String::new(),
                    Err(why) => format!(", not used: {why}"),
                };
                format!("ROCm{i}: {} ({gfx}, wave{}{verdict})", d.name, d.warp_size)
            })
            .collect(),
        Err(e) => vec![format!("ROCm: none usable ({e})")],
    }
}

#[cfg(all(test, feature = "rocm"))]
mod rocm_tests {
    use super::*;
    use frink_cuda::drv::hip::api::DeviceProps;

    /// Each visible AMD GPU is a `ROCm<i>` row with its `gfx` target;
    /// the first is the one used, a CDNA GPU is listed at wave64, and a
    /// target frink does not compile for says why it is not used.
    #[test]
    fn every_visible_amd_gpu_is_a_row_named_as_llama_cpp_names_it() {
        let dev = |name: &str, arch: &str, wave| DeviceProps {
            name: name.into(),
            gcn_arch: arch.into(),
            total_mem: 24 << 30,
            warp_size: wave,
        };
        let rows = rocm_lines(Ok(vec![
            dev("AMD Radeon RX 7900 XTX", "gfx1100:sramecc-:xnack-", 32),
            dev("AMD Instinct MI300X", "gfx942:sramecc+:xnack-", 64),
            dev("AMD Instinct MI100", "gfx908:sramecc+:xnack-", 64),
        ]));
        assert_eq!(
            rows[0],
            "ROCm0: AMD Radeon RX 7900 XTX (gfx1100, wave32, used)"
        );
        assert_eq!(rows[1], "ROCm1: AMD Instinct MI300X (gfx942, wave64)");
        assert!(
            rows[2]
                .starts_with("ROCm2: AMD Instinct MI100 (gfx908, wave64, not used: gfx908 is not"),
            "{}",
            rows[2]
        );
        assert_eq!(rocm_lines(Ok(vec![])), ["ROCm: no AMD GPU visible"]);
    }
}

#[cfg(all(test, feature = "vulkan"))]
mod tests {
    use super::*;

    #[test]
    fn every_visible_vulkan_device_is_a_row_named_as_llama_cpp_names_it() {
        use frink_vulkan::device::Listed;
        use frink_vulkan::select::DeviceKind;
        let rows = vulkan_lines(Ok(vec![
            Listed {
                index: 0,
                name: "AMD Radeon RX 7900 XTX".into(),
                kind: DeviceKind::Discrete,
                api_version: (1, 3, 287),
            },
            Listed {
                index: 1,
                name: "Intel(R) Graphics".into(),
                kind: DeviceKind::Integrated,
                api_version: (1, 3, 0),
            },
        ]));
        assert_eq!(
            rows,
            [
                "Vulkan0: AMD Radeon RX 7900 XTX (discrete GPU, Vulkan 1.3.287, used)",
                "Vulkan1: Intel(R) Graphics (integrated GPU, Vulkan 1.3.0)",
            ]
        );
        let none = vulkan_lines(Err(frink_vulkan::device::VulkanError::NoPhysicalDevice));
        assert_eq!(none.len(), 1);
        assert!(none[0].starts_with("Vulkan: none usable ("), "{}", none[0]);
    }
}
