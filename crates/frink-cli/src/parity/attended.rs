//! Where frink's attention ran, as the kernels noted it. A Metal verdict
//! once covered attention computed on the host, and nothing said so
//! (#1163).

/// Drops what ran before the part to report.
pub(super) fn forget() {
    ran();
}

/// (on the host, on Metal) since the last call.
fn ran() -> (bool, bool) {
    #[cfg(feature = "metal")]
    let metal = frink_metal::take_attention_ran();
    #[cfg(not(feature = "metal"))]
    let metal = false;
    (frink_core::attention::take_host_attention_ran(), metal)
}

/// The report's line for `part`, on Metal only: the CUDA and Vulkan
/// kernels note nothing.
pub(super) fn print(part: &str) {
    let ran = ran();
    if frink_core::weight_matrix::active_backend() == frink_core::kernel_registry::Backend::Metal {
        println!("frink's attention over {part}: {}", place(ran));
    }
}

fn place(ran: (bool, bool)) -> &'static str {
    match ran {
        (false, true) => "on the GPU",
        (true, true) => "on the GPU, and in part on the CPU",
        (true, false) => "on the CPU",
        (false, false) => "none",
    }
}
