//! `GET /admin/host`: what this machine is and which models it could run.

use frink_models::capability::AUDITED_GENERIC_GQA;

use super::*;

/// Every text family this build has an engine for, by the name a file
/// states. A family refused by name is not here.
fn architectures() -> Vec<String> {
    let mla = frink_models::mla_arch::MLA_ENGINE_ARCHS
        .iter()
        .map(|row| row.name);
    let mut all: Vec<String> = AUDITED_GENERIC_GQA
        .iter()
        .copied()
        .chain(mla)
        .chain(frink_models::INKLING2_ARCHES.iter().copied())
        .chain(frink_models::mla_dsa::SERVED.iter().map(|s| s.family.arch))
        .chain(frink_models::GEMMA4_ARCHES.iter().copied())
        .chain(frink_models::RWKV_ARCHES)
        .chain([
            frink_models::DEEPSEEK4_ARCH,
            frink_models::DEEPSEEK41_ARCH,
            frink_models::NEMOCHONK_ARCH,
            frink_models::ZAYA1_ARCH,
            frink_models::METIS16_ARCH,
            frink_models::QWEN4EXP_ARCH,
            frink_models::GLM5_NEXT_ARCH,
        ])
        .map(str::to_string)
        .collect();
    all.sort_unstable();
    all
}

/// The card this build runs on and what it will hold.
fn gpu() -> (Option<String>, Option<u64>) {
    #[cfg(feature = "metal")]
    if frink_core::metal_dense_enabled() {
        let profile = frink_metal::MetalProfile::detect();
        let limit = profile.recommended_working_set_bytes;
        return (profile.device_name, (limit > 0).then_some(limit));
    }
    (None, None)
}

pub(crate) async fn host(State(state): State<Arc<AppState>>) -> Response {
    let dir = state.model_dir.clone();
    // It starts processes and asks the disk.
    let read = tokio::task::spawn_blocking(move || {
        use frink_core::host_memory as machine;
        let (gpu, gpu_memory_bytes) = gpu();
        frink_api::HostResponse {
            processor: machine::processor_name(),
            gpu,
            memory_bytes: machine::total_bytes(),
            gpu_memory_bytes,
            free_disk_bytes: dir.as_deref().and_then(machine::free_disk_bytes),
            architectures: architectures(),
        }
    });
    match read.await {
        Ok(host) => Json(host).into_response(),
        Err(e) => join_error_response(e).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_family_is_listed_once_and_only_if_it_is_served() {
        let all = architectures();
        assert!(all.is_sorted_by(|a, b| a < b), "{all:?}");
        let has = |name: &str| all.iter().any(|a| a == name);
        for served in [
            "llama",
            "qwen35",
            "gemma4",
            "gemma3n",
            "deepseek2",
            "glm-dsa",
            "glm-loop",
            "kimi-linear",
            "kimi-k3",
            "kimi-k31",
            "bailingmoe3",
            "raon1",
            "xing4_0",
            "hy_v4",
            "hy_v4_flash",
            "minimax-m3",
            "deepseek32",
            "dots3note",
            "mistral-large4",
            "inkling2",
            "deepseek4",
            "deepseek41",
            "nemochonk",
            "zaya1",
            "metis16",
            "rwkv6",
            "rwkv6qwen2",
            "rwkv7",
            "arwkv7",
            "qwen4exp",
            "glm5-next",
        ] {
            assert!(has(served), "{served}");
        }
        for refused in ["mistral", "clip", "bert", "gemma4-assistant"] {
            assert!(!has(refused), "{refused}");
        }
    }
}
