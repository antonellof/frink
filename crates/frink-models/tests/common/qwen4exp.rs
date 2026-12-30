//! What the Qwen4 test binaries share.

use super::graph_fixture_path;
use frink_core::kv_store::KvDtype;
use frink_models::{load_qwen4exp_engine_from_path, Qwen4expEngine, ServedEngine};

pub fn load(name: &str, expert_cache_bytes: Option<u64>) -> Qwen4expEngine {
    super::backend();
    let path = graph_fixture_path(name);
    let ServedEngine::Qwen4exp(engine) =
        load_qwen4exp_engine_from_path(std::path::Path::new(&path), expert_cache_bytes)
            .expect("fixture loads")
    else {
        panic!("{name} is not served by the Qwen4 engine");
    };
    let mut engine = *engine;
    // The goldens' store.
    engine.kv_dtype = KvDtype::F32;
    engine.flash_attn = super::golden_flash_attn();
    engine
}

/// [`load`] with Metal picked and the f16 cache it keeps.
#[cfg(feature = "metal")]
pub fn load_for_metal(name: &str, expert_cache_bytes: Option<u64>) -> Qwen4expEngine {
    super::pin_backend(super::Backend::Metal);
    std::env::set_var("FRINK_CPU_INT_DOT", "0");
    let mut engine = load(name, expert_cache_bytes);
    engine.kv_dtype = KvDtype::F16;
    engine.flash_attn = Default::default();
    engine
}

/// An engine whose sequences are on the device.
#[cfg(feature = "metal")]
pub fn load_on_metal(name: &str) -> Qwen4expEngine {
    let engine = load_for_metal(name, None);
    assert_eq!(engine.device_refusal(), None, "{name}");
    let state = frink_models::Engine::new_state(&engine);
    assert!(state.on_device(), "{name}");
    engine
}
