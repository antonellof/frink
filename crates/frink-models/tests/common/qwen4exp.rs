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
