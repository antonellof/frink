//! What the GLM-5.3-Flash test binaries share.

use super::graph_fixture_path;
use frink_core::kv_store::KvDtype;
use frink_models::{load_glm5_next_engine_from_path, Glm5NextEngine, ServedEngine};

pub fn load(name: &str, expert_cache_bytes: Option<u64>) -> Glm5NextEngine {
    super::backend();
    let path = graph_fixture_path(name);
    let ServedEngine::Glm5Next(engine) =
        load_glm5_next_engine_from_path(std::path::Path::new(&path), expert_cache_bytes)
            .expect("fixture loads")
    else {
        panic!("{name} is not served by the GLM-5.3-Flash engine");
    };
    let mut engine = *engine;
    // The goldens' store.
    engine.kv_dtype = KvDtype::F32;
    engine.flash_attn = super::golden_flash_attn();
    engine
}
