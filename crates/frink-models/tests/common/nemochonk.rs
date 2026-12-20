//! What the NemoChonk test binaries share.

use super::graph_fixture_path;
use frink_core::kv_store::KvDtype;
use frink_models::{load_nemochonk_engine_from_path, NemochonkEngine, ServedEngine};

pub fn load(name: &str, expert_cache_bytes: Option<u64>) -> NemochonkEngine {
    super::backend();
    let path = graph_fixture_path(name);
    let ServedEngine::Nemochonk(engine) =
        load_nemochonk_engine_from_path(std::path::Path::new(&path), expert_cache_bytes)
            .expect("fixture loads")
    else {
        panic!("{name} is not served by the NemoChonk engine");
    };
    let mut engine = *engine;
    // The goldens' store.
    engine.kv_dtype = KvDtype::F32;
    engine.flash_attn = super::golden_flash_attn();
    engine
}
