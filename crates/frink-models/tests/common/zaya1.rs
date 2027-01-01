//! What the ZAYA1 test binaries share.

use super::graph_fixture_path;
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::loader::LoadError;
use frink_models::{load_zaya1_engine_from_path, ServedEngine, Zaya1Engine};

/// A fixture over the cache a golden was recorded with: a run's default,
/// or F32 rows without flash attention.
pub fn load(name: &str, f16: bool) -> Zaya1Engine {
    let mut engine = streamed(name, None);
    (engine.kv_dtype, engine.flash_attn) = match f16 {
        true => (KvDtype::F16, FlashAttn::Auto),
        false => (KvDtype::F32, super::golden_flash_attn()),
    };
    engine
}

/// A fixture as a run loads it, its experts behind a store of
/// `expert_cache_bytes` when given.
pub fn streamed(name: &str, expert_cache_bytes: Option<u64>) -> Zaya1Engine {
    let ServedEngine::Zaya1(engine) = open(name, expert_cache_bytes).expect("fixture loads") else {
        panic!("{name} is not served by the ZAYA1 engine");
    };
    *engine
}

/// What the loader makes of a fixture.
pub fn open(name: &str, expert_cache_bytes: Option<u64>) -> Result<ServedEngine, LoadError> {
    super::backend();
    let path = graph_fixture_path(name);
    load_zaya1_engine_from_path(std::path::Path::new(&path), expert_cache_bytes)
}
