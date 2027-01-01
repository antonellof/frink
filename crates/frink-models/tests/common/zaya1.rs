//! What the ZAYA1 test binaries share.

use super::graph_fixture_path;
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::{load_zaya1_engine_from_path, ServedEngine, Zaya1Engine};

/// A fixture over the cache a golden was recorded with: a run's default,
/// or F32 rows without flash attention.
pub fn load(name: &str, f16: bool) -> Zaya1Engine {
    super::backend();
    let path = graph_fixture_path(name);
    let ServedEngine::Zaya1(engine) =
        load_zaya1_engine_from_path(std::path::Path::new(&path)).expect("fixture loads")
    else {
        panic!("{name} is not served by the ZAYA1 engine");
    };
    let mut engine = *engine;
    (engine.kv_dtype, engine.flash_attn) = match f16 {
        true => (KvDtype::F16, FlashAttn::Auto),
        false => (KvDtype::F32, super::golden_flash_attn()),
    };
    engine
}
