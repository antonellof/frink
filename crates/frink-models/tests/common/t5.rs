//! What the T5 test binaries share.

use super::graph_fixture_path;
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::{load_t5_engine_from_path, LoadError, ServedEngine, T5Engine};

pub fn try_load(name: &str) -> Result<T5Engine, LoadError> {
    super::backend();
    let path = graph_fixture_path(name);
    let ServedEngine::T5(engine) = load_t5_engine_from_path(std::path::Path::new(&path))? else {
        panic!("{name} is not served by the T5 engine");
    };
    let mut engine = *engine;
    // The goldens' store.
    engine.kv_dtype = KvDtype::F32;
    // Off on Metal too: T5's attentions stay on the host.
    engine.flash_attn = FlashAttn::Off;
    Ok(engine)
}
