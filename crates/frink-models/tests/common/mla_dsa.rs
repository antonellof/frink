//! What the test binaries of the engine of latent attention with an indexer
//! share.

use super::graph_fixture_path;
use frink_core::attention::FlashAttn;
use frink_core::kv_store::KvDtype;
use frink_models::{load_mla_dsa_engine_from_path, LoadError, MlaDsaEngine, ServedEngine};

/// As a run without a flag: f16 rows, flash attention.
pub fn load(name: &str) -> Result<MlaDsaEngine, LoadError> {
    load_file(&graph_fixture_path(name))
}

/// [`load`] for a file that is not a fixture.
pub fn load_file(path: &str) -> Result<MlaDsaEngine, LoadError> {
    super::backend();
    let mut engine = match load_mla_dsa_engine_from_path(path.as_ref())? {
        ServedEngine::MlaDsa(engine) => *engine,
        _ => panic!("`{path}` is served by the engine of latent attention with an indexer"),
    };
    engine.kv_dtype = KvDtype::F16;
    engine.flash_attn = FlashAttn::Auto;
    Ok(engine)
}
