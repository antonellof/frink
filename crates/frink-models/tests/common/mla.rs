//! Loading a graph fixture on the MLA engine.

use super::graph_fixture_path;
use frink_models::{load_mla_engine_from_path, LoadError, MlaEngine, ServedEngine};

/// The caller pins its backend first.
pub fn load(name: &str) -> Result<MlaEngine, LoadError> {
    match load_mla_engine_from_path(std::path::Path::new(&graph_fixture_path(name)))? {
        ServedEngine::Mla(m) => Ok(m),
        _ => panic!("`{name}` is served by the MLA engine"),
    }
}
