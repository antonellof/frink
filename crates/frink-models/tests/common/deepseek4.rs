//! What the DeepSeek-V4 test binaries share: the fixtures and their
//! comparison with libllama.

use super::engine_golden::assert_engine_matches_golden;
#[allow(unused_imports)]
pub use super::engine_golden::{greedy, long_prompt, read_golden, worst_rows, STEPS};
use super::graph_fixture_path;
use frink_core::kv_store::KvDtype;
use frink_models::{load_deepseek4_engine_from_path, Deepseek4Engine, ServedEngine};

pub fn load(name: &str, expert_cache_bytes: Option<u64>) -> Deepseek4Engine {
    super::backend();
    let path = graph_fixture_path(name);
    let ServedEngine::Deepseek4(engine) =
        load_deepseek4_engine_from_path(std::path::Path::new(&path), expert_cache_bytes)
            .expect("fixture loads")
    else {
        panic!("{name} is not served by the DeepSeek-V4 engine");
    };
    let mut engine = *engine;
    // The goldens' store.
    engine.kv_dtype = KvDtype::F32;
    engine.flash_attn = super::golden_flash_attn();
    engine
}

/// `fixture`'s greedy decode of golden `name`'s prompt, resident or
/// streamed, within `tol` of libllama's, token for token.
pub fn assert_matches_llama(
    name: &str,
    fixture: &str,
    prompt: &[usize],
    expert_cache_bytes: Option<u64>,
    tol: f32,
) {
    let batches = [prompt.len()];
    assert_batches_match_llama(name, fixture, prompt, &batches, expert_cache_bytes, tol);
}

/// [`assert_matches_llama`] with the prompt in `batches`, as the golden's.
pub fn assert_batches_match_llama(
    name: &str,
    fixture: &str,
    prompt: &[usize],
    batches: &[usize],
    expert_cache_bytes: Option<u64>,
    tol: f32,
) {
    let engine = load(fixture, expert_cache_bytes);
    assert_engine_matches_golden(&engine, name, prompt, batches, tol);
}
