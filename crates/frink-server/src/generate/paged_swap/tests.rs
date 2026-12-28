//! A model swap against the paged store, on the private loop and
//! through `/admin/models/load`'s own task. The batch scheduler's is
//! `serving/batch/tests/radix.rs`, and both are asked over HTTP in
//! `lora::http_tests`.

use std::sync::Arc;

use crate::model::ServerTokenizer;
use frink_models::tokenizer::StopTokens;

use super::super::tests::{greedy_params, paged_config_with_radix, small_decoder};
use super::super::{generate, PagedKvConfig};
use crate::model::{load_from_path, LoadedModel};
use crate::tasks::Task;
use frink_api::TaskKind;

fn held_by_tree(paged: &PagedKvConfig) -> usize {
    paged.radix.as_ref().unwrap().lock().unwrap().total_size()
}

/// The model is swapped out while a request is decoding, one that
/// computed its whole prompt or one that adopted a prefix. It ends with
/// the same answer, what it publishes is not
/// taken, and no page stays behind.
///
/// Sabotage: take a retired model's pages in `insert_prefix`, or drop
/// what `unlock` returns in `PagedLease::drop`; red.
#[test]
fn a_request_running_across_a_swap_leaves_no_page_behind() {
    let decoder = small_decoder();
    let run = |paged: &PagedKvConfig, swap: bool| {
        let mut text = String::new();
        let mut pending = swap;
        let (_, _, _, usage) = generate(
            &decoder,
            &ServerTokenizer::Byte,
            &StopTokens::default(),
            None,
            "the quick brown fox",
            &greedy_params(12),
            None,
            Some(paged),
            None,
            None,
            None,
            |_, piece| {
                text.push_str(piece);
                if std::mem::take(&mut pending) {
                    paged.retire(&decoder);
                }
            },
        )
        .expect("generates");
        assert!(!pending, "the swap never happened");
        (text, usage.cached_tokens)
    };
    for adopts in [false, true] {
        let reference = paged_config_with_radix(&decoder, 4, 64, true);
        let mut want = run(&reference, false);
        // A model is retired for good, so each case has its own tree.
        let paged = paged_config_with_radix(&decoder, 4, 64, true);
        let free = paged.store.free_groups();
        if adopts {
            want = run(&reference, false);
            run(&paged, false);
        }
        assert_eq!(want.1 > Some(0), adopts);
        assert_eq!(run(&paged, true), want, "adopts: {adopts}");
        assert_eq!(held_by_tree(&paged), 0, "adopts: {adopts}");
        assert_eq!(paged.store.free_groups(), free, "a page leaked");
    }
}

/// `/admin/models/load` on a paged server: a model of another geometry
/// is refused and the old one serves on, one that fits is swapped in and
/// the old one's pages come back.
///
/// Sabotage: leave `check_paged_swap` out of the load task, or `retire`
/// out of `swap_active`; red.
#[test]
fn a_load_takes_a_model_the_store_fits_and_refuses_another() {
    let fixture = |name: &str| {
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../frink-models/tests/fixtures/"
        );
        format!("{dir}{name}")
    };
    let LoadedModel::Gguf(first) = load_from_path(&fixture("idefics3_text_tiny.gguf"))
        .unwrap()
        .model
    else {
        panic!("a decoder")
    };
    let paged = paged_config_with_radix(&first.decoder, 4, 64, true);
    let free = paged.store.free_groups();
    let (loaded, batcher, ceiling) = crate::activate_loaded_model(
        LoadedModel::Gguf(first),
        false,
        None,
        Some(&paged),
        None,
        None,
    );
    let mut state = crate::tests::test_state(
        crate::tests::test_model_full_byte_vocab(),
        crate::ResponseCache::new(16, std::time::Duration::from_secs(60)),
    );
    state.paged_kv = Some(paged.clone());
    let state = Arc::new(state);
    state.swap_active(Some(Arc::new(crate::ActiveModel {
        load: crate::loaded::LoadId::next(),
        id: Some("first".into()),
        loaded,
        batcher,
        ceiling,
        checkpoint_path: None,
        sampling: Default::default(),
    })));
    let serving = || state.active().unwrap().id.clone().unwrap();
    let load = |name: &str| {
        let task: Arc<Task> = state.tasks.create(TaskKind::Load, name);
        crate::admin::run_load_task(Arc::clone(&state), task, name.into(), fixture(name), None);
    };

    load("gemma3_text_tiny.gguf");
    assert_eq!(serving(), "first");
    let (_, why) = state.last_load_error().expect("refused");
    assert!(why.contains("FRINK_PAGED_KV_BLOCKS"), "{why}");

    let active = state.active().unwrap();
    let decoder = active.generative().unwrap().gguf_decoder().unwrap();
    let tokens = [1usize, 2, 3, 4, 5, 6, 7, 8];
    let mut lease =
        super::super::acquire_paged_caches(decoder, &paged, &tokens[..], 12, Default::default())
            .unwrap();
    super::super::publish_to_radix(&mut lease, &tokens[..], 4);
    drop(lease);
    assert_eq!(held_by_tree(&paged), 8);
    load("idefics3_text_tiny.gguf");
    assert_eq!(serving(), "idefics3_text_tiny.gguf");
    assert_eq!(state.last_load_error(), None);
    assert_eq!(held_by_tree(&paged), 0);
    assert_eq!(paged.store.free_groups(), free);
}
