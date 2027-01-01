//! What an onlooker is told a model's routers chose, on the CPU
//! (`frink_models::routing_watch`). `metal_routing_watch.rs` is the same on
//! Metal: a process computes on one backend.

mod common;
#[path = "common/routing_paths.rs"]
mod routing_paths;
#[path = "common/streamed_moe.rs"]
mod streamed_moe;

use common::{graph_fixture_path, pin_backend, Backend, GRAPH_PROMPT};
use frink_gguf::ShardedGguf;
use frink_models::routing_watch::Watching;
use frink_models::Engine;
use routing_paths::{assert_watching_changes_nothing, check, expert_bytes, load, PATHS};
use streamed_moe::{StillStream, N_EXPERT, N_LAYER, TOP_K};

/// Held resident and streamed at half and a quarter of the experts' bytes:
/// the choices are the ones the file's own numbers give, and the CPU counts
/// them whether or not anybody looks.
#[test]
fn every_path_reports_the_experts_the_file_says_it_uses() {
    pin_backend(Backend::Cpu);
    let still = StillStream::write("watch-cpu");
    let total = expert_bytes(&load(&still, None));
    for budget in [None, Some(total / 2), Some(total / 4)] {
        for path in PATHS {
            assert!(check(&still, budget, path), "{} went uncounted", path.0);
        }
    }
    std::fs::remove_file(&still.path).ok();
}

#[test]
fn watching_changes_no_logit_and_no_count_of_the_policy() {
    pin_backend(Backend::Cpu);
    let path = streamed_moe::write_fixture("watch-cpu-same", 256);
    let d = frink_models::Decoder::from_gguf(&path, streamed_moe::config(&path)).unwrap();
    let total = expert_bytes(&d);
    for budget in [None, Some(total / 2), Some(total / 4)] {
        assert_watching_changes_nothing(&path, budget);
    }
    std::fs::remove_file(&path).ok();
}

/// The map of a streamed model leads to its store, and what the store says
/// it holds are experts of the map's layers, within the budget.
#[test]
fn a_streamed_model_says_what_it_holds() {
    pin_backend(Backend::Cpu);
    let still = StillStream::write("watch-cpu-held");
    assert!(load(&still, None).expert_map().store.is_none());
    let budget = expert_bytes(&load(&still, None)) / 4;
    let d = load(&still, Some(budget));
    let map = d.expert_map();
    let shape: Vec<_> = map.layers.iter().map(|l| (l.block, l.used)).collect();
    assert_eq!(shape, [0, 1, 2, 3].map(|block| (block, TOP_K)));
    let store = map.store.expect("streamed");
    (PATHS[2].1)(&d);
    let held = store.try_residents().expect("nothing runs");
    assert!(held.bytes > 0 && held.bytes <= store.budget_bytes() as u64);
    assert!(!held.keys.is_empty() && held.keys.len() < N_LAYER * N_EXPERT);
    for k in &held.keys {
        assert!((k.layer as usize) < N_LAYER && (k.expert as usize) < N_EXPERT);
        assert!(d.expert_store().unwrap().is_resident(*k));
    }
    let c = store.counters();
    assert!(c.misses > 0 && c.evictions > 0 && c.bytes_read > 0);
    std::fs::remove_file(&still.path).ok();
}

/// `tokens` through `engine`, watched: every routed layer has used its
/// experts for each row it ran: every token's, or fewer where only the last
/// rows are asked for, or more in a looped layer.
fn reports<E: Engine>(name: &str, engine: &E) {
    let map = engine.expert_map();
    assert!(!map.layers.is_empty(), "{name} routes");
    let watching = Watching::start(map.layers.iter().map(|l| l.counts.clone()).collect());
    let mut state = engine.new_state();
    engine.prefill(&GRAPH_PROMPT, 0, &mut state);
    engine.forward_token(GRAPH_PROMPT[0], GRAPH_PROMPT.len(), &mut state);
    let tokens = GRAPH_PROMPT.len() as u64 + 1;
    let (mut known, mut most) = (Vec::new(), 0);
    for l in &map.layers {
        l.counts.known_into(&mut known);
        let (sum, used) = (known.iter().sum::<u64>(), l.used as u64);
        let rows = sum / used;
        assert!(
            rows >= 2 && sum.is_multiple_of(used),
            "{name} {}: {sum}",
            l.block
        );
        assert!(
            known.iter().all(|&n| n <= rows),
            "{name}: one expert twice in a row"
        );
        most = most.max(rows);
    }
    assert!(most >= tokens, "{name}: {most} rows of {tokens} tokens");
    assert!(watching.counts().iter().all(|c| !c.is_partial()), "{name}");
}

/// The engines beside the generic decoder, by their own loaders.
#[test]
fn every_dedicated_engine_with_experts_reports_them() {
    pin_backend(Backend::Cpu);
    let open = |name: &str| ShardedGguf::open(graph_fixture_path(name)).expect(name);
    let mla = frink_models::mla_gguf_loader::load_mla_engine(&open("deepseek2"));
    reports("deepseek2", &mla.unwrap());
    let glm = frink_models::models::glm_dsa::load_glm_dsa_engine(&open("glm_dsa"));
    reports("glm_dsa", &glm.unwrap());
    for name in ["inkling2", "inkling2_loop"] {
        let engine = frink_models::models::inkling2::load_inkling2_engine(&open(name));
        reports(name, &engine.unwrap());
    }
    for name in ["deepseek4", "deepseek41"] {
        reports(name, &common::deepseek4::load(name, None));
    }
    reports("nemochonk", &common::nemochonk::load("nemochonk", None));
    reports("glm5_next", &common::glm5_next::load("glm5_next", None));
    reports("qwen4exp", &common::qwen4exp::load("qwen4exp", None));
}

/// A token ZAYA1's router sends past the experts counts none of them, and
/// every other one.
#[test]
fn a_token_that_skips_its_expert_is_not_counted() {
    pin_backend(Backend::Cpu);
    let engine = common::zaya1::load("zaya1", true);
    let map = engine.expert_map();
    assert!(map.layers.iter().all(|l| l.used == 1));
    let watching = Watching::start(map.layers.iter().map(|l| l.counts.clone()).collect());
    let mut state = engine.new_state();
    for (pos, &t) in GRAPH_PROMPT.iter().enumerate() {
        engine.forward_token(t, pos, &mut state);
    }
    let mut known = Vec::new();
    let sums = map.layers.iter().map(|l| {
        l.counts.known_into(&mut known);
        known.iter().sum::<u64>()
    });
    let sums: Vec<u64> = sums.collect();
    let all = GRAPH_PROMPT.len() as u64;
    assert!(sums.iter().all(|&n| n > 0 && n <= all), "{sums:?}");
    assert!(sums.iter().any(|&n| n < all), "{sums:?}");
    drop(watching);
}

/// A metis16 token counts in a stored layer once for every pass.
#[test]
fn every_pass_counts_in_the_layer_it_runs_again() {
    pin_backend(Backend::Cpu);
    let engine = common::metis16::load("metis16", true);
    let map = engine.expert_map();
    assert_eq!(map.layers.len(), engine.hp.layers.len());
    let watching = Watching::start(map.layers.iter().map(|l| l.counts.clone()).collect());
    engine.prefill(&GRAPH_PROMPT, 0, &mut engine.new_state());
    let mut known = Vec::new();
    for l in &map.layers {
        l.counts.known_into(&mut known);
        let want = engine.hp.n_pass * l.used * GRAPH_PROMPT.len();
        assert_eq!(known.iter().sum::<u64>(), want as u64, "layer {}", l.block);
    }
    drop(watching);
}

/// Each engine that streams leads to its store by the same method.
#[test]
fn every_engine_that_streams_answers_for_its_store() {
    pin_backend(Backend::Cpu);
    fn held<E: Engine>(name: &str, engine: &E) {
        engine.prefill(&GRAPH_PROMPT, 0, &mut engine.new_state());
        let store = engine.expert_map().store.expect(name);
        assert!(store.counters().bytes_read > 0, "{name}");
        assert_eq!(store.stats().bytes_read, store.counters().bytes_read);
    }
    // The fixtures whose experts are of a kind the store takes, at a budget
    // that holds a few of them.
    let budget = Some(1 << 14);
    held(
        "deepseek4",
        &common::deepseek4::load("deepseek4_q8", budget),
    );
    held(
        "nemochonk",
        &common::nemochonk::load("nemochonk_mxfp4", budget),
    );
    held(
        "glm5_next",
        &common::glm5_next::load("glm5_next_q8", budget),
    );
    held("zaya1", &common::zaya1::streamed("zaya1_q8", budget));
    held("metis16", &common::metis16::streamed("metis16_q8", budget));
    held("qwen4exp", &common::qwen4exp::load("qwen4exp_q8", budget));
}
