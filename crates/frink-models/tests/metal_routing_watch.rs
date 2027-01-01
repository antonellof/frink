//! What an onlooker is told a model's routers chose, on Metal
//! (`frink_models::routing_watch`, `frink_metal::routed_log`): the launches
//! that route a whole batch on the device hand their choices over while
//! somebody watches, and say afterwards that they did not while nobody did.
//!
//! `cargo test -p frink-models --features metal --test metal_routing_watch -- --ignored`

#![cfg(feature = "metal")]

mod common;
#[path = "common/routing_paths.rs"]
mod routing_paths;
#[path = "common/stored_q8_0.rs"]
mod stored_q8_0;
#[path = "common/streamed_moe.rs"]
mod streamed_moe;

use std::sync::Arc;

use common::{graph_fixture_names, pin_backend, try_load_graph_fixture, Backend, GRAPH_PROMPT};
use frink_models::routing_watch::Watching;
use frink_models::{Decoder, Engine};
use routing_paths::{
    argmax, assert_watching_changes_nothing, check, expert_bytes, known, load, watch, PATHS,
};
use streamed_moe::StillStream;

/// Held by every test: one counts the process's encoders and waits.
static ONE_AT_A_TIME: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn metal() -> Option<std::sync::MutexGuard<'static, ()>> {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return None;
    }
    let guard = ONE_AT_A_TIME.lock().unwrap_or_else(|p| p.into_inner());
    pin_backend(Backend::Metal);
    Some(guard)
}

/// Resident and streamed at half and a quarter of the experts' bytes. The
/// last column is what the page and the docs say about each path: whether it
/// is counted with nobody watching.
///
/// Sabotage: bind the shared `route_ids` in `encode_moe_prefill_ffn` whatever
/// the slot says; red.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn every_path_reports_the_experts_the_file_says_it_uses() {
    let Some(_alone) = metal() else { return };
    let still = StillStream::write("watch-metal");
    let total = expert_bytes(&load(&still, None));
    let mut counted = Vec::new();
    for budget in [None, Some(total / 2), Some(total / 4)] {
        counted.push(PATHS.map(|path| (path.0, check(&still, budget, path))));
    }
    std::fs::remove_file(&still.path).ok();
    eprintln!("counted unwatched, resident, half, quarter: {counted:#?}");
    for row in &counted {
        assert!(row[0].1, "decode alone feeds the policy");
    }
    assert!(!counted[0][2].1, "the resident stack counts for onlookers");
}

/// Steps the device chooses the tokens of, two in flight: each step's
/// experts arrive with its tokens, and a step nobody waited for is not
/// reported.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_greedy_run_reports_each_step_as_it_is_waited_for() {
    let Some(_alone) = metal() else { return };
    let still = StillStream::write("watch-metal-greedy");
    let steps = |watched: bool| -> Vec<Vec<usize>> {
        // The step gathers its rows from a quantized table.
        let cfg = streamed_moe::config(&still.path);
        let mut d = Decoder::from_gguf(&still.path, cfg).expect("the fixture loads");
        for m in [&mut d.embedding, &mut d.output_head] {
            let rows = m.rows();
            stored_q8_0::store_as_q8_0(m, rows);
        }
        let d = Arc::new(d);
        assert!(d.chooses_on_device(), "or this tests nothing");
        let kv = (0..3).map(|_| d.config.new_kv_caches()).collect();
        let watching = watched.then(|| watch(&d));
        let mut fed = vec![3, 41, 59];
        let run = d.launch_greedy(&fed, vec![0; 3], kv);
        let mut run = run.unwrap_or_else(|_| panic!("the device serves it"));
        let mut all = vec![fed.clone()];
        let mut before = known(&d);
        for step in 0..6 {
            assert!(run.launch_next());
            let next = run.wait_oldest().expect("the device finished");
            let next: Vec<usize> = next
                .into_iter()
                .map(|id| id.expect("finite scores"))
                .collect();
            let after = known(&d);
            if watched {
                let delta: Vec<Vec<u64>> = after
                    .iter()
                    .zip(&before)
                    .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a - b).collect())
                    .collect();
                // As the quantized table gives them.
                let rows: Vec<_> = fed.iter().map(|&t| d.embedding.dequant_row(t)).collect();
                assert_eq!(delta, still.uses_of(&rows), "step {step}");
            }
            before = after;
            fed = next;
            all.push(fed.clone());
        }
        run.finish();
        assert_eq!(known(&d), before, "a step thrown away was counted");
        let partial = d.expert_map().layers.iter().any(|l| l.counts.is_partial());
        assert_eq!(partial, !watched);
        drop(watching);
        all
    };
    assert_eq!(steps(true), steps(false), "watching changed a token");
    std::fs::remove_file(&still.path).ok();
}

/// Bit for bit, on a model whose experts matter, and with the store's
/// policy none the wiser.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn watching_changes_no_logit_and_no_count_of_the_policy() {
    let Some(_alone) = metal() else { return };
    let path = streamed_moe::write_fixture("watch-metal-same", 256);
    let d = Decoder::from_gguf(&path, streamed_moe::config(&path)).unwrap();
    let total = expert_bytes(&d);
    for budget in [None, Some(total / 2), Some(total / 4)] {
        assert_watching_changes_nothing(&path, budget);
    }
    std::fs::remove_file(&path).ok();
}

/// What a watched launch asks of the device is what an unwatched one does:
/// the same dispatches, the same waits and no barrier more.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn watching_adds_no_dispatch_and_no_wait() {
    let Some(_alone) = metal() else { return };
    let path = streamed_moe::write_fixture("watch-metal-cost", 256);
    let d = Arc::new(Decoder::from_gguf(&path, streamed_moe::config(&path)).unwrap());
    let cost = || {
        let count = || {
            let s = frink_metal::metal_encode_stats();
            let waits = frink_metal::metal_waits_on_this_thread();
            [s.dispatches, waits, s.barriers]
        };
        let before = count();
        d.forward_batch(&[3, 41, 59, 26, 88], 0, &mut d.config.new_kv_caches());
        let after = count();
        [0, 1, 2].map(|i| after[i] - before[i])
    };
    cost();
    let plain = cost();
    assert!(plain[0] > 0, "the device ran it");
    let watching = watch(&d);
    let watched = cost();
    assert_eq!(watched[..2], plain[..2]);
    assert!(
        watched[2] <= plain[2],
        "a barrier more: {watched:?} {plain:?}"
    );
    drop(watching);
    std::fs::remove_file(&path).ok();
}

/// Every graph fixture that routes, whatever stack serves it: watched, no
/// path leaves a choice uncounted, and each layer used its experts for each
/// row it ran. Recurrent, hybrid, gpt-oss and shared-expert models among
/// them.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn no_fixture_routes_unseen_while_watched() {
    let Some(_alone) = metal() else { return };
    let mut routed = Vec::new();
    for name in graph_fixture_names() {
        let Ok(d) = try_load_graph_fixture(&name) else {
            continue;
        };
        // The device's stacks have no kernel for the fixtures' F32.
        let d = stored_q8_0::stored_as_q8_0(d);
        let map = d.expert_map();
        if map.layers.is_empty() || d.config.vocab_size <= 40 {
            continue;
        }
        let watching = watch(&d);
        let mut kv = d.config.new_kv_caches();
        let long: Vec<usize> = (0..40).map(|i| (i * 7 + 3) % 40).collect();
        let last = d.forward_batch(&long, 0, &mut kv).pop().unwrap();
        d.forward_token(argmax(&last), long.len(), &mut kv);
        for (l, uses) in map.layers.iter().zip(known(&d)) {
            let (sum, used) = (uses.iter().sum::<u64>(), l.used as u64);
            let rows = long.len() as u64 + 1;
            assert_eq!(sum % (used * rows), 0, "{name}, layer {}", l.block);
            assert!(sum > 0, "{name}, layer {}", l.block);
        }
        assert!(watching.counts().iter().all(|c| !c.is_partial()), "{name}");
        routed.push(name);
    }
    eprintln!("{} fixtures route: {routed:?}", routed.len());
    for name in ["qwen35moe_fused", "lfm2moe", "qwen3moe"] {
        assert!(routed.iter().any(|r| r == name), "{name} did not run");
    }
}

/// The engines with a device run of their own, against their host
/// bodies on the same tokens, one token at a time and in a batch.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn the_dedicated_device_runs_report_what_the_host_chooses() {
    let Some(_alone) = metal() else { return };
    fn counts<E: Engine>(engine: &E, state: &mut E::State) -> Vec<Vec<u64>> {
        let layers = engine.expert_map().layers;
        let read = || -> Vec<Vec<u64>> {
            let mut out = vec![Vec::new(); layers.len()];
            for (l, out) in layers.iter().zip(&mut out) {
                l.counts.known_into(out);
            }
            out
        };
        let before = read();
        let watching = Watching::start(layers.iter().map(|l| l.counts.clone()).collect());
        engine.prefill(&GRAPH_PROMPT, 0, state);
        engine.forward_token(GRAPH_PROMPT[1], GRAPH_PROMPT.len(), state);
        assert!(watching.counts().iter().all(|c| !c.is_partial()));
        let after = read();
        after
            .iter()
            .zip(&before)
            .map(|(a, b)| a.iter().zip(b).map(|(a, b)| a - b).collect())
            .collect()
    }
    let device = common::qwen4exp::load_on_metal("qwen4exp");
    let mut state = device.new_state();
    let got = counts(&device, &mut state);
    // An f32 cache keeps a sequence on the host.
    let host = common::qwen4exp::load("qwen4exp", None);
    let mut state = host.new_state();
    assert!(!state.on_device());
    assert_eq!(got, counts(&host, &mut state), "qwen4exp");
    assert_eq!(device.expert_map().placement.device.as_str(), "metal");
    assert_eq!(host.expert_map().placement.device.as_str(), "cpu");

    for name in ["glm5_next", "glm5_next_open"] {
        let mut engine = common::glm5_next::load(name, None);
        let mut state = engine.new_state();
        assert!(!state.on_device(), "{name}");
        assert_eq!(
            engine.expert_map().placement.device.as_str(),
            "cpu",
            "{name}"
        );
        let want = counts(&engine, &mut state);
        engine.kv_dtype = frink_core::kv_store::KvDtype::F16;
        let mut state = engine.new_state();
        assert!(state.on_device(), "{name}");
        assert_eq!(
            engine.expert_map().placement.device.as_str(),
            "metal",
            "{name}"
        );
        assert_eq!(counts(&engine, &mut state), want, "{name}");
        assert!(want.iter().flatten().sum::<u64>() > 0, "{name}");
    }

    for name in [
        "glm_dsa_topk",
        "deepseek32",
        "dots3note",
        "mistral_large4",
        "glm_loop",
        "kimi_linear",
        "kimi_k3",
        "kimi_k31",
        "bailingmoe3",
        "raon1",
        "xing4_0",
        "hy_v4",
        "hy_v4_flash",
        "hy_v4_flash_engram",
    ] {
        let mut engine = common::mla_dsa::load(name).expect("loads");
        let mut state = engine.new_state();
        assert!(state.on_device(), "{name}");
        assert_eq!(engine.expert_map().placement.device.as_str(), "metal");
        let got = counts(&engine, &mut state);
        engine.kv_dtype = frink_core::kv_store::KvDtype::F32;
        let mut state = engine.new_state();
        assert!(!state.on_device(), "{name}");
        assert_eq!(got, counts(&engine, &mut state), "{name}");
        assert!(got.iter().flatten().sum::<u64>() > 0, "{name}");
    }

    // Counted whether or not somebody watches, resident and streamed.
    for budget in [None, Some(16 << 10)] {
        let name = "deepseek4_q8";
        let mut engine = common::deepseek4::load(name, budget);
        engine.kv_dtype = frink_core::kv_store::KvDtype::F32;
        let mut state = engine.new_state();
        assert!(!state.on_device());
        let want = counts(&engine, &mut state);
        assert_eq!(engine.expert_map().placement.device.as_str(), "cpu");
        engine.kv_dtype = frink_core::kv_store::KvDtype::F16;
        let mut state = engine.new_state();
        assert!(state.on_device());
        assert_eq!(counts(&engine, &mut state), want, "{name} at {budget:?}");
        let placement = engine.expert_map().placement;
        assert_eq!(placement.device.as_str(), "metal");
        assert_eq!(placement.on_cpu.is_some(), budget.is_some());
    }

    // Its core layers run more than once a token.
    let name = "inkling2_loop_metal";
    {
        let file = frink_gguf::ShardedGguf::open(common::graph_fixture_path(name)).unwrap();
        let engine = frink_models::models::inkling2::load_inkling2_engine(&file).unwrap();
        let mut state = engine.new_state();
        assert!(state.on_device(), "{name}");
        let got = counts(&engine, &mut state);
        assert!(state.on_device(), "{name} went to the host");
        assert!(got.iter().flatten().sum::<u64>() > 0);
        let want = counts(&engine, &mut engine.host_state());
        assert_eq!(got, want, "{name}");
    }
}
