//! Steps whose tokens the device chooses, launched one after another
//! before any is read (`decoder/greedy_steps.rs`), against the batch's
//! ordinary step over the same tokens, which `metal_multi_seq` holds to
//! each sequence's own decode.
//!
//! `cargo test -p frink-models --features metal --test metal_greedy_steps -- --ignored`

#![cfg(feature = "metal")]

mod common;
#[path = "common/stored_q8_0.rs"]
mod stored_q8_0;
#[path = "common/streamed_moe.rs"]
mod streamed_moe;

use std::sync::Arc;

use common::{graph_fixture_names, try_load_graph_fixture};
use frink_core::cache::KvCache;
use frink_core::weight_matrix::WeightMatrix;
use frink_models::config::test_dense_fixture;
use frink_models::{Decoder, GreedyRun};
use stored_q8_0::{store_as_q8_0, stored_as_q8_0};

/// The host's final norm and the device's round apart, so two logits this
/// close may be chosen between either way.
const TOL: f32 = 1e-4;

fn metal() -> bool {
    if frink_metal::gpu::probe().is_none() {
        eprintln!("skip: no Metal GPU detected");
        return false;
    }
    common::pin_backend(common::Backend::Metal);
    true
}

/// [`stored_as_q8_0`], and the two ends of the model with it.
fn whole_as_q8_0(d: Decoder) -> Decoder {
    let mut d = stored_as_q8_0(d);
    if d.config.hidden_dim.is_multiple_of(32) {
        for m in [&mut d.embedding, &mut d.output_head] {
            let rows = m.rows();
            store_as_q8_0(m, rows);
        }
    }
    d
}

/// Prompts of different lengths, so no two rows share a position.
fn prompts(vocab: usize) -> Vec<Vec<usize>> {
    [(6usize, 5usize), (3, 7), (9, 11)]
        .iter()
        .map(|&(len, stride)| {
            (0..len)
                .map(|i| 3 + (i * stride + len) % (vocab - 3))
                .collect()
        })
        .collect()
}

fn prefilled(d: &Decoder, prompts: &[Vec<usize>]) -> Vec<Vec<KvCache>> {
    prompts
        .iter()
        .map(|p| {
            let mut caches = d.config.new_kv_caches();
            d.forward_batch_last(p, 0, &mut caches);
            caches
        })
        .collect()
}

/// The host's greedy rule.
fn argmax(row: &[f32]) -> usize {
    let mut best = 0;
    for (i, v) in row.iter().enumerate() {
        if *v > row[best] {
            best = i;
        }
    }
    best
}

/// The batch's ordinary step, fed what the run was, holding every token it
/// chose to the host's choice.
struct Beside<'a> {
    d: &'a Decoder,
    kv: Vec<Vec<KvCache>>,
    fed: Vec<usize>,
    at: Vec<usize>,
}

impl Beside<'_> {
    fn hold(&mut self, what: &str, chosen: &[Option<usize>]) {
        let chosen: Vec<usize> = chosen.iter().map(|id| id.expect("finite scores")).collect();
        let rows = self.d.forward_multi_seq(&self.fed, &self.at, &mut self.kv);
        for (i, (row, &id)) in rows.iter().zip(&chosen).enumerate() {
            let want = argmax(row);
            let gap = row[want] - row[id];
            assert!(
                id == want || gap <= TOL * row[want].abs().max(1.0),
                "{what}, sequence {i}: chose {id}, not {want}, {gap} below it"
            );
        }
        self.fed = chosen;
        self.at.iter_mut().for_each(|p| *p += 1);
    }
}

/// `None` when the device does not take the batch.
fn try_start<'a>(d: &'a Arc<Decoder>) -> Option<(Beside<'a>, GreedyRun)> {
    let prompts = prompts(d.config.vocab_size);
    let beside = Beside {
        d,
        kv: prefilled(d, &prompts),
        fed: vec![4, 5, 6],
        at: prompts.iter().map(Vec::len).collect(),
    };
    let kv = prefilled(d, &prompts);
    let run = d.launch_greedy(&beside.fed, beside.at.clone(), kv).ok()?;
    Some((beside, run))
}

fn start<'a>(d: &'a Arc<Decoder>) -> (Beside<'a>, GreedyRun) {
    try_start(d).expect("the device serves it")
}

/// `false` when the device does not take the batch.
fn steps_match(name: &str, d: Decoder) -> bool {
    let d = Arc::new(d);
    let Some((mut beside, mut run)) = try_start(&d) else {
        return false;
    };
    // One step alone, then two in flight at a time, as the server runs them.
    for s in 0..6 {
        let more = s < 5 && run.launch_next();
        assert_eq!(more, s < 5, "{name}");
        let chosen = run.wait_oldest().expect("the device finished");
        beside.hold(&format!("{name}, step {s}"), &chosen);
    }
    // The rows they left are the ordinary step's.
    let mut kv = run.finish();
    for (caches, at) in kv.iter().zip(&beside.at) {
        assert!(caches.iter().all(|c| c.positions() == *at), "{name}");
    }
    let got = d.forward_multi_seq(&beside.fed, &beside.at, &mut kv);
    let want = d.forward_multi_seq(&beside.fed, &beside.at, &mut beside.kv);
    for (g, w) in got.iter().zip(&want) {
        let scale = w.iter().fold(1f32, |m, x| m.max(x.abs()));
        let delta = g.iter().zip(w).map(|(g, w)| (g - w).abs());
        let delta = delta.fold(0f32, common::nan_max);
        assert!(delta <= TOL * scale, "{name}: {delta} after the run");
    }
    true
}

/// Every graph fixture the device serves end to end.
///
/// Sabotage: in `launch_greedy_step`, feed every step the first one's
/// tokens; red. In `GreedyRun::launch_next`, do not move the positions; red.
/// In `encode_argmax`'s caller, one row for all; red.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn every_fixture_the_device_serves_chooses_what_the_host_chooses() {
    if !metal() {
        return;
    }
    let mut served = Vec::new();
    for name in graph_fixture_names() {
        let Ok(d) = try_load_graph_fixture(&name) else {
            continue;
        };
        let d = whole_as_q8_0(d);
        if d.config.vocab_size > 8 && d.chooses_on_device() && steps_match(&name, d) {
            served.push(name);
        }
    }
    eprintln!("served on the device: {} {served:?}", served.len());
    for name in ["dflash_target", "qwen3_yarn"] {
        assert!(served.iter().any(|s| s == name), "{name} fell to the host");
    }
}

fn wide() -> Decoder {
    let mut cfg = test_dense_fixture();
    cfg.n_heads = 4;
    cfg.n_kv_heads = 2;
    cfg.head_dim = 64;
    cfg.hidden_dim = 256;
    cfg.moe.hidden_dim = 256;
    cfg.moe.expert_ffn_dim = 512;
    Decoder::new_random_small_q8_0(cfg, 3, 256)
}

/// Routed experts, whose scratch the thread's other launches write from the
/// CPU. A model that streams them pins them for one launch and is refused.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn resident_experts_choose_what_the_host_chooses() {
    if !metal() {
        return;
    }
    let path = streamed_moe::write_fixture("greedy-steps", 256);
    let config = streamed_moe::config(&path);
    let resident = Decoder::from_gguf(&path, config.clone()).expect("resident load");
    assert!(steps_match("resident experts", whole_as_q8_0(resident)));
    let cache = Some(64 << 20);
    let streamed = Decoder::from_gguf_with_expert_cache(&path, config, cache).expect("streamed");
    assert!(!whole_as_q8_0(streamed).chooses_on_device());
    std::fs::remove_file(&path).ok();
}

/// A run stops where a sequence's device KV is full, and the next one, with
/// nothing in flight, moves it.
///
/// Sabotage: in `arena_has_room`, leave the capacity out; red.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_run_stops_where_the_device_kv_is_full() {
    if !metal() {
        return;
    }
    let d = Arc::new(wide());
    let (mut beside, mut run) = start(&d);
    let mut launched = 1;
    while run.launch_next() {
        launched += 1;
        assert!(launched < 10_000, "the KV has no end");
        let chosen = run.wait_oldest().expect("the device finished");
        beside.hold(&format!("step {launched}"), &chosen);
    }
    let chosen = run.wait_oldest().expect("the device finished");
    beside.hold("the last step", &chosen);
    let kv = run.finish();
    let run = d.launch_greedy(&beside.fed, beside.at.clone(), kv);
    let mut run = run.unwrap_or_else(|_| panic!("the device serves it"));
    assert!(run.launch_next(), "there is room again");
    for s in 0..2 {
        let chosen = run.wait_oldest().expect("the device finished");
        beside.hold(&format!("moved, step {s}"), &chosen);
    }
}

/// Steps thrown away are as if they had not run.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn rows_taken_back_leave_no_trace() {
    if !metal() {
        return;
    }
    let d = Arc::new(wide());
    let (mut beside, mut run) = start(&d);
    assert!(run.launch_next() && run.launch_next());
    let chosen = run.wait_oldest().expect("the device finished");
    beside.hold("the step kept", &chosen);
    // Two steps are never read.
    let mut kv = run.finish();
    for (caches, &at) in kv.iter_mut().zip(&beside.at) {
        assert!(caches.iter().all(|c| c.rows() == at + 2));
        d.truncate_kv(caches, at);
    }
    // Other tokens over the rows taken back.
    beside.fed = vec![9, 8, 7];
    let run = d.launch_greedy(&beside.fed, beside.at.clone(), kv);
    let mut run = run.unwrap_or_else(|_| panic!("the device serves it"));
    assert!(run.launch_next());
    for s in 0..2 {
        let chosen = run.wait_oldest().expect("the device finished");
        beside.hold(&format!("after, step {s}"), &chosen);
    }
}

/// What the device does not choose for, and what gives the KV back.
#[test]
#[ignore = "needs an Apple Metal GPU"]
fn a_model_that_changes_its_logits_after_the_head_is_refused() {
    if !metal() {
        return;
    }
    assert!(wide().chooses_on_device());
    type Change = fn(&mut Decoder);
    let changes: [(&str, Change); 5] = [
        ("a bias", |d| {
            d.output_bias = Some(vec![0.0; d.output_head.rows()])
        }),
        ("a multiplier", |d| d.config.logit_multiplier = Some(0.5)),
        ("a cap", |d| {
            d.config.final_logit_softcap = Some(frink_models::logit_cap::LogitCap::Tanh(30.0))
        }),
        ("a scaled embedding", |d| {
            d.config.embedding_scale = Some(2.0)
        }),
        ("an F32 embedding", |d| {
            let rows: Vec<f32> = (0..d.embedding.rows())
                .flat_map(|r| d.embedding.dequant_row(r))
                .collect();
            let shape = vec![d.embedding.rows(), d.embedding.cols()];
            d.embedding = WeightMatrix::F32(frink_core::tensor::Tensor::new(rows, shape));
        }),
    ];
    for (what, change) in changes {
        let mut d = wide();
        change(&mut d);
        assert!(!d.chooses_on_device(), "{what}");
        let d = Arc::new(d);
        let prompts = prompts(256);
        let kv = prefilled(&d, &prompts);
        let at: Vec<usize> = prompts.iter().map(Vec::len).collect();
        let back = d.launch_greedy(&[4, 5, 6], at.clone(), kv);
        let kv = back.err().unwrap_or_else(|| panic!("{what}: launched"));
        for (caches, at) in kv.iter().zip(at) {
            assert!(caches.iter().all(|c| c.rows() == at), "{what}");
        }
    }
}
