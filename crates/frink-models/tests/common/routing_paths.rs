//! Every way the generic decoder runs tokens, and what an onlooker is told
//! about each (`frink_models::routing_watch`), against the choices the
//! fixture's own numbers give (`streamed_moe::StillStream`).

use std::sync::Arc;

use frink_core::cache::KvCache;
use frink_models::routing_watch::Watching;
use frink_models::{Decoder, Engine};

use super::streamed_moe::{config, StillStream, N_VOCAB};

/// One way to run tokens: it returns the ones the layers routed.
pub type Path = (&'static str, fn(&Arc<Decoder>) -> Vec<usize>);

fn prompt(n: usize, seed: usize) -> Vec<usize> {
    (0..n).map(|i| (i * 29 + 7 * seed + 3) % N_VOCAB).collect()
}

fn one_token(d: &Arc<Decoder>) -> Vec<usize> {
    let mut kv = d.config.new_kv_caches();
    d.forward_token(41, 0, &mut kv);
    vec![41]
}

/// Asked for every row: for the last one alone, the last layer runs one.
fn a_batch(d: &Arc<Decoder>, n: usize) -> Vec<usize> {
    let tokens = prompt(n, 1);
    d.forward_batch(&tokens, 0, &mut d.config.new_kv_caches());
    tokens
}

/// One row each of three sequences, on empty caches.
fn lanes(d: &Arc<Decoder>) -> Vec<usize> {
    let tokens = vec![3, 41, 59];
    let mut kv: Vec<Vec<KvCache>> = tokens.iter().map(|_| d.config.new_kv_caches()).collect();
    d.forward_multi_seq(&tokens, &[0, 0, 0], &mut kv);
    tokens
}

pub const PATHS: [Path; 4] = [
    ("one token", one_token),
    ("a short prompt", |d| a_batch(d, 5)),
    ("a long prompt", |d| a_batch(d, 40)),
    ("several sequences", lanes),
];

/// Every selection known, layer by layer.
pub fn known(d: &Decoder) -> Vec<Vec<u64>> {
    let layers = d.expert_map().layers;
    let mut out = vec![Vec::new(); layers.len()];
    for (l, out) in layers.iter().zip(&mut out) {
        l.counts.known_into(out);
    }
    out
}

pub fn watch(d: &Decoder) -> Watching {
    let layers = d.expert_map().layers;
    Watching::start(layers.into_iter().map(|l| l.counts).collect())
}

pub fn load(still: &StillStream, budget: Option<u64>) -> Arc<Decoder> {
    crate::common::backend();
    let cfg = config(&still.path);
    let d = Decoder::from_gguf_with_expert_cache(&still.path, cfg, budget);
    Arc::new(d.expect("the fixture loads"))
}

pub fn expert_bytes(d: &Decoder) -> u64 {
    let moes = d.layers.iter().map(|l| &l.moe);
    moes.flat_map(|m| (0..m.n_experts()).map(|e| m.expert_bytes(e) as u64))
        .sum()
}

/// Runs `path` watched and unwatched on models of their own. Watched, the
/// layers' choices are the fixture's. Unwatched, either they are counted
/// all the same or the layers say that some are missing. Returns whether
/// they were counted.
pub fn check(still: &StillStream, budget: Option<u64>, (name, run): Path) -> bool {
    let d = load(still, budget);
    let watching = watch(&d);
    let tokens = run(&d);
    assert_eq!(known(&d), still.uses(&tokens), "{name}, budget {budget:?}");
    assert!(watching.counts().iter().all(|c| !c.is_partial()), "{name}");
    drop(watching);

    let d = load(still, budget);
    let tokens = run(&d);
    let counted = known(&d) == still.uses(&tokens);
    for l in d.expert_map().layers {
        assert_ne!(l.counts.is_partial(), counted, "{name}, layer {}", l.block);
    }
    counted
}

/// Greedy tokens and logits after a prompt, on one path after the other.
pub fn greedy(d: &Decoder, prompt_len: usize) -> Vec<Vec<f32>> {
    let tokens = prompt(prompt_len, 2);
    let mut kv = d.config.new_kv_caches();
    let mut rows = vec![d.forward_batch_last(&tokens, 0, &mut kv)];
    for step in 0..12 {
        let next = argmax(rows.last().unwrap());
        rows.push(d.forward_token(next, tokens.len() + step, &mut kv));
    }
    rows
}

pub fn argmax(row: &[f32]) -> usize {
    (0..row.len())
        .max_by(|&a, &b| row[a].total_cmp(&row[b]))
        .expect("a vocabulary")
}

/// Greedy runs of the ordinary fixture at `path`, watched and not: the same
/// bits, and the policy's own counts and scores the same.
pub fn assert_watching_changes_nothing(path: &std::path::PathBuf, budget: Option<u64>) {
    crate::common::backend();
    let load =
        || Decoder::from_gguf_with_expert_cache(path, config(path), budget).expect("the fixture");
    let policy = |d: &Decoder| -> Vec<(Vec<u64>, Vec<u64>)> {
        let layers = d.expert_map().layers.into_iter().map(|l| l.counts);
        layers
            .map(|c| {
                let recent = (0..c.n_experts()).map(|e| c.recent(e)).collect();
                (c.totals(), recent)
            })
            .collect()
    };
    for n in [5, 40] {
        let (plain, seen) = (load(), load());
        let want = greedy(&plain, n);
        let watching = watch(&seen);
        let got = greedy(&seen, n);
        drop(watching);
        assert!(got == want, "a prompt of {n}: watching moved the logits");
        assert_eq!(policy(&seen), policy(&plain), "a prompt of {n}");
    }
}
