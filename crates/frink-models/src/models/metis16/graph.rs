//! `graph::graph` (`metis16.cpp:261-403`): one body for a decode step (a batch
//! of one) and a prompt's ubatch. On the device the walk is
//! `frink_metal::metis16::run_batch`'s.

use frink_core::matmul::rms_norm;

use super::memory::Bank;
use super::{Metis16Engine, Metis16State};
use crate::decoder::StepFailed;
use crate::learned_streams::Streams;
use crate::models::deepseek4::graph::mul_mat;

/// The routing history, halved for every layer since (`:360`).
fn remember(history: &mut Option<Vec<f32>>, summary: &[f32]) {
    *history = Some(match history.take() {
        None => summary.iter().map(|s| s * 0.5).collect(),
        Some(h) => h
            .iter()
            .zip(summary)
            .map(|(h, s)| h * 0.5 + s * 0.5)
            .collect(),
    });
}

/// Runs `tokens` as one ubatch after what `state` holds, and returns the
/// last one's logits when `want_logits`. Nothing after a batch that the
/// device failed ([`Metis16State::failed`]).
pub(super) fn forward(
    engine: &Metis16Engine,
    tokens: &[usize],
    start_pos: usize,
    state: &mut Metis16State,
    want_logits: bool,
) -> Vec<f32> {
    if state.failed.is_none() && engine.batch_fails() {
        state.failed = Some(StepFailed::Device("a test said so".to_string()));
    }
    if state.failed.is_some() {
        return Vec::new();
    }
    let (hp, w) = (&engine.hp, &engine.weights);
    assert_eq!(start_pos, state.n_past, "Mamba-2's layers are fed in order");
    let (n, d, eps) = (tokens.len(), hp.n_embd, hp.rms_eps);
    let mut embedding = Vec::with_capacity(n * d);
    for &t in tokens {
        assert!(
            t < hp.n_vocab,
            "token {t} is outside the {}-token vocabulary",
            hp.n_vocab
        );
        embedding.extend(w.tok_embd.dequant_row(t));
    }
    state.n_past += n;
    #[cfg(feature = "metal")]
    if let Some(device) = &mut state.device {
        let logits = super::metal::forward(engine, device, &embedding, want_logits);
        return logits.unwrap_or_else(|why| {
            state.failed = Some(StepFailed::Device(why));
            Vec::new()
        });
    }
    let mut streams = Streams::apart(embedding, &w.stream_embd, d);
    let mut before_pass = streams.mean();
    let mut bank = Bank::default();
    let mut history: Option<Vec<f32>> = None;
    let mut cont: Option<Vec<f32>> = None;
    let graph = engine.attn_graph(n);

    for (pass, caches) in state.layers.chunks_exact_mut(w.layers.len()).enumerate() {
        let mut left = None;
        for (layer, cache) in w.layers.iter().zip(caches) {
            // The features are of the streams after the read, and the router
            // of this layer takes them, after the mixer has written.
            let retrieved = w.memory.read(&bank, &mut streams, n);
            let mean = streams.mean();
            let inputs = [Some(&*mean), retrieved.as_deref(), None, history.as_deref()];
            let features = w.memory.features(inputs, n);

            let site = &layer.mixer_sites[pass];
            let cur = streams.read(&site.read, 0, eps);
            let mixed = layer.mixer.forward(cache, &cur, n, pass, start_pos, graph);
            streams.write(site, &mixed);

            let site = &layer.ffn_sites[pass];
            let cur = streams.read(&site.read, 0, eps);
            let (out, routed) = layer.moe.forward(&cur, &features, n);
            streams.write(site, &out);

            remember(&mut history, &routed.summary);
            if matches!(layer.mixer, super::mixer::Mixer::Attention(_)) {
                w.memory
                    .write(&mut bank, &streams.mean(), &routed, cont.as_deref());
            }
            left = Some(routed);
        }

        // The end of the pass (`:367-387`).
        let retrieved = w.memory.read(&bank, &mut streams, n);
        if pass + 1 == hp.n_pass {
            // What follows the last read reaches nothing but the memory.
            break;
        }
        let retrieved = retrieved.expect("every pass has an attention layer");
        let left = left.expect("a pass has a layer");
        let mean = streams.mean();
        let diff: Vec<f32> = mean.iter().zip(&before_pass).map(|(a, b)| a - b).collect();
        let inputs = [
            Some(&*mean),
            Some(&*retrieved),
            Some(&*diff),
            history.as_deref(),
        ];
        let features = w.memory.features(inputs, n);
        let now = w
            .continuation
            .read(&mean, &retrieved, &diff, &features, hp.cont_limit, n);
        w.memory.write(&mut bank, &mean, &left, Some(&now));
        cont = Some(now);
        before_pass = mean;
    }
    if !want_logits {
        return Vec::new();
    }
    let mean = streams.mean();
    let last = rms_norm(&mean[(n - 1) * d..], &w.output_norm, eps);
    mul_mat(engine.output(), &last, 1)
}
