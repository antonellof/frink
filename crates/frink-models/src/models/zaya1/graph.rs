//! `graph::graph` (`zaya1.cpp:285-345`): one body for a decode step (a batch
//! of one) and a prompt's ubatch. On the device the walk is
//! `frink_metal::zaya1::run_batch`'s.

use frink_core::matmul::rms_norm;

use super::{Zaya1Engine, Zaya1State};
use crate::decoder::StepFailed;
use crate::models::deepseek4::graph::mul_mat;

/// `build_norm(x, w, NULL, LLM_NORM_RMS)` of every row.
pub(super) fn norm_rows(x: &[f32], weight: &[f32], eps: f32) -> Vec<f32> {
    x.chunks_exact(weight.len())
        .flat_map(|row| rms_norm(row, weight, eps))
        .collect()
}

/// Runs `tokens` as one ubatch after what `state` holds, and returns the
/// last one's logits when `want_logits`. Nothing after a batch that the
/// device failed ([`Zaya1State::failed`]).
pub(super) fn forward(
    engine: &Zaya1Engine,
    tokens: &[usize],
    start_pos: usize,
    state: &mut Zaya1State,
    want_logits: bool,
) -> Vec<f32> {
    if state.failed.is_none() && engine.batch_fails() {
        state.failed = Some(StepFailed::Device("a test said so".to_string()));
    }
    if state.failed.is_some() {
        return Vec::new();
    }
    let (hp, w) = (&engine.hp, &engine.weights);
    assert_eq!(
        start_pos, state.n_past,
        "ZAYA1's convolutions are fed in order"
    );
    let n = tokens.len();
    let mut stream = Vec::with_capacity(n * hp.n_embd);
    for &t in tokens {
        assert!(
            t < hp.n_vocab,
            "token {t} is outside the {}-token vocabulary",
            hp.n_vocab
        );
        let row = w.tok_embd.dequant_row(t);
        let scaled = row.iter().zip(&w.in_bias).zip(&w.in_scale);
        stream.extend(scaled.map(|((x, b), s)| (x + b) * s));
    }
    state.n_past += n;
    #[cfg(feature = "metal")]
    if let Some(device) = &mut state.device {
        let logits = super::metal::forward(engine, device, &stream, want_logits);
        return logits.unwrap_or_else(|why| {
            state.failed = Some(StepFailed::Device(why));
            Vec::new()
        });
    }
    let mut router_state = None;
    for (il, (layer, cache)) in w.layers.iter().zip(&mut state.layers).enumerate() {
        let cur = norm_rows(&stream, &layer.attn_norm, hp.rms_eps);
        let graph = engine.attn_graph(n);
        let mut cur = layer.attn.forward(hp, cache, &cur, start_pos, graph);
        // `inp_out_ids` (`:309-315`): past the last attention only the row
        // that is asked for goes on, and with it the router's state.
        if il + 1 == hp.n_layer {
            let from = match want_logits {
                true => n - 1,
                false => n,
            };
            cur.drain(..from * hp.n_embd);
            stream.drain(..from * hp.n_embd);
            if let Some(r) = &mut router_state {
                Vec::drain(r, ..from * hp.n_router);
            }
        }
        layer.attn_residual.join(&cur, &mut stream);
        let cur = norm_rows(&stream, &layer.ffn_norm, hp.rms_eps);
        let out = layer.moe.forward(&cur, &mut router_state, hp.rms_eps);
        layer.ffn_residual.join(&out, &mut stream);
    }
    if !want_logits {
        return Vec::new();
    }
    let last = norm_rows(&stream, &w.output_norm, hp.rms_eps);
    mul_mat(engine.output(), &last, 1)
}
