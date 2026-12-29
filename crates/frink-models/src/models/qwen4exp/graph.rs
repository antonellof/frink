//! `graph::graph` (`qwen4exp.cpp:526-656`): one body for a decode step (a
//! batch of one) and a prompt's ubatch.

use super::{hc, LayerState, Mixer, Qwen4expEngine, Qwen4expState};
use crate::models::deepseek4::graph::mul_mat;

/// Runs `tokens` as one ubatch after what `state` holds, and returns the
/// last one's logits when `want_logits`.
pub(super) fn forward(
    engine: &Qwen4expEngine,
    tokens: &[usize],
    start_pos: usize,
    state: &mut Qwen4expState,
    want_logits: bool,
) -> Vec<f32> {
    let (hp, w) = (&engine.hp, &engine.weights);
    assert_eq!(
        start_pos, state.n_past,
        "Qwen4's recurrent layers are fed in order"
    );
    let (mut n, d, eps) = (tokens.len(), hp.n_embd, hp.rms_eps);
    let width = hp.streams * d;
    let mut streams = Vec::with_capacity(n * width);
    for &t in tokens {
        assert!(
            t < hp.n_vocab,
            "token {t} is outside the {}-token vocabulary",
            hp.n_vocab
        );
        let row = w.tok_embd.dequant_row(t);
        (0..hp.streams).for_each(|_| streams.extend_from_slice(&row));
    }
    let found = match (&w.ple, &mut state.ple) {
        (Some(ple), Some(s)) => ple.lookup(s, tokens),
        _ => Vec::new(),
    };
    for (il, (layer, cache)) in w.layers.iter().zip(&mut state.layers).enumerate() {
        if let (Some(ple), Some(s)) = (&w.ple, &mut state.ple) {
            if ple.layer == il {
                ple.add(s, &found, &mut streams, n, eps);
            }
        }
        let hc::Reduced { cur, mut inject } = layer.hc_attn.read(&streams, n, d, eps);
        let mut out = match (&layer.mixer, cache) {
            (Mixer::Linear(g), LayerState::Linear(s)) => g.forward_rows(&cur, n, s, eps),
            (Mixer::Full(a), LayerState::Full(c)) => {
                a.forward(hp, c, &cur, n, start_pos, engine.attn_graph(n))
            }
            _ => unreachable!("new_state builds each layer's own kind"),
        };
        frink_core::ggml_f32::zz_dump("mixer_out", &out);
        if il + 1 == hp.n_layer {
            // The rest is per token, so upstream runs it for the rows that
            // give an answer alone (`crop_before_nextn`).
            state.n_past += n;
            if !want_logits {
                return Vec::new();
            }
            out.drain(..(n - 1) * d);
            inject.drain(..(n - 1) * hp.streams);
            streams.drain(..(n - 1) * width);
            n = 1;
        }
        hc::write(&mut streams, &out, &inject, d);
        frink_core::ggml_f32::zz_dump("streams", &streams);
        let hc::Reduced { cur, inject } = layer.hc_ffn.read(&streams, n, d, eps);
        let out = layer.ffn.forward(hp, &cur, n);
        frink_core::ggml_f32::zz_dump("ffn_out", &out);
        hc::write(&mut streams, &out, &inject, d);
        frink_core::ggml_f32::zz_dump("streams", &streams);
    }
    mul_mat(engine.output(), &w.head.collapse(&streams, n, d, eps), n)
}
