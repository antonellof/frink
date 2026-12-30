//! `graph::graph` (`glm5-next.cpp:648-782`): one body for a decode step (a
//! batch of one) and a prompt's ubatch.

use frink_core::matmul::rms_norm;

use super::dsa::Batch;
use super::{Ffn, Glm5NextEngine, Glm5NextState, LayerState, Mixer};
use crate::models::deepseek4::graph::{mul_mat, sublayer};
use crate::models::deepseek4::hc::HC_MULT;
use crate::models::deepseek4::moe::glu;

/// `build_hc_mean` for one token's streams.
pub(super) fn mean(streams: &[f32]) -> Vec<f32> {
    let n_embd = streams.len() / HC_MULT;
    let (first, rest) = streams.split_at(n_embd);
    let mut out = first.to_vec();
    for stream in rest.chunks_exact(n_embd) {
        out.iter_mut().zip(stream).for_each(|(o, s)| *o += s);
    }
    out.iter_mut().for_each(|o| *o *= 1.0 / HC_MULT as f32);
    out
}

/// Runs `tokens` as one ubatch after what `state` holds, and returns the
/// last one's logits when `want_logits`.
pub(super) fn forward(
    engine: &Glm5NextEngine,
    tokens: &[usize],
    start_pos: usize,
    state: &mut Glm5NextState,
    want_logits: bool,
) -> Vec<f32> {
    let (hp, w) = (&engine.hp, &engine.weights);
    assert_eq!(
        start_pos, state.n_past,
        "GLM-5.3-Flash's recurrent layers are fed in order"
    );
    let n = tokens.len();
    let width = HC_MULT * hp.n_embd;
    let mut streams = Vec::with_capacity(n * width);
    for &t in tokens {
        assert!(
            t < hp.n_vocab,
            "token {t} is outside the {}-token vocabulary",
            hp.n_vocab
        );
        let row = w.tok_embd.dequant_row(t);
        (0..HC_MULT).for_each(|_| streams.extend_from_slice(&row));
    }
    // What the last layer with an indexer kept, a list a token.
    let mut kept = Vec::new();
    for (layer, cache) in w.layers.iter().zip(&mut state.layers) {
        let mix = |x: &[f32]| match (&layer.mixer, cache) {
            (Mixer::Linear(k), LayerState::Linear(s)) => k.forward(hp, s, x, n),
            (Mixer::Latent(a), LayerState::Latent(c)) => {
                let batch = Batch {
                    x,
                    n,
                    start: start_pos,
                    graph: engine.attn_graph(n),
                };
                a.forward(hp, c, &mut kept, batch)
            }
            _ => unreachable!("new_state builds each layer's own kind"),
        };
        sublayer(
            hp.hc,
            &layer.hc_attn,
            &layer.attn_norm,
            &mut streams,
            None,
            mix,
        );
        let ffn = |x: &[f32]| match &layer.ffn {
            Ffn::Dense(w, act) => glu(w, *act, x, n),
            Ffn::Routed(m) => m.forward(tokens, x),
        };
        sublayer(
            hp.hc,
            &layer.hc_ffn,
            &layer.ffn_norm,
            &mut streams,
            None,
            ffn,
        );
    }
    state.n_past += n;
    if !want_logits {
        return Vec::new();
    }
    let out = mean(&streams[streams.len() - width..]);
    mul_mat(&w.output, &rms_norm(&out, &w.output_norm, hp.rms_eps), 1)
}
