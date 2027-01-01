//! `build_trunk` (`nemochonk.cpp:238-284`): one body for a decode step (a
//! batch of one) and a prompt's ubatch.

use super::{FfnBody, LayerState, Mixer, NemochonkEngine, NemochonkState, N_STREAM};
use crate::learned_streams::Streams;
use crate::models::deepseek4::graph::mul_mat;

/// Runs `tokens` as one ubatch after what `state` holds, and returns the
/// last one's logits when `want_logits`.
pub(super) fn forward(
    engine: &NemochonkEngine,
    tokens: &[usize],
    start_pos: usize,
    state: &mut NemochonkState,
    want_logits: bool,
) -> Vec<f32> {
    let (hp, w) = (&engine.hp, &engine.weights);
    assert_eq!(
        start_pos, state.n_past,
        "NemoChonk's recurrent layers are fed in order"
    );
    let (n, eps) = (tokens.len(), hp.rms_eps);
    let mut embedding = Vec::with_capacity(n * hp.n_embd);
    for &t in tokens {
        assert!(
            t < hp.n_vocab,
            "token {t} is outside the {}-token vocabulary",
            hp.n_vocab
        );
        embedding.extend(w.tok_embd.dequant_row(t));
    }
    let mut streams = Streams::new(embedding, hp.n_embd, N_STREAM);
    for (layer, cache) in w.layers.iter().zip(&mut state.layers) {
        let cur = streams.read(&layer.site.read, 0, eps);
        // Read before the mixer writes.
        let shortcut = match layer.ffn.as_ref().map(|f| &f.body) {
            Some(FfnBody::Experts { shortcut, .. }) => Some(streams.read(shortcut, 0, eps)),
            Some(FfnBody::Dense(_)) | None => None,
        };
        let mixed = match (&layer.mixer, cache) {
            (Mixer::Gdp(g), LayerState::Gdp(s)) => g.forward(hp, s, &cur, n),
            (Mixer::Attention(a), LayerState::Attention(c)) => {
                a.forward(hp, c, &cur, n, start_pos, engine.attn_graph(n))
            }
            _ => unreachable!("new_state builds each layer's own kind"),
        };
        streams.write(&layer.site, &mixed);
        let Some(ffn) = &layer.ffn else { continue };
        let cur = streams.read(&ffn.site.read, 0, eps);
        let out = match (&ffn.body, &shortcut) {
            (FfnBody::Experts { moe, .. }, Some(shortcut)) => moe.forward(hp, &cur, shortcut, n),
            (FfnBody::Dense(d), _) => d.forward(&cur, n),
            (FfnBody::Experts { .. }, None) => unreachable!("read above for every expert layer"),
        };
        streams.write(&ffn.site, &out);
    }
    state.n_past += n;
    if !want_logits {
        return Vec::new();
    }
    mul_mat(&w.output, &streams.read(&w.head, n - 1, eps), 1)
}
