//! `graph::graph` (`glm5-next.cpp:648-782`): one body for a decode step (a
//! batch of one) and a prompt's ubatch, over the layers of the host
//! ([`Host`]) or of the device (`super::metal`).

use frink_core::matmul::rms_norm;

use super::dsa::Batch;
use super::{Ffn, Glm5NextEngine, Glm5NextState, LayerState, Mixer};
use crate::decoder::StepFailed;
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

/// Where a batch runs: it holds the streams between the sublayers.
pub(super) trait BatchExec {
    type Out;

    /// Layer `il`'s token mixer, inside its hyper-connection.
    fn mixer(&mut self, il: usize);
    /// Layer `il`'s feed-forward, inside its own.
    fn ffn(&mut self, il: usize);
    /// The end of the batch, with the last token's logits if it was begun
    /// to give them.
    fn finish(self) -> Self::Out;
}

/// The layers in order.
pub(super) fn walk<E: BatchExec>(n_layer: usize, mut exec: E) -> E::Out {
    for il in 0..n_layer {
        exec.mixer(il);
        exec.ffn(il);
    }
    exec.finish()
}

/// Runs `tokens` as one ubatch after what `state` holds, and returns the
/// last one's logits when `want_logits`. Nothing after a batch that the
/// device failed ([`Glm5NextState::failed`]).
pub(super) fn forward(
    engine: &Glm5NextEngine,
    tokens: &[usize],
    start_pos: usize,
    state: &mut Glm5NextState,
    want_logits: bool,
) -> Vec<f32> {
    if state.failed.is_none() && engine.batch_fails() {
        state.failed = Some(StepFailed("a test said so".to_string()));
    }
    if state.failed.is_some() {
        return Vec::new();
    }
    let hp = &engine.hp;
    assert_eq!(
        start_pos, state.n_past,
        "GLM-5.3-Flash's recurrent layers are fed in order"
    );
    let n = tokens.len();
    let mut embedded = Vec::with_capacity(n * hp.n_embd);
    for &t in tokens {
        assert!(
            t < hp.n_vocab,
            "token {t} is outside the {}-token vocabulary",
            hp.n_vocab
        );
        embedded.extend_from_slice(&engine.weights.tok_embd.dequant_row(t));
    }
    state.n_past += n;
    #[cfg(feature = "metal")]
    if let Some(device) = &mut state.device {
        let logits = super::metal::forward(engine, device, &embedded, want_logits);
        return logits.unwrap_or_else(|why| {
            state.failed = Some(StepFailed(why));
            Vec::new()
        });
    }
    let host = Host {
        engine,
        layers: &mut state.layers,
        tokens,
        start: start_pos,
        streams: embedded
            .chunks_exact(hp.n_embd)
            .flat_map(|row| std::iter::repeat_n(row, HC_MULT).flatten().copied())
            .collect(),
        kept: Vec::new(),
        want_logits,
    };
    walk(hp.n_layer, host)
}

/// The batch on the host.
struct Host<'a> {
    engine: &'a Glm5NextEngine,
    layers: &'a mut [LayerState],
    tokens: &'a [usize],
    start: usize,
    /// `[n][HC_MULT][n_embd]`.
    streams: Vec<f32>,
    /// What the last layer with an indexer kept, a list a token.
    kept: Vec<Vec<usize>>,
    want_logits: bool,
}

impl BatchExec for Host<'_> {
    type Out = Vec<f32>;

    fn mixer(&mut self, il: usize) {
        let (engine, n) = (self.engine, self.tokens.len());
        let layer = &engine.weights.layers[il];
        let mix = |x: &[f32]| match (&layer.mixer, &mut self.layers[il]) {
            (Mixer::Linear(k), LayerState::Linear(s)) => k.forward(&engine.hp, s, x, n),
            (Mixer::Latent(a), LayerState::Latent(c)) => {
                let batch = Batch {
                    x,
                    n,
                    start: self.start,
                    graph: engine.attn_graph(n),
                };
                a.forward(&engine.hp, c, &mut self.kept, batch)
            }
            _ => unreachable!("new_state builds each layer's own kind"),
        };
        let (site, norm) = (&layer.hc_attn, &layer.attn_norm);
        sublayer(engine.hp.hc, site, norm, &mut self.streams, None, mix);
    }

    fn ffn(&mut self, il: usize) {
        let layer = &self.engine.weights.layers[il];
        let ffn = |x: &[f32]| match &layer.ffn {
            Ffn::Dense(w, act) => glu(w, *act, x, self.tokens.len()),
            Ffn::Routed(m) => m.forward(self.tokens, x),
        };
        let (hc, site, norm) = (self.engine.hp.hc, &layer.hc_ffn, &layer.ffn_norm);
        sublayer(hc, site, norm, &mut self.streams, None, ffn);
    }

    fn finish(self) -> Vec<f32> {
        if !self.want_logits {
            return Vec::new();
        }
        let (hp, w) = (&self.engine.hp, &self.engine.weights);
        let last = self.streams.len() - HC_MULT * hp.n_embd;
        let out = mean(&self.streams[last..]);
        mul_mat(&w.output, &rms_norm(&out, &w.output_norm, hp.rms_eps), 1)
    }
}
