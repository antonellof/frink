//! `graph::graph` (`qwen4exp.cpp:526-656`): one walk for a decode step (a
//! batch of one) and a prompt's ubatch, over the layers of the host
//! ([`Host`]) or of the device (`super::metal`).

use super::{hc, LayerState, Mixer, Qwen4expEngine, Qwen4expState, Qwen4expWeights};
use crate::decoder::StepFailed;
use crate::models::deepseek4::graph::mul_mat;

/// Where a batch runs. It holds the streams, the reduced input or answer
/// of the sublayer the walk is at, and that sublayer's write weights.
pub(super) trait BatchExec {
    type Out;

    /// What the n-gram table holds, on the layer that reads it.
    fn n_gram(&mut self);
    /// The streams reduced in front of layer `il`'s mixer.
    fn read_mixer(&mut self, il: usize);
    fn mixer(&mut self, il: usize);
    /// Every row but the batch's last dropped (`crop_before_nextn`).
    fn crop(&mut self);
    /// The sublayer's answer added to the streams.
    fn write(&mut self);
    fn read_ffn(&mut self, il: usize);
    fn ffn(&mut self, il: usize);
    /// The end of the batch, with the last row's logits if wanted.
    fn finish(self, want_logits: bool) -> Self::Out;
}

/// The layers in order.
pub(super) fn walk<E: BatchExec>(w: &Qwen4expWeights, mut exec: E, want_logits: bool) -> E::Out {
    for il in 0..w.layers.len() {
        if w.ple.as_ref().is_some_and(|p| p.layer == il) {
            exec.n_gram();
        }
        exec.read_mixer(il);
        exec.mixer(il);
        if il + 1 == w.layers.len() {
            // The rest is per token, so upstream runs it for the rows that
            // give an answer alone.
            if !want_logits {
                return exec.finish(false);
            }
            exec.crop();
        }
        exec.write();
        exec.read_ffn(il);
        exec.ffn(il);
        exec.write();
    }
    exec.finish(true)
}

/// The embedding rows of `tokens`, `[n][n_embd]`.
pub(super) fn embed(engine: &Qwen4expEngine, tokens: &[usize]) -> Vec<f32> {
    let hp = &engine.hp;
    let mut rows = Vec::with_capacity(tokens.len() * hp.n_embd);
    for &t in tokens {
        assert!(
            t < hp.n_vocab,
            "token {t} is outside the {}-token vocabulary",
            hp.n_vocab
        );
        rows.extend_from_slice(&engine.weights.tok_embd.dequant_row(t));
    }
    rows
}

/// Runs `tokens` as one ubatch after what `state` holds, and returns the
/// last one's logits when `want_logits`.
pub(super) fn forward(
    engine: &Qwen4expEngine,
    tokens: &[usize],
    start_pos: usize,
    state: &mut Qwen4expState,
    want_logits: bool,
) -> Vec<f32> {
    if state.failed.is_none() && engine.batch_fails() {
        state.failed = Some(StepFailed("a test said so".to_string()));
    }
    if state.failed.is_some() {
        return Vec::new();
    }
    assert_eq!(
        start_pos, state.n_past,
        "Qwen4's recurrent layers are fed in order"
    );
    let n = tokens.len();
    let embedded = embed(engine, tokens);
    let found = match (&engine.weights.ple, &mut state.ple) {
        (Some(ple), Some(s)) => ple.lookup(s, tokens),
        _ => Vec::new(),
    };
    state.n_past += n;
    #[cfg(feature = "metal")]
    if let Some(device) = &mut state.device {
        let row = super::metal::forward(engine, device, &embedded, &found, want_logits);
        return row.unwrap_or_else(|why| {
            state.failed = Some(StepFailed(why));
            Vec::new()
        });
    }
    let hp = &engine.hp;
    let mut streams = Vec::with_capacity(n * hp.streams * hp.n_embd);
    for row in embedded.chunks_exact(hp.n_embd) {
        (0..hp.streams).for_each(|_| streams.extend_from_slice(row));
    }
    let host = Host {
        engine,
        state,
        found,
        streams,
        n,
        start: start_pos,
        x: Vec::new(),
        inject: Vec::new(),
    };
    walk(&engine.weights, host, want_logits)
}

/// The batch on the host.
struct Host<'a> {
    engine: &'a Qwen4expEngine,
    state: &'a mut Qwen4expState,
    /// `[n][n_embd]` from the n-gram table.
    found: Vec<f32>,
    /// `[n][streams][n_embd]`.
    streams: Vec<f32>,
    n: usize,
    start: usize,
    /// The sublayer's input, and then its answer.
    x: Vec<f32>,
    inject: Vec<f32>,
}

impl Host<'_> {
    fn read(&mut self, site: &hc::Site) {
        let hp = &self.engine.hp;
        let hc::Reduced { cur, inject } = site.read(&self.streams, self.n, hp.n_embd, hp.rms_eps);
        (self.x, self.inject) = (cur, inject);
    }
}

impl BatchExec for Host<'_> {
    type Out = Vec<f32>;

    fn n_gram(&mut self) {
        let eps = self.engine.hp.rms_eps;
        if let (Some(ple), Some(s)) = (&self.engine.weights.ple, &mut self.state.ple) {
            ple.add(s, &self.found, &mut self.streams, self.n, eps);
        }
    }

    fn read_mixer(&mut self, il: usize) {
        self.read(&self.engine.weights.layers[il].hc_attn);
    }

    fn mixer(&mut self, il: usize) {
        let (e, n) = (self.engine, self.n);
        self.x = match (&e.weights.layers[il].mixer, &mut self.state.layers[il]) {
            (Mixer::Linear(g), LayerState::Linear(s)) => {
                g.forward_rows(&self.x, n, s, e.hp.rms_eps)
            }
            (Mixer::Full(a), LayerState::Full(c)) => {
                a.forward(&e.hp, c, &self.x, n, self.start, e.attn_graph(n))
            }
            _ => unreachable!("new_state builds each layer's own kind"),
        };
    }

    fn crop(&mut self) {
        let (hp, gone) = (&self.engine.hp, self.n - 1);
        self.x.drain(..gone * hp.n_embd);
        self.inject.drain(..gone * hp.streams);
        self.streams.drain(..gone * hp.streams * hp.n_embd);
        self.n = 1;
    }

    fn write(&mut self) {
        let d = self.engine.hp.n_embd;
        hc::write(&mut self.streams, &self.x, &self.inject, d);
    }

    fn read_ffn(&mut self, il: usize) {
        self.read(&self.engine.weights.layers[il].hc_ffn);
    }

    fn ffn(&mut self, il: usize) {
        let e = self.engine;
        self.x = e.weights.layers[il].ffn.forward(&e.hp, &self.x, self.n);
    }

    fn finish(self, want_logits: bool) -> Vec<f32> {
        if !want_logits {
            return Vec::new();
        }
        let (e, n) = (self.engine, self.n);
        let head = &e.weights.head;
        let x = head.collapse(&self.streams, n, e.hp.n_embd, e.hp.rms_eps);
        mul_mat(e.output(), &x, n)
    }
}
