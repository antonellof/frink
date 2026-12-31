//! `graph::graph` (`qwen4exp.cpp:526-656`): one walk for a decode step (a
//! batch of one) and a prompt's ubatch, over the layers of the host
//! ([`Host`]) or of the device (`super::metal`). `graph_mtp` (`:669-770`)
//! is the same walk over its one layer, from another input ([`Input`]).

use std::borrow::Cow;

use frink_core::matmul::rms_norm;

use super::placed::Span;
use super::ple::Fed;
use super::{hc, LayerState, Mixer, Pair, Qwen4expEngine, Qwen4expState, Qwen4expWeights};
use crate::decoder::StepFailed;
use crate::models::deepseek4::graph::mul_mat;

/// Which of a batch's rows are answered with logits.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Rows {
    None,
    Last,
    Every,
}

/// What a batch is run for beside the state it leaves.
#[derive(Debug, Clone, Copy)]
pub(super) struct Want {
    pub logits: Rows,
    /// Every row's streams after the last layer (`t_h_nextn`), which an MTP
    /// block reads.
    pub streams: bool,
}

/// What a batch answered, `[rows][n_vocab]` and `[n][streams][n_embd]`;
/// empty where it was not asked, and after a batch the device failed.
#[derive(Debug, Default)]
pub(super) struct Answer {
    pub logits: Vec<f32>,
    pub streams: Vec<f32>,
}

/// What a batch starts from.
pub(super) enum Input<'a> {
    Tokens(&'a [usize]),
    /// The MTP block's tokens, each beside the target's or the block's own
    /// streams after the token before it.
    Pairs(&'a [usize], &'a [&'a [f32]]),
    /// An image's rows, `[n][n_embd]`, each with its position.
    Image(&'a [f32], &'a [[usize; 4]]),
}

/// Where a batch runs. It holds the streams, the reduced input or answer
/// of the sublayer the walk is at, and that sublayer's write weights.
pub(super) trait BatchExec {
    type Out;

    /// What the n-gram table holds, on the layer that reads it.
    fn n_gram(&mut self);
    /// The streams reduced in front of layer `il`'s mixer.
    fn read_mixer(&mut self, il: usize);
    fn mixer(&mut self, il: usize);
    /// Every row but the batch's last dropped (`crop_before_nextn`,
    /// `crop_after_nextn`).
    fn crop(&mut self);
    /// The streams kept for the answer.
    fn tap(&mut self);
    /// The sublayer's answer added to the streams.
    fn write(&mut self);
    fn read_ffn(&mut self, il: usize);
    fn ffn(&mut self, il: usize);
    /// The end of the batch, with the logits of the rows left if wanted.
    fn finish(self, logits: bool) -> Self::Out;
}

/// The layers in order.
pub(super) fn walk<E: BatchExec>(w: &Qwen4expWeights, mut exec: E, want: Want) -> E::Out {
    for il in 0..w.layers.len() {
        if w.ple.as_ref().is_some_and(|p| p.layer == il) {
            exec.n_gram();
        }
        exec.read_mixer(il);
        exec.mixer(il);
        if il + 1 == w.layers.len() && !want.streams {
            // The rest is per token, so upstream runs it for the rows that
            // give an answer alone.
            match want.logits {
                Rows::None => return exec.finish(false),
                Rows::Last => exec.crop(),
                Rows::Every => {}
            }
        }
        exec.write();
        exec.read_ffn(il);
        exec.ffn(il);
        exec.write();
    }
    if want.streams {
        exec.tap();
        if want.logits == Rows::Last {
            exec.crop();
        }
    }
    exec.finish(want.logits != Rows::None)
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

/// The rows `eh_proj` reads for an MTP block's batch: for each token and
/// stream `[enorm(embedding) | that stream's part of hnorm(before)]`,
/// `[n * streams][2 * n_embd]`.
fn paired(engine: &Qwen4expEngine, pair: &Pair, embedded: &[f32], before: &[&[f32]]) -> Vec<f32> {
    let (d, eps) = (engine.hp.n_embd, engine.hp.rms_eps);
    let mut rows = Vec::with_capacity(2 * embedded.len() * engine.hp.streams);
    for (e, h) in embedded.chunks_exact(d).zip(before) {
        let e = rms_norm(e, &pair.enorm, eps);
        // One norm over every stream together, unlike the layers'.
        for h in rms_norm(h, &pair.hnorm, eps).chunks_exact(d) {
            rows.extend_from_slice(&e);
            rows.extend_from_slice(h);
        }
    }
    rows
}

/// Runs `input` as one ubatch after what `state` holds.
pub(super) fn forward(
    engine: &Qwen4expEngine,
    input: Input<'_>,
    start_pos: usize,
    state: &mut Qwen4expState,
    want: Want,
) -> Answer {
    if state.failed.is_none() && engine.batch_fails() {
        state.failed = Some(StepFailed::Device("a test said so".to_string()));
    }
    if state.failed.is_some() {
        return Answer::default();
    }
    assert_eq!(
        start_pos,
        state.placed.next(),
        "Qwen4's recurrent layers are fed in order"
    );
    let start = state.placed.len();
    let (embedded, fed) = match input {
        Input::Tokens(tokens) | Input::Pairs(tokens, _) => {
            state.placed.tokens(tokens.len());
            (
                Cow::Owned(embed(engine, tokens)),
                Fed::Tokens(tokens, start_pos),
            )
        }
        Input::Image(rows, pos) => {
            state.placed.image(pos);
            (Cow::Borrowed(rows), Fed::Image(pos.len(), start_pos))
        }
    };
    let at = state.placed.span(start, engine.index_block());
    let n = at.len();
    let found = match (&engine.weights.ple, &mut state.ple) {
        (Some(ple), Some(s)) => ple.lookup(s, fed),
        _ => Vec::new(),
    };
    let paired = match (&engine.weights.pair, &input) {
        (Some(pair), Input::Pairs(_, before)) => Some(paired(engine, pair, &embedded, before)),
        (None, Input::Tokens(_) | Input::Image(..)) => None,
        _ => unreachable!("the MTP block reads pairs, and the trunk tokens and images"),
    };
    #[cfg(feature = "metal")]
    if let Some(device) = &mut state.device {
        let input = paired.as_deref().unwrap_or(&embedded);
        let answer = super::metal::forward(engine, device, input, &found, &at, want);
        return answer.unwrap_or_else(|why| {
            state.failed = Some(StepFailed::Device(why));
            Answer::default()
        });
    }
    let hp = &engine.hp;
    let streams = match (&engine.weights.pair, paired) {
        (Some(pair), Some(rows)) => mul_mat(&pair.eh_proj, &rows, n * hp.streams),
        _ => {
            let mut streams = Vec::with_capacity(n * hp.streams * hp.n_embd);
            for row in embedded.chunks_exact(hp.n_embd) {
                (0..hp.streams).for_each(|_| streams.extend_from_slice(row));
            }
            streams
        }
    };
    let host = Host {
        engine,
        state,
        found,
        streams,
        n,
        at,
        x: Vec::new(),
        inject: Vec::new(),
        tapped: Vec::new(),
    };
    walk(&engine.weights, host, want)
}

/// The logits after `n` rows of streams, on the host.
pub(super) fn project(engine: &Qwen4expEngine, streams: &[f32], n: usize) -> Vec<f32> {
    let (d, eps) = (engine.hp.n_embd, engine.hp.rms_eps);
    let x = engine.weights.head.collapse(streams, n, d, eps);
    mul_mat(engine.output(), &x, n)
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
    at: Span,
    /// The sublayer's input, and then its answer.
    x: Vec<f32>,
    inject: Vec<f32>,
    tapped: Vec<f32>,
}

impl Host<'_> {
    fn read(&mut self, site: &hc::Site) {
        let hp = &self.engine.hp;
        let hc::Reduced { cur, inject } = site.read(&self.streams, self.n, hp.n_embd, hp.rms_eps);
        (self.x, self.inject) = (cur, inject);
    }
}

impl BatchExec for Host<'_> {
    type Out = Answer;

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
                a.forward(&e.hp, c, &self.x, &self.at, e.attn_graph(n))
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

    fn tap(&mut self) {
        self.tapped = self.streams.clone();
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

    fn finish(self, logits: bool) -> Answer {
        Answer {
            logits: match logits {
                true => project(self.engine, &self.streams, self.n),
                false => Vec::new(),
            },
            streams: self.tapped,
        }
    }
}
