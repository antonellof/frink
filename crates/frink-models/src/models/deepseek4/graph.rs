//! `llama_model_deepseek4::graph::graph` (`deepseek4.cpp:1202-1332`) and
//! `deepseek41`'s (`deepseek41.cpp`): one body for a decode step (a batch
//! of one) and a prompt's ubatch, over the layers of the host ([`Host`]) or
//! of the device (`super::metal`).

use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;

use super::attend::Batch;
use super::cache::LayerCache;
use super::hc::{collapse, redistribute, reduce, HcParams, HcSite, HC_MULT};
use super::select::Selections;
use super::{Deepseek4Engine, Deepseek4State};
use crate::decoder::StepFailed;
use crate::models::deepseek41::engram::Engram;
use crate::models::inkling2::graph::f32_mul_mat;

/// llama.cpp's default `n_batch`: what one `llama_decode` is given.
pub(super) const N_BATCH: usize = 2048;
/// llama.cpp's default `n_ubatch`.
pub(crate) const N_UBATCH: usize = 512;

/// `build_lora_mm(w, x)` for `n` tokens: an F32 or BF16 weight through
/// the kernel ggml picks for that shape, any other through its batched
/// one.
pub(crate) fn mul_mat(w: &WeightMatrix, x: &[f32], n: usize) -> Vec<f32> {
    match w.scale_parts().0 {
        WeightMatrix::F32(_) | WeightMatrix::Bf16(_) => x
            .chunks_exact(w.cols())
            .flat_map(|x| f32_mul_mat(w, x, n))
            .collect(),
        _ if n == 0 => Vec::new(),
        _ if n == 1 => w.apply(x),
        _ => w.apply_batch(x, n),
    }
}

/// One token's pre gates.
pub(in crate::models) type Pre = [f32; HC_MULT];

/// One sublayer inside its hyper-connection: the streams reduced, normed,
/// run through `f`, and redistributed (`build_hc_pre`, `build_hc_post`).
///
/// The streams are reduced with this site's own pre gates, or where
/// `lagged` holds the previous sublayer's, with those, leaving this one's
/// there for the next.
pub(in crate::models) fn sublayer(
    hc: HcParams,
    site: &HcSite,
    norm: &[f32],
    streams: &mut [f32],
    lagged: Option<&mut Vec<Pre>>,
    f: impl FnOnce(&[f32]) -> Vec<f32>,
) {
    let n_embd = norm.len();
    let width = HC_MULT * n_embd;
    let gates = site.gates(streams, streams.len() / width, hc);
    let own: Vec<Pre> = gates.iter().map(|g| g.pre).collect();
    let pre = match lagged {
        Some(previous) => std::mem::replace(previous, own),
        None => own,
    };
    let cur: Vec<f32> = streams
        .chunks_exact(width)
        .zip(&pre)
        .flat_map(|(s, pre)| rms_norm(&reduce(s, pre), norm, hc.rms_eps))
        .collect();
    let out = f(&cur);
    for ((s, out), g) in streams
        .chunks_exact_mut(width)
        .zip(out.chunks_exact(n_embd))
        .zip(&gates)
    {
        redistribute(s, out, &g.post, &g.comb);
    }
}

/// Where a batch runs: it holds the streams between the sublayers.
pub(crate) trait BatchExec {
    type Out;

    /// Layer `il`'s token mixer, inside its hyper-connection.
    fn mixer(&mut self, il: usize);
    /// Layer `il`'s feed-forward, inside its own.
    fn ffn(&mut self, il: usize);
    /// The layer after `il`: the next one, or an earlier one again where an
    /// executor ran ahead of what it knew.
    fn next(&mut self, il: usize) -> usize {
        il + 1
    }
    /// The end of the batch, with the last token's logits if it was begun
    /// to give them.
    fn finish(self) -> Self::Out;
}

/// The layers in order: DeepSeek-V4's and GLM-5.3-Flash's walk, on the host
/// and on the device.
pub(crate) fn walk<E: BatchExec>(n_layer: usize, mut exec: E) -> E::Out {
    let mut il = 0;
    while il < n_layer {
        exec.mixer(il);
        exec.ffn(il);
        il = exec.next(il);
    }
    exec.finish()
}

/// Runs `tokens` as one ubatch after what `state` holds, and returns the
/// last one's logits when `want_logits`. Nothing after a batch that the
/// device failed ([`Deepseek4State::failed`]).
///
/// `batch_end` is the position after the last token of the batch the
/// ubatch is cut from. Past `hp.tail_start` only the tokens whose rows
/// that batch's last position can still see are run, as upstream's graph
/// does (`pruning_helper`, `deepseek41.cpp`), so there the answer depends
/// on where the batches end.
pub(super) fn forward(
    engine: &Deepseek4Engine,
    tokens: &[usize],
    start_pos: usize,
    batch_end: usize,
    state: &mut Deepseek4State,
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
        "DeepSeek-V4's compressors are fed in order"
    );
    let mut embedded = Vec::with_capacity(tokens.len() * hp.n_embd);
    for &t in tokens {
        assert!(
            t < hp.n_vocab,
            "token {t} is outside the {}-token vocabulary",
            hp.n_vocab
        );
        embedded.extend_from_slice(&w.tok_embd.dequant_row(t));
    }
    state.n_past += tokens.len();
    #[cfg(feature = "metal")]
    if let Some(device) = &mut state.device {
        let logits = super::metal::forward(
            engine,
            (device, &mut state.ahead),
            tokens,
            &embedded,
            want_logits,
        );
        return logits.unwrap_or_else(|why| {
            state.failed = Some(StepFailed::Device(why));
            Vec::new()
        });
    }
    let engram = w.engram.as_ref().map(|e| {
        state.recent.extend_from_slice(tokens);
        let found = e.lookup(&state.recent, tokens.len());
        let old = state.recent.len().saturating_sub(e.reach());
        state.recent.drain(..old);
        (e, found)
    });
    let host = Host {
        engine,
        caches: &mut state.layers,
        tokens,
        start: start_pos,
        batch_end,
        streams: embedded
            .chunks_exact(hp.n_embd)
            .flat_map(|row| std::iter::repeat_n(row, HC_MULT).flatten().copied())
            .collect(),
        engram,
        lagged: hp
            .lagged_gates
            .then(|| vec![[1.0, 0.0, 0.0, 0.0]; tokens.len()]),
        selections: Selections::new(hp.n_layer),
        want_logits,
    };
    walk(hp.n_layer, host)
}

/// The batch on the host.
struct Host<'a> {
    engine: &'a Deepseek4Engine,
    caches: &'a mut [LayerCache],
    /// Those still run: none once [`Host::cut_to_tail`] left none.
    tokens: &'a [usize],
    start: usize,
    batch_end: usize,
    /// `[n][HC_MULT][n_embd]`.
    streams: Vec<f32>,
    /// The Engram table's rows for the batch.
    engram: Option<(&'a Engram, Vec<Vec<f32>>)>,
    /// The last sublayer's pre gates where they are lagged: before the
    /// first, stream 0 alone.
    lagged: Option<Vec<Pre>>,
    selections: Selections,
    want_logits: bool,
}

impl Host<'_> {
    /// Drops the tokens the batch's last position does not see.
    fn cut_to_tail(&mut self) {
        let (hp, n) = (&self.engine.hp, self.tokens.len());
        let first = self.batch_end.saturating_sub(hp.n_swa);
        let cut = first.saturating_sub(self.start).min(n);
        assert!(
            cut < n || !self.want_logits,
            "a batch's last token is in its own window"
        );
        self.tokens = &self.tokens[cut..];
        self.start += cut;
        self.streams.drain(..cut * HC_MULT * hp.n_embd);
        self.lagged
            .iter_mut()
            .for_each(|pre| drop(pre.drain(..cut)));
        self.selections.drop_front(cut);
    }
}

impl BatchExec for Host<'_> {
    type Out = Vec<f32>;

    fn mixer(&mut self, il: usize) {
        let engine = self.engine;
        let (hp, layer) = (&engine.hp, &engine.weights.layers[il]);
        if hp.tail_start == Some(il) {
            self.cut_to_tail();
        }
        let n = self.tokens.len();
        if n == 0 {
            return;
        }
        if let Some((e, found)) = &self.engram {
            e.add(il, found, &mut self.streams, n, hp.rms_eps);
        }
        let (caches, selections) = (&mut *self.caches, &mut self.selections);
        let start_pos = self.start;
        let attend = |cur: &[f32]| {
            let batch = Batch {
                cur,
                n,
                start_pos,
                graph: engine.attn_graph(n),
            };
            layer.attn.forward(hp, il, caches, selections, batch)
        };
        let (site, norm, lagged) = (&layer.hc_attn, &layer.attn_norm, self.lagged.as_mut());
        sublayer(hp.hc, site, norm, &mut self.streams, lagged, attend);
    }

    fn ffn(&mut self, il: usize) {
        if self.tokens.is_empty() {
            return;
        }
        let layer = &self.engine.weights.layers[il];
        let ffn = |cur: &[f32]| layer.moe.forward(self.tokens, cur);
        let (hc, site, norm) = (self.engine.hp.hc, &layer.hc_ffn, &layer.ffn_norm);
        sublayer(hc, site, norm, &mut self.streams, self.lagged.as_mut(), ffn);
    }

    fn finish(self) -> Vec<f32> {
        if !self.want_logits {
            return Vec::new();
        }
        let (hp, w) = (&self.engine.hp, &self.engine.weights);
        let last = &self.streams[self.streams.len() - HC_MULT * hp.n_embd..];
        let out = match (&w.hc_head, self.lagged.as_ref().and_then(|pre| pre.last())) {
            (Some(head), _) => head.reduce(last, hp.hc.rms_eps, hp.hc.eps),
            (None, Some(pre)) => collapse(last, pre),
            (None, None) => unreachable!("a file with no `output_hc_*` has lagged gates"),
        };
        mul_mat(&w.output, &rms_norm(&out, &w.output_norm, hp.rms_eps), 1)
    }
}
