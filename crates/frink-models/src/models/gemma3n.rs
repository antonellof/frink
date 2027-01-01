//! `gemma3n` (Gemma 3n E2B and E4B, text): `src/models/gemma3n.cpp` at the
//! pin (`447c7e64`), on Gemma 4's engine ([`crate::gemma4_engine`]).
//!
//! The attention, the window, the K/V shared between layers, the per-layer
//! embeddings and the capped head are Gemma 4's. Its own are:
//!
//! - four residual streams (AltUp). A layer first predicts each stream from
//!   all four, works on the first of them, and then corrects all four by what
//!   that changed. Both mixes are learned and steered by a small router
//!   ([`LayerStreams`]); the way in and out is [`Streams`];
//! - a low-rank branch beside the attention (Laurel);
//! - a feed-forward gate that is zero below a cutoff, in the first
//!   [`SPARSE_LAYERS`] layers ([`sparsify`]);
//! - the per-layer embedding is added to the other three streams and not to
//!   the one the layer worked on.
//!
//! What the graph fixes, a file cannot change, whatever its keys say: the
//! number of streams and the one that is worked on, the widths of the
//! per-layer embedding and of Laurel, the layers with K and V of their own,
//! the sparse layers and their cutoff, and the logit cap, whose key
//! `load_arch_hparams` does not read (`llama-hparams.h:158,343-347`,
//! `models.h:995-996`, `gemma3n.cpp:3-26`).
//!
//! On Metal the layers run on Gemma 4's fused stacks, which take the streams
//! from [`Streams::on_metal`] and [`LayerStreams::on_metal`]. Images and audio
//! (`gemma3nv`, `gemma3na`) are refused with their projector.

use std::sync::Arc;

use frink_core::ggml_f32::{mul_mat_dot, vec_sum};
use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::TensorSource;

use crate::gemma4_engine::{add_rows, norm_rows, Gemma4Hparams, Gemma4LayerWeights};
use crate::loader::required::check_shape;
use crate::loader::{load_f32_vec, load_weight_matrix, split_expert_tensor, LoadError};
use crate::models::inkling2::graph::f32_mul_mat;

/// The architecture this file reads.
pub const GEMMA3N_ARCH: &str = "gemma3n";

/// `n_altup`. The first stream is the one a layer works on (`i_altup_act`).
const N_STREAMS: usize = 4;
/// `n_embd_altup`.
const PER_LAYER: usize = 256;
const LAUREL_RANK: usize = 64;
/// `n_layer_kv_from_start`.
const KV_LAYERS: usize = 20;
/// `n_layer_sparsity`.
const SPARSE_LAYERS: usize = 10;
/// `f_sparsity_std_mul`: 95 of 100 values of a normal distribution are less
/// than this many deviations above its mean. Upstream's `1.6448533535003662f`,
/// which is two steps of an f32 below the quantile itself.
const SPARSE_DEVIATIONS: f32 = 1.644_853_4;
/// `f_final_logit_softcapping`, as no key sets it.
const LOGIT_CAP: f32 = 30.0;

/// What the graph fixes, over what the file's keys said.
pub(crate) fn fix_hparams(hp: &mut Gemma4Hparams) {
    hp.n_layer_kv_from_start = KV_LAYERS.min(hp.n_layer);
    hp.embd_per_layer = PER_LAYER;
    hp.final_logit_softcap = Some(LOGIT_CAP);
}

/// The way in and out of the streams.
pub struct Streams {
    /// `altup_proj`, one matrix for each stream after the first.
    pub enter: Vec<WeightMatrix>,
    /// `altup_unembd_proj`.
    pub leave: Vec<WeightMatrix>,
    /// The length a projected stream has in common with the first one.
    pub length: fn(&[f32]) -> f32,
}

/// What a layer has beside Gemma 4's.
pub struct LayerStreams {
    router: WeightMatrix,
    router_norm: Arc<[f32]>,
    /// `[N_STREAMS * N_STREAMS, N_STREAMS]`.
    predict: WeightMatrix,
    /// `[N_STREAMS, N_STREAMS]`.
    correct: WeightMatrix,
    correct_scale: Arc<[f32]>,
    laurel_l: WeightMatrix,
    laurel_r: WeightMatrix,
    pub laurel_norm: Arc<[f32]>,
    /// How many deviations above the mean the feed-forward gate opens, in a
    /// layer where it is sparse.
    pub sparse: Option<f32>,
}

/// Refuses a tensor of the file that is absent or of another shape than
/// `load_arch_tensors` creates it with (`:28-81`), K and V of the layers that
/// never read them among them.
fn check_shapes(file: &impl TensorSource, hp: &Gemma4Hparams) -> Result<(), LoadError> {
    let (d, s) = (hp.hidden_dim, N_STREAMS);
    for (name, dims) in [
        ("per_layer_model_proj", &[d, PER_LAYER * hp.n_layer][..]),
        ("per_layer_proj_norm", &[PER_LAYER]),
        ("altup_proj", &[d, d, s - 1]),
        ("altup_unembd_proj", &[d, d, s - 1]),
        ("output_norm", &[d]),
    ] {
        check_shape(file, &format!("{name}.weight"), dims)?;
    }
    for il in 0..hp.n_layer {
        let (head, ff) = (hp.head_dim(il), hp.ffn_dim(il));
        let (q, kv) = (head * hp.n_heads, head * hp.kv_heads(il));
        for (name, dims) in [
            ("attn_norm", &[d][..]),
            ("attn_q", &[d, q]),
            ("attn_k", &[d, kv]),
            ("attn_v", &[d, kv]),
            ("attn_output", &[q, d]),
            ("attn_q_norm", &[head]),
            ("attn_k_norm", &[head]),
            ("post_attention_norm", &[d]),
            ("ffn_norm", &[d]),
            ("ffn_gate", &[d, ff]),
            ("ffn_up", &[d, ff]),
            ("ffn_down", &[ff, d]),
            ("post_ffw_norm", &[d]),
            ("inp_gate", &[d, PER_LAYER]),
            ("proj", &[PER_LAYER, d]),
            ("post_norm", &[d]),
            ("altup_correct_coef", &[s, s]),
            ("altup_correct_scale", &[d]),
            ("altup_predict_coef", &[s, s * s]),
            ("altup_router", &[d, s]),
            ("altup_router_norm", &[d]),
            ("laurel_l", &[d, LAUREL_RANK]),
            ("laurel_r", &[LAUREL_RANK, d]),
            ("laurel_post_norm", &[d]),
        ] {
            check_shape(file, &format!("blk.{il}.{name}.weight"), dims)?;
        }
    }
    Ok(())
}

impl Streams {
    /// Loads the way in and out, after the shapes of the whole file.
    pub(crate) fn load(file: &impl TensorSource, hp: &Gemma4Hparams) -> Result<Self, LoadError> {
        check_shapes(file, hp)?;
        let each = |name| split_expert_tensor(file, name, N_STREAMS - 1);
        Ok(Self {
            enter: each("altup_proj.weight")?,
            leave: each("altup_unembd_proj.weight")?,
            length: magnitude,
        })
    }

    pub(crate) fn matrices(&self) -> impl Iterator<Item = (&WeightMatrix, &'static str)> {
        let enter = self.enter.iter().map(|m| (m, "altup_proj"));
        enter.chain(self.leave.iter().map(|m| (m, "altup_unembd_proj")))
    }

    /// The streams of one embedded token, one after the other: itself, and
    /// three projections made as long as it is (`:128-140`).
    pub(crate) fn open(&self, x: &[f32]) -> Vec<f32> {
        let length = (self.length)(x);
        let mut streams = x.to_vec();
        for m in &self.enter {
            streams.extend(self.at_length(product(m, x), length));
        }
        streams
    }

    /// The mean of the streams, each but the first projected back and made
    /// as long as the first (`:264-287`).
    pub(crate) fn close(&self, streams: &[f32]) -> Vec<f32> {
        let d = streams.len() / N_STREAMS;
        let (first, rest) = streams.split_at(d);
        let length = (self.length)(first);
        let mut sum = first.to_vec();
        for (m, x) in self.leave.iter().zip(rest.chunks_exact(d)) {
            add_rows(&mut sum, &self.at_length(product(m, x), length));
        }
        scale(&mut sum, 1.0 / N_STREAMS as f32);
        sum
    }

    /// `x` made `length` long.
    fn at_length(&self, mut x: Vec<f32>, length: f32) -> Vec<f32> {
        let own = (self.length)(&x);
        for v in &mut x {
            *v = *v * length / own;
        }
        x
    }
}

#[cfg(feature = "metal")]
const _: () = assert!(N_STREAMS == frink_metal::altup::STREAMS);

#[cfg(feature = "metal")]
impl Streams {
    /// What the Metal stacks are told, or `None` for a file they do not take.
    pub(crate) fn on_metal<'a, L>(
        &'a self,
        launch: impl Fn(&'a WeightMatrix) -> Option<L>,
    ) -> Option<frink_metal::attn::AltupMetal<L>> {
        let all = |m: &'a [WeightMatrix]| m.iter().map(&launch).collect::<Option<Vec<_>>>();
        frink_metal::altup::sums_by_fours(self.enter[0].rows()).then_some(())?;
        Some(frink_metal::attn::AltupMetal {
            enter: all(&self.enter)?,
            leave: all(&self.leave)?,
        })
    }
}

#[cfg(feature = "metal")]
impl LayerStreams {
    /// As [`Streams::on_metal`], for a layer whose gate is `ffn` wide.
    pub(crate) fn on_metal<'a, L>(
        &'a self,
        ffn: usize,
        launch: impl Fn(&'a WeightMatrix) -> Option<L>,
    ) -> Option<frink_metal::attn::LayerAltupMetal<'a, L>> {
        let coefs =
            |m: &'a WeightMatrix| frink_metal::altup::Coefs::new(&m.f32_rows()?.data, m.rows());
        if self.sparse.is_some() && !frink_metal::altup::sums_by_fours(ffn) {
            return None;
        }
        Some(frink_metal::attn::LayerAltupMetal {
            router: launch(&self.router)?,
            router_norm: &self.router_norm,
            predict: coefs(&self.predict)?,
            correct: coefs(&self.correct)?,
            correct_scale: &self.correct_scale,
            laurel_l: launch(&self.laurel_l)?,
            laurel_r: launch(&self.laurel_r)?,
            laurel_norm: &self.laurel_norm,
            sparse: self.sparse,
        })
    }
}

impl LayerStreams {
    pub(crate) fn load(file: &impl TensorSource, il: usize) -> Result<Self, LoadError> {
        let mat = |name: &str| load_weight_matrix(file, &format!("blk.{il}.{name}.weight"));
        let vec = |name: &str| load_f32_vec(file, &format!("blk.{il}.{name}.weight"));
        Ok(Self {
            router: mat("altup_router")?,
            router_norm: vec("altup_router_norm")?.into(),
            predict: mat("altup_predict_coef")?,
            correct: mat("altup_correct_coef")?,
            correct_scale: vec("altup_correct_scale")?.into(),
            laurel_l: mat("laurel_l")?,
            laurel_r: mat("laurel_r")?,
            laurel_norm: vec("laurel_post_norm")?.into(),
            sparse: (il < SPARSE_LAYERS).then_some(SPARSE_DEVIATIONS),
        })
    }

    pub(crate) fn matrices(&self) -> impl Iterator<Item = (&WeightMatrix, &'static str)> {
        [
            (&self.router, "altup_router"),
            (&self.predict, "altup_predict_coef"),
            (&self.correct, "altup_correct_coef"),
            (&self.laurel_l, "laurel_l"),
            (&self.laurel_r, "laurel_r"),
        ]
        .into_iter()
    }

    /// `altup_compute_router_modalities` (`:401-409`).
    fn route(&self, x: &[f32], eps: f32) -> Vec<f32> {
        let mut x = norm_rows(x, &self.router_norm, eps);
        let n = x.len() as f32;
        scale(&mut x, 1.0 / n);
        let mut routed = product(&self.router, &x);
        routed.iter_mut().for_each(|v| *v = v.tanh());
        routed
    }

    /// `altup_predict` (`:413-436`): each stream, and a mix of all of them.
    fn predict(&self, streams: &[f32], eps: f32) -> Vec<f32> {
        let d = streams.len() / N_STREAMS;
        let coefs = product(&self.predict, &self.route(&streams[..d], eps));
        predict_by(&coefs, streams)
    }

    /// `altup_correct` (`:441-469`): each predicted stream, and its share of
    /// what the layer changed of the first.
    fn correct(&self, predicted: &[f32], active: &[f32], eps: f32) -> Vec<f32> {
        let coefs = product(&self.correct, &self.route(active, eps));
        correct_by(&coefs, predicted, active)
    }

    /// `laurel` (`:382-390`), the input in it.
    fn laurel(&self, x: &[f32], eps: f32) -> Vec<f32> {
        let low = product(&self.laurel_r, &product(&self.laurel_l, x));
        let mut out = norm_rows(&low, &self.laurel_norm, eps);
        add_rows(&mut out, x);
        out
    }
}

/// `ggml_mul_mat(w, x)` of one token. The coefficients of a real file are F32
/// and 4 wide, all of it what ggml's dot calls leftovers.
fn product(w: &WeightMatrix, x: &[f32]) -> Vec<f32> {
    f32_mul_mat(w, x, 1)
}

/// Row `s` of `coefs` weighs the streams in the mix stream `s` gets.
fn predict_by(coefs: &[f32], streams: &[f32]) -> Vec<f32> {
    let d = streams.len() / N_STREAMS;
    // One product of `[streams, channels]` and `[streams, streams]` for each
    // token, whatever the batch.
    let dot = mul_mat_dot(d, N_STREAMS, N_STREAMS);
    let mut out = streams.to_vec();
    for (e, channel) in (0..d).map(|e| (e, [0, 1, 2, 3].map(|s| streams[s * d + e]))) {
        for (s, row) in coefs.as_chunks::<N_STREAMS>().0.iter().enumerate() {
            out[s * d + e] += dot(&channel, row);
        }
    }
    out
}

fn correct_by(coefs: &[f32], predicted: &[f32], active: &[f32]) -> Vec<f32> {
    let d = active.len();
    let changed: Vec<f32> = active.iter().zip(predicted).map(|(a, p)| a - p).collect();
    let mut out = predicted.to_vec();
    for (stream, c) in out.chunks_exact_mut(d).zip(coefs) {
        let c = c + 1.0;
        for (x, change) in stream.iter_mut().zip(&changed) {
            *x += change * c;
        }
    }
    out
}

/// `layer` over the streams of one token, `input` being its share of the
/// per-layer embedding. `attend` takes the predicted first stream and answers
/// with its normed row and the attention ahead of its output projection.
pub(crate) fn layer_forward(
    hp: &Gemma4Hparams,
    layer: &Gemma4LayerWeights,
    streams: &mut Vec<f32>,
    input: Option<&[f32]>,
    attend: impl FnOnce(&[f32]) -> (Vec<f32>, Vec<f32>),
) {
    let (Some(own), Some(input)) = (&layer.streams, input) else {
        unreachable!("the loader gave every layer its streams and per-layer embedding");
    };
    let (d, eps) = (hp.hidden_dim, hp.rms_norm_eps);
    let predicted = own.predict(streams, eps);

    let active = predicted[..d].to_vec();
    let (normed, attended) = attend(&active);
    let mut cur = layer.add_attention(hp, active, &attended);
    add_rows(&mut cur, &own.laurel(&normed, eps));
    scale(&mut cur, 1.0 / 2f32.sqrt());
    let cur = layer.add_feed_forward(hp, cur, |gate| {
        if let Some(deviations) = own.sparse {
            sparsify(gate, deviations);
        }
    });

    let mut corrected = own.correct(&predicted, &cur, eps);
    let (first, rest) = corrected.split_at_mut(d);
    let scaled: Vec<f32> = (first.iter().zip(own.correct_scale.iter()))
        .map(|(x, s)| x * s)
        .collect();
    let Some(opened) = layer.per_layer(hp, &scaled, input) else {
        unreachable!("the loader gave every layer its per-layer embedding");
    };
    for stream in rest.chunks_exact_mut(d) {
        add_rows(stream, &opened);
    }
    *streams = corrected;
}

/// `gaussian_topk` (`:394-401`) of one row: what each value is above
/// `deviations` deviations over the mean, and zero below. It has no
/// jump at the cutoff, so a value next to it moves the answer by no more
/// than its distance to it.
fn sparsify(x: &mut [f32], deviations: f32) {
    let n = x.len() as f32;
    let mean = vec_sum(x) / n;
    let squares: Vec<f32> = x.iter().map(|v| (v - mean) * (v - mean)).collect();
    let deviation = (vec_sum(&squares) * (1.0 / (n - 1.0))).sqrt();
    let cutoff = mean + deviation * deviations;
    for v in x {
        *v = (*v - cutoff).max(0.0);
    }
}

/// `calc_magnitude` (`:322-324`).
fn magnitude(x: &[f32]) -> f32 {
    let squares: Vec<f32> = x.iter().map(|v| v * v).collect();
    vec_sum(&squares).sqrt()
}

fn scale(x: &mut [f32], by: f32) {
    for v in x {
        *v *= by;
    }
}

#[cfg(test)]
#[path = "gemma3n_tests.rs"]
mod tests;
