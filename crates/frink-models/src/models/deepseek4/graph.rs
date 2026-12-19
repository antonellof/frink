//! `llama_model_deepseek4::graph::graph` (`deepseek4.cpp:1207-1345`):
//! one body for a decode step (a batch of one) and a prompt's ubatch.

use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;

use super::attend::Batch;
use super::hc::{redistribute, reduce, HcSite, HC_MULT};
use super::{Deepseek4Engine, Deepseek4State};
use crate::models::inkling2::graph::f32_mul_mat;

/// llama.cpp's default `n_ubatch`.
pub(crate) const N_UBATCH: usize = 512;

/// `build_lora_mm(w, x)` for `n` tokens: an F32 or BF16 weight through
/// the kernel ggml picks for that shape, any other through its batched
/// one.
pub(crate) fn mul_mat(w: &WeightMatrix, x: &[f32], n: usize) -> Vec<f32> {
    match w {
        WeightMatrix::F32(_) | WeightMatrix::Bf16(_) => x
            .chunks_exact(w.cols())
            .flat_map(|x| f32_mul_mat(w, x, n))
            .collect(),
        _ if n == 1 => w.apply(x),
        _ => w.apply_batch(x, n),
    }
}

/// One sublayer inside its hyper-connection: the streams reduced, normed,
/// run through `f`, and redistributed (`build_hc_pre`, `build_hc_post`).
fn sublayer(
    engine: &Deepseek4Engine,
    site: &HcSite,
    norm: &[f32],
    streams: &mut [f32],
    n: usize,
    f: impl FnOnce(&[f32]) -> Vec<f32>,
) {
    let hp = &engine.hp;
    let width = HC_MULT * hp.n_embd;
    let gates = site.gates(streams, n, hp.hc);
    let cur: Vec<f32> = streams
        .chunks_exact(width)
        .zip(&gates)
        .flat_map(|(s, g)| rms_norm(&reduce(s, &g.pre), norm, hp.rms_eps))
        .collect();
    let out = f(&cur);
    for ((s, out), g) in streams
        .chunks_exact_mut(width)
        .zip(out.chunks_exact(hp.n_embd))
        .zip(&gates)
    {
        redistribute(s, out, g);
    }
}

/// Runs `tokens` as one ubatch after what `state` holds, and returns the
/// last one's logits when `want_logits`.
pub(super) fn forward(
    engine: &Deepseek4Engine,
    tokens: &[usize],
    start_pos: usize,
    state: &mut Deepseek4State,
    want_logits: bool,
) -> Vec<f32> {
    let (hp, w) = (&engine.hp, &engine.weights);
    assert_eq!(
        start_pos, state.n_past,
        "DeepSeek-V4's compressors are fed in order"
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
    for (layer, cache) in w.layers.iter().zip(&mut state.layers) {
        let rope = if layer.attn.compressor.is_some() {
            &hp.rope_compressed
        } else {
            &hp.rope_raw
        };
        sublayer(
            engine,
            &layer.hc_attn,
            &layer.attn_norm,
            &mut streams,
            n,
            |cur| {
                layer
                    .attn
                    .forward(hp, rope, cache, Batch { cur, n, start_pos })
            },
        );
        sublayer(
            engine,
            &layer.hc_ffn,
            &layer.ffn_norm,
            &mut streams,
            n,
            |cur| layer.moe.forward(hp, tokens, cur),
        );
    }
    state.n_past += n;
    if !want_logits {
        return Vec::new();
    }
    let last = w.hc_head.reduce(&streams[(n - 1) * width..], hp.hc);
    mul_mat(&w.output, &rms_norm(&last, &w.output_norm, hp.rms_eps), 1)
}
