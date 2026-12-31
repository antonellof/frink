//! T5's encoder (`t5.cpp`'s `graph<true>`, which is also the whole of
//! `t5encoder`).

use frink_core::weight_matrix::WeightMatrix;

use super::layers::{add, biased_graph, norm_rows, FeedForward, SelfAttention};
use super::T5Hparams;
use crate::cross_attention::{biased_row, product};

pub struct EncoderLayer {
    pub attn: SelfAttention,
    pub ffn: FeedForward,
}

/// How the encoder of a context runs.
#[derive(Debug, Clone, Copy)]
pub struct EncoderContext {
    /// Whether a token sees only itself and what is before it. False in
    /// `llama_encode`, whatever the file says (`llama-context.cpp:2500`).
    pub causal: bool,
    /// Flash attention on, which rounds the bias.
    pub flash: bool,
}

pub struct T5Encoder {
    pub layers: Vec<EncoderLayer>,
    pub output_norm: Vec<f32>,
}

impl T5Encoder {
    /// The rows after `enc.output_norm` for the `n` embedded tokens `x`.
    pub fn forward(
        &self,
        hp: &T5Hparams,
        mut x: Vec<f32>,
        n: usize,
        ctx: EncoderContext,
    ) -> Vec<f32> {
        let seen = |i: usize| if ctx.causal { i + 1 } else { n };
        let (heads, width) = (hp.heads(), hp.n_head * hp.head_dim);
        // A layer without a table has the first layer's biases.
        let rows = |l: &EncoderLayer| -> Option<Vec<Vec<f32>>> {
            let bias = l.attn.bias.as_ref()?;
            let rows = |i| bias.rows(i, seen(i), true, ctx.flash);
            Some((0..n).map(rows).collect())
        };
        let first = self.layers.first().and_then(rows).unwrap_or_default();
        for (il, layer) in self.layers.iter().enumerate() {
            let own = if il == 0 { None } else { rows(layer) };
            let bias = own.as_ref().unwrap_or(&first);
            let cur = norm_rows(&x, &layer.attn.norm, hp.rms_eps);
            let p = &layer.attn.proj;
            let (q, k, v) = (
                product(&p.wq, &cur, n),
                product(&p.wk, &cur, n),
                product(&p.wv, &cur, n),
            );
            let out: Vec<f32> = q
                .chunks_exact(width)
                .zip(bias)
                .enumerate()
                .flat_map(|(i, (q, bias))| {
                    let (n_keys, end) = (seen(i), seen(i) * width);
                    let (k, v) = (&k[..end], &v[..end]);
                    biased_row(heads, q, k, v, n_keys, bias, biased_graph(n))
                })
                .collect();
            add(&mut x, &product(&p.wo, &out, n));
            layer.ffn.residual(&mut x, n, hp.rms_eps);
        }
        norm_rows(&x, &self.output_norm, hp.rms_eps)
    }

    pub(super) fn matrices(&self) -> impl Iterator<Item = &WeightMatrix> {
        self.layers
            .iter()
            .flat_map(|l| l.attn.proj.matrices().into_iter().chain(l.ffn.matrices()))
    }
}
