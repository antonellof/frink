//! T5's decoder (`t5.cpp`'s `graph<false>`): causal self-attention with a
//! cache, attention over the encoder's rows, and the feed-forward.

use frink_core::attention::{AttnGraph, FlashAttn};
use frink_core::kv_store::{KvBuf, KvDtype};
use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;

use super::layers::{add, biased_graph, FeedForward, SelfAttention};
use super::T5Hparams;
use crate::cross_attention::{biased_row, CrossAttention, EncoderMemory};

pub struct DecoderLayer {
    pub attn: SelfAttention,
    pub cross_norm: Vec<f32>,
    pub cross: CrossAttention,
    pub ffn: FeedForward,
}

pub struct T5Decoder {
    pub layers: Vec<DecoderLayer>,
    pub output_norm: Vec<f32>,
    /// `None` where the file has no `output.weight`: the token embedding.
    pub output: Option<WeightMatrix>,
}

/// One layer's history.
pub struct LayerState {
    k: KvBuf,
    v: KvBuf,
    memory: EncoderMemory,
}

impl T5Decoder {
    /// An empty cache for an answer to the encoder's `n` `rows`.
    pub fn begin(&self, rows: &[f32], n: usize, dtype: KvDtype) -> Vec<LayerState> {
        self.layers
            .iter()
            .map(|l| LayerState {
                k: KvBuf::new(dtype),
                v: KvBuf::new(dtype),
                memory: l.cross.memory(rows, n),
            })
            .collect()
    }

    /// The embedded token `x` at position `pos`, after `dec.output_norm`.
    /// `state` holds the `pos` tokens before it.
    pub fn forward(
        &self,
        hp: &T5Hparams,
        state: &mut [LayerState],
        mut x: Vec<f32>,
        pos: usize,
        fa: FlashAttn,
    ) -> Vec<f32> {
        let (heads, eps, seen) = (hp.heads(), hp.rms_eps, pos + 1);
        // The memory's K and V are f32 whatever `--ctk` says.
        let cross_graph = fa.graph(false, KvDtype::F32.into(), 1);
        let flash = cross_graph == AttnGraph::Flash;
        let bias = |l: &DecoderLayer| {
            let table = l.attn.bias.as_ref()?;
            Some(table.rows(pos, seen, false, flash))
        };
        // A layer without a table has the first layer's biases.
        let first = self.layers.first().and_then(bias).unwrap_or_default();
        for (il, (layer, state)) in self.layers.iter().zip(state).enumerate() {
            let own = if il == 0 { None } else { bias(layer) };
            let bias = own.as_ref().unwrap_or(&first);
            let cur = rms_norm(&x, &layer.attn.norm, eps);
            let p = &layer.attn.proj;
            let q = p.wq.apply(&cur);
            state.k.extend_from_f32(&p.wk.apply(&cur));
            state.v.extend_from_f32(&p.wv.apply(&cur));
            let (k, v) = (state.k.view().to_f32_cow(), state.v.view().to_f32_cow());
            let out = biased_row(heads, &q, &k, &v, seen, bias, biased_graph(1));
            add(&mut x, &p.wo.apply(&out));
            let cur = rms_norm(&x, &layer.cross_norm, eps);
            let seen = layer
                .cross
                .forward(heads, &state.memory, &cur, 1, cross_graph);
            add(&mut x, &seen);
            layer.ffn.residual(&mut x, 1, eps);
        }
        rms_norm(&x, &self.output_norm, eps)
    }

    pub(super) fn matrices(&self) -> impl Iterator<Item = &WeightMatrix> {
        self.layers
            .iter()
            .flat_map(|l| {
                let own = l.attn.proj.matrices().into_iter();
                own.chain(l.cross.proj.matrices()).chain(l.ffn.matrices())
            })
            .chain(&self.output)
    }
}
