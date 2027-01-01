//! `build_attn` on the host over a sequence's whole K/V history, causal and
//! without a window, an indexer or a position in it: what the engines of
//! ZAYA1 and `metis16` run once they have their queries.

use frink_core::attention::ggml_fa::tiled::{causal_gqa_attention_prefill_tiled, takes_tiled};
use frink_core::attention::{causal_gqa_attention_row, AttnGraph, Score};
use frink_core::kv_store::{KvBuf, KvDtype};

/// The heads of a layer; keys and values are one width.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Heads {
    pub n_head: usize,
    pub n_kv: usize,
    pub head_dim: usize,
}

/// The K and V rows of a layer, `[n_tokens][n_kv][head_dim]` each.
pub(crate) struct Rows {
    pub k: KvBuf,
    pub v: KvBuf,
}

impl Rows {
    pub fn new(dtype: KvDtype) -> Self {
        Self {
            k: KvBuf::new(dtype),
            v: KvBuf::new(dtype),
        }
    }
}

/// Every row of `q`, the queries from position `start` on, over `rows`, which
/// hold theirs already.
pub(crate) fn attend(
    heads: Heads,
    rows: &Rows,
    q: &[f32],
    start: usize,
    graph: AttnGraph,
) -> Vec<f32> {
    let Heads {
        n_head: nh,
        n_kv,
        head_dim: hd,
    } = heads;
    let n = q.len() / (nh * hd);
    let score = Score::per_head_width(None);
    if graph == AttnGraph::Flash && takes_tiled(n, hd) {
        return causal_gqa_attention_prefill_tiled(
            q,
            &rows.k.view().to_f32_cow_read_as(KvDtype::F16),
            &rows.v.view().to_f32_cow_read_as(KvDtype::F16),
            nh,
            n_kv,
            hd,
            hd,
            n,
            start,
            score,
            None,
            None,
        );
    }
    let mut out = Vec::with_capacity(q.len());
    for (i, q) in q.chunks_exact(nh * hd).enumerate() {
        let seen = start + i + 1;
        out.extend(causal_gqa_attention_row(
            q,
            rows.k.view().slice(0..seen * n_kv * hd),
            rows.v.view().slice(0..seen * n_kv * hd),
            nh,
            n_kv,
            hd,
            hd,
            seen,
            None,
            None,
            score,
            None,
            graph,
        ));
    }
    out
}
