//! Attention over cached latents: many query heads over one row a
//! position, which is K whole and V in its first floats. ggml reads V as a
//! view of the K cache (`build_attn` over `llm_graph_input_attn_k` and
//! `_k_dsa`), so a position is stored once.

use super::ggml_fa::tiled::{takes_tiled, tiled, Visible};
use super::{attend_biased, AttnGraph, ContiguousRows, Score};
use crate::kv_store::KvRows;

/// The widths of a cached row.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LatentRows {
    /// A query head's, and K's.
    pub width: usize,
    /// V's: the first of them.
    pub value: usize,
}

/// One token's heads `q`, `[n_heads][width]`, over the rows its `mask` cells
/// leave it (0, or `-inf`), one a row, and over its head's sink where there
/// are `sinks`. `[n_heads][value]`.
pub fn causal_latent_attention(
    q: &[f32],
    latents: KvRows<'_>,
    of: LatentRows,
    score: Score,
    mask: &[f32],
    sinks: Option<&[f32]>,
    graph: AttnGraph,
) -> Vec<f32> {
    let (n_heads, seen) = (q.len() / of.width, mask.len());
    assert_eq!(q.len(), n_heads * of.width);
    assert_eq!(latents.len(), seen * of.width, "a mask cell a row");
    assert!(of.value <= of.width, "V is the head of the row");
    let rows = ContiguousRows {
        k: latents,
        v: latents,
        n_kv_heads: 1,
        head_dim: of.width,
        v_head_dim: of.value,
        v_stride: of.width,
    };
    let bias = mask.repeat(n_heads);
    attend_biased(q, &rows, n_heads, 0..seen, score, &bias, sinks, graph)
}

/// [`causal_latent_attention`] for a batch as wide as ggml's tiled kernel
/// takes, `None` for a narrower one or a V it does not. `latents` are the
/// f16 store widened. `held` is a mask row for each of the `n` tokens from
/// position `start` on: a cell a position up to the last of them, or where
/// more rows follow those, a cell a row.
#[allow(clippy::too_many_arguments)]
pub fn causal_latent_attention_tiled(
    q: &[f32],
    latents: impl FnOnce() -> Vec<f32>,
    of: LatentRows,
    n_heads: usize,
    start: usize,
    score: Score,
    sinks: Option<&[f32]>,
    held: impl FnOnce() -> Vec<bool>,
) -> Option<Vec<f32>> {
    let n = q.len() / (n_heads * of.width);
    if !takes_tiled(n, of.value) {
        return None;
    }
    let (latents, held) = (latents(), held());
    let visible = match held.len() / n {
        n_kv if n_kv == start + n => Visible::Chosen {
            kv_prefix: start,
            held: &held,
        },
        n_kv => Visible::Cells { n_kv, held: &held },
    };
    let v = (of.value, of.width);
    Some(tiled(
        q, &latents, &latents, n_heads, 1, of.width, v, n, visible, score, None, sinks,
    ))
}

#[cfg(test)]
mod tests {
    use super::super::causal_gqa_attention_biased;
    use super::*;
    use crate::kv_store::{KvBuf, KvDtype};

    fn wave(n: usize, f: f32) -> Vec<f32> {
        (0..n).map(|i| (i as f32 * f).sin()).collect()
    }

    /// V is the head of each row: what comes back is the head of what a V
    /// as wide as K gives, on every graph and in the tiled kernel.
    #[test]
    fn the_value_is_the_head_of_the_row() {
        let (heads, seen) = (3, 70);
        let of = LatentRows {
            width: 48,
            value: 32,
        };
        let score = Score::scaled(0.2, None);
        let q = wave(heads * of.width, 0.37);
        let rows = wave(seen * of.width, 0.71);
        let mask: Vec<f32> = (0..seen)
            .map(|r| if r % 3 == 1 { f32::NEG_INFINITY } else { 0.0 })
            .collect();
        let head = |full: &[f32]| -> Vec<f32> {
            let rows = full.chunks_exact(of.width);
            rows.flat_map(|r| &r[..of.value]).copied().collect()
        };
        let plain = AttnGraph::MulMat {
            n_tokens: 1,
            first_cell: 0,
            packed_q: false,
        };
        for (dtype, graph) in [
            (KvDtype::F16, AttnGraph::Flash),
            (KvDtype::F32, AttnGraph::Flash),
            (KvDtype::F32, plain),
        ] {
            let store = KvBuf::from_f32(dtype, &rows);
            let full = causal_gqa_attention_biased(
                &q,
                store.view(),
                store.view(),
                heads,
                1,
                of.width,
                seen,
                None,
                score,
                &mask.repeat(heads),
                None,
                graph,
            );
            let got = causal_latent_attention(&q, store.view(), of, score, &mask, None, graph);
            assert_eq!(got, head(&full), "{graph:?}");
        }

        let (n, start) = (64, 6);
        let q = wave(n * heads * of.width, 0.37);
        let held: Vec<bool> = (0..n * seen).map(|i| i % 5 != 2).collect();
        let tiles = |of| {
            let (rows, held) = (|| rows.clone(), || held.clone());
            causal_latent_attention_tiled(&q, rows, of, heads, start, score, None, held).unwrap()
        };
        let whole = LatentRows {
            value: of.width,
            ..of
        };
        assert_eq!(tiles(of), head(&tiles(whole)));
    }
}
