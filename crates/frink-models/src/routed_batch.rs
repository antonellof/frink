//! A routed layer's experts over a whole ubatch (`build_moe_ffn` after the
//! selection), for the dedicated engines: each expert runs once over the
//! tokens that chose it, resident or streamed. [`sum_by_rank`] is the
//! decoder's grouped path's too (`moe_ffn_batch`), and [`run_expert`] its
//! row body's for a plain-float expert (`cpu_moe_serial_experts`).

use std::collections::BTreeMap;

use std::sync::Arc;

use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;
use frink_moe::{ExpertWeights, GluAct, RoutingDecision};

use crate::decoder::MoeWeights;
use crate::models::deepseek4::graph::mul_mat;

/// The matrices between the model's width and one of the routed experts'
/// own (`kimi-k3.cpp`'s `build_latent_moe`, `nemochonk.cpp`).
pub struct Latent {
    pub down: WeightMatrix,
    /// On the experts' weighted sum, and its epsilon.
    pub norm: Option<(Arc<[f32]>, f32)>,
    pub up: WeightMatrix,
}

impl Latent {
    pub fn matrices(&self) -> [(&WeightMatrix, &'static str); 2] {
        [(&self.down, "ffn_latent_down"), (&self.up, "ffn_latent_up")]
    }

    /// [`run`] in the latent, `x` and the answer in the model's width.
    pub(crate) fn run(
        &self,
        moe: &MoeWeights,
        act: GluAct,
        routes: &[RoutingDecision],
        x: &[f32],
    ) -> Vec<f32> {
        let (n, width) = (routes.len(), self.down.rows());
        let mut sum = run(moe, act, routes, &mul_mat(&self.down, x, n), width);
        if let Some((weight, eps)) = &self.norm {
            for row in sum.chunks_exact_mut(width) {
                row.copy_from_slice(&rms_norm(row, weight, *eps));
            }
        }
        mul_mat(&self.up, &sum, n)
    }
}

/// Per token of `routes`, the weighted sum of its experts' outputs in
/// selection order. `x` is the experts' input, one `width`-wide row a
/// token, and so is the answer. Every route picks the same number.
pub(crate) fn run(
    moe: &MoeWeights,
    act: GluAct,
    routes: &[RoutingDecision],
    x: &[f32],
    width: usize,
) -> Vec<f32> {
    let d = width;
    let k = routes.first().map_or(0, |r| r.expert_ids.len());
    assert_eq!(x.len(), routes.len() * d);
    // Who runs each expert: `(token, rank in the token's selection)`.
    let mut users: BTreeMap<usize, Vec<(usize, usize)>> = BTreeMap::new();
    for (t, r) in routes.iter().enumerate() {
        assert_eq!(r.expert_ids.len(), k, "one top-k a layer");
        for (rank, &e) in r.expert_ids.iter().enumerate() {
            users.entry(e).or_default().push((t, rank));
        }
        moe.activation_counts.record(&r.expert_ids);
    }
    // A whole ubatch can touch every expert of the layer; a lease of one
    // token's worth at a time is all a small store can pin.
    let ids: Vec<usize> = users.keys().copied().collect();
    let prefetch = moe.prefetch_experts(&ids[..k.min(ids.len())]);
    let mut each = vec![0f32; routes.len() * k * d];
    for lot in ids.chunks(k.max(1)) {
        moe.with_experts(lot, |experts| {
            for (e, weights) in lot.iter().zip(experts) {
                let users = &users[e];
                let xs: Vec<f32> = users
                    .iter()
                    .flat_map(|&(t, _)| &x[t * d..(t + 1) * d])
                    .copied()
                    .collect();
                let y = run_expert(weights, act, &xs, users.len());
                for (&(t, rank), y) in users.iter().zip(y.chunks_exact(d)) {
                    each[(t * k + rank) * d..][..d].copy_from_slice(y);
                }
            }
        });
    }
    drop(prefetch);
    sum_by_rank(&each, routes.iter().map(|r| r.weights.as_slice()), d)
}

/// Per token, the weighted sum of its experts' outputs in the order it
/// ranked them, as `build_moe_ffn` adds the rows of `ffn_moe_weighted`.
/// `each` holds one `width`-wide output per entry of `weights`, token by
/// token. The order is part of the answer: f32 sums round by it.
pub(crate) fn sum_by_rank<'a>(
    each: &[f32],
    weights: impl ExactSizeIterator<Item = &'a [f32]>,
    width: usize,
) -> Vec<f32> {
    let mut out = vec![0f32; weights.len() * width];
    let mut outputs = each.chunks_exact(width);
    for (sum, weights) in out.chunks_exact_mut(width).zip(weights) {
        for (rank, (w, y)) in weights.iter().zip(&mut outputs).enumerate() {
            for (s, y) in sum.iter_mut().zip(y) {
                *s = if rank == 0 { y * w } else { *s + y * w };
            }
        }
    }
    assert!(outputs.next().is_none(), "one output per weight");
    out
}

/// One expert over `n` rows (`ggml_mul_mat_id`). An ungated one never
/// multiplies by its gate.
pub(crate) fn run_expert(e: &ExpertWeights, act: GluAct, xs: &[f32], n: usize) -> Vec<f32> {
    let up = e.up.apply_batch_routed(xs, n, None);
    let mid = match act.ungated() {
        Some(act) => act.apply(&up),
        None => act.apply(&e.gate.apply_batch_routed(xs, n, None), &up),
    };
    e.down.apply_batch_routed(&mid, n, None)
}

/// One expert over one row with f32 products, as Metal's matvecs compute
/// it: for an expert the CPU runs beside a device that runs the others.
#[cfg(feature = "metal")]
pub(crate) fn run_expert_f32(e: &ExpertWeights, act: GluAct, x: &[f32]) -> Vec<f32> {
    let up = e.up.apply_cpu_f32(x);
    let mid = match act.ungated() {
        Some(act) => act.apply(&up),
        None => act.apply(&e.gate.apply_cpu_f32(x), &up),
    };
    e.down.apply_cpu_f32(&mid)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `(1e8 - 1e8) + 1` is 1 and `(1 + 1e8) - 1e8` is 0: the sum follows
    /// the token's ranking, and a token may rank fewer experts than its
    /// neighbour. The decoder's grouped path added in expert-id order
    /// (#885).
    #[test]
    fn a_tokens_outputs_are_added_in_the_order_it_ranked_them() {
        let each = [1e8, 2.0, -1e8, 4.0, 1.0, 8.0, 5.0, 6.0];
        let weights: [&[f32]; 2] = [&[1.0, 1.0, 1.0], &[0.5]];
        let got = sum_by_rank(&each, weights.into_iter(), 2);
        assert_eq!(got, [1.0, 14.0, 2.5, 3.0]);
    }
}
