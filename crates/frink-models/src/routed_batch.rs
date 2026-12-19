//! A routed layer's experts over a whole ubatch (`build_moe_ffn` after the
//! selection), for the dedicated engines: each expert runs once over the
//! tokens that chose it, resident or streamed.

use std::collections::BTreeMap;

use frink_moe::{ExpertWeights, GluAct, RoutingDecision};

use crate::decoder::MoeWeights;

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
    let mut out = vec![0f32; routes.len() * d];
    for ((sum, each), route) in out
        .chunks_exact_mut(d)
        .zip(each.chunks_exact((k * d).max(1)))
        .zip(routes)
    {
        for (rank, (y, w)) in each.chunks_exact(d).zip(&route.weights).enumerate() {
            for (s, y) in sum.iter_mut().zip(y) {
                *s = if rank == 0 { y * w } else { *s + y * w };
            }
        }
    }
    out
}

/// One expert over `n` rows (`ggml_mul_mat_id`). An ungated one never
/// multiplies by its gate.
fn run_expert(e: &ExpertWeights, act: GluAct, xs: &[f32], n: usize) -> Vec<f32> {
    let up = e.up.apply_batch_routed(xs, n, None);
    let mid = match act.ungated() {
        Some(act) => act.apply(&up),
        None => act.apply(&e.gate.apply_batch_routed(xs, n, None), &up),
    };
    e.down.apply_batch_routed(&mid, n, None)
}
