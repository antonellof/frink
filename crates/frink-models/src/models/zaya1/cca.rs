//! `build_cca_block` (`zaya1.cpp:145-238`): grouped-query attention whose
//! queries and keys are
//!
//! ```text
//! qk    = [Q | K] of the token                     // raw projections
//! c     = depthwise(qk[t-1], qk[t]) + b            // two taps a channel
//! g     = grouped(c[t-1], c[t]) + b                // two hd x hd taps a head
//! q_res = (Q + K of its group) / 2,  k_res = the mean of its group's q_res
//! q, k  = rope(l2(g + res) * sqrt(hd)),  k also times its head's temperature
//! v     = [V's first half of t | V's second half of t-1]
//! ```

use std::sync::Arc;

use frink_core::attention::ggml_fa::tiled::{causal_gqa_attention_prefill_tiled, takes_tiled};
use frink_core::attention::{apply_rope, causal_gqa_attention_row, AttnGraph, Score};
use frink_core::gdn::l2_normalize;
use frink_core::ggml_f32::{scalar_loop_dot, vec_dot};
use frink_core::kv_store::{KvBuf, KvDtype};
use frink_core::weight_matrix::WeightMatrix;

use super::{Zaya1Hparams, N_KV};
use crate::models::deepseek4::graph::mul_mat;

/// `ggml_l2_norm`'s epsilon (`:222-223`).
const L2_EPS: f32 = 1e-6;

/// One layer's attention.
pub struct Cca {
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
    /// `ssm_conv1d`: `[n_qk][2]`, the earlier token's tap first.
    pub depthwise: Arc<[f32]>,
    pub depthwise_b: Arc<[f32]>,
    /// `cca_conv_grp`: `[2][n_head + N_KV][hd][hd]`, the earlier token's tap
    /// first, a row an output.
    pub grouped: Arc<[f32]>,
    pub grouped_b: Arc<[f32]>,
    /// `cca_temp`, one a K/V head.
    pub temperature: Arc<[f32]>,
}

/// What a layer keeps of a sequence.
pub struct LayerCache {
    k: KvBuf,
    v: KvBuf,
    /// The last two tokens' raw queries and keys, `[2][n_qk]`, oldest first.
    qk: Vec<f32>,
    /// The second half of the last token's raw value.
    v_before: Vec<f32>,
}

impl LayerCache {
    /// A fresh sequence's: no rows, and zeros before the first token.
    pub fn new(hp: &Zaya1Hparams, dtype: KvDtype) -> Self {
        Self {
            k: KvBuf::new(dtype),
            v: KvBuf::new(dtype),
            qk: vec![0.0; 2 * hp.n_qk()],
            v_before: vec![0.0; hp.head_dim],
        }
    }
}

impl Cca {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        vec![
            (&self.wq, "attn_q"),
            (&self.wk, "attn_k"),
            (&self.wv, "attn_v"),
            (&self.wo, "attn_output"),
        ]
    }

    /// The tokens from position `start` on, `x` their normed rows.
    pub fn forward(
        &self,
        hp: &Zaya1Hparams,
        cache: &mut LayerCache,
        x: &[f32],
        start: usize,
        graph: AttnGraph,
    ) -> Vec<f32> {
        let (nh, hd, n) = (hp.n_head, hp.head_dim, x.len() / hp.n_embd);
        let q_raw = mul_mat(&self.wq, x, n);
        let k_raw = mul_mat(&self.wk, x, n);
        let v_raw = mul_mat(&self.wv, x, n);

        // The two tokens before the batch, then its own.
        let mut raw = std::mem::take(&mut cache.qk);
        for (q, k) in q_raw
            .chunks_exact(nh * hd)
            .zip(k_raw.chunks_exact(N_KV * hd))
        {
            raw.extend_from_slice(q);
            raw.extend_from_slice(k);
        }
        let mut qk = self.convolve(hp, &raw);
        cache.qk = raw.split_off(n * hp.n_qk());

        let mut q = Vec::with_capacity(n * nh * hd);
        for (i, (qk, raw)) in qk
            .chunks_exact_mut(hp.n_qk())
            .zip(
                q_raw
                    .chunks_exact(nh * hd)
                    .zip(k_raw.chunks_exact(N_KV * hd)),
            )
            .enumerate()
        {
            self.normalize(hp, qk, raw, start + i);
            let (q_row, k_row) = qk.split_at(nh * hd);
            q.extend_from_slice(q_row);
            cache.k.extend_from_f32(k_row);
        }
        for v in v_raw.chunks_exact(N_KV * hd) {
            let (own, next) = v.split_at(hd);
            cache.v.extend_from_f32(own);
            cache.v.extend_from_f32(&cache.v_before);
            cache.v_before.copy_from_slice(next);
        }
        mul_mat(&self.wo, &attend(hp, cache, &q, start, graph), n)
    }

    /// Both convolutions over `raw`, two rows of history and then the
    /// batch's: a row for each of the batch's.
    fn convolve(&self, hp: &Zaya1Hparams, raw: &[f32]) -> Vec<f32> {
        let (hd, n_qk) = (hp.head_dim, hp.n_qk());
        let rows: Vec<&[f32]> = raw.chunks_exact(n_qk).collect();
        // `ggml_ssm_conv`, then its bias.
        let first: Vec<Vec<f32>> = rows
            .windows(2)
            .map(|pair| {
                let taps = self
                    .depthwise
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .zip(&*self.depthwise_b);
                taps.enumerate()
                    .map(|(c, (w, b))| scalar_loop_dot(&[pair[0][c], pair[1][c]], w) + b)
                    .collect()
            })
            .collect();
        // `zaya1_conv_grouped` (`:125-143`). Its right-hand side is a view
        // across the groups, which `tinyBLAS` never takes.
        let (before, now) = self.grouped.split_at(self.grouped.len() / 2);
        let mut out = Vec::with_capacity((rows.len() - 2) * n_qk);
        for pair in first.windows(2) {
            for (o, b) in self.grouped_b.iter().enumerate() {
                let (group, row) = (o / hd * hd, o * hd..(o + 1) * hd);
                let tap = |w: &[f32], x: &[f32]| vec_dot(&w[row.clone()], &x[group..group + hd]);
                out.push(tap(before, &pair[0]) + tap(now, &pair[1]) + b);
            }
        }
        out
    }

    /// One token's convolved `qk` plus what its raw queries and keys add,
    /// normalized, scaled and turned (`:163-181,217-228`).
    fn normalize(&self, hp: &Zaya1Hparams, qk: &mut [f32], raw: (&[f32], &[f32]), pos: usize) {
        let (nh, hd) = (hp.n_head, hp.head_dim);
        let n_rep = nh / N_KV;
        let (q_out, k_out) = qk.split_at_mut(nh * hd);
        for g in 0..N_KV {
            let k_raw = &raw.1[g * hd..(g + 1) * hd];
            let mut sum = vec![0.0f32; hd];
            for r in 0..n_rep {
                let at = (g * n_rep + r) * hd;
                for c in 0..hd {
                    let res = (raw.0[at + c] + k_raw[c]) * 0.5;
                    q_out[at + c] += res;
                    sum[c] = if r == 0 { res } else { sum[c] + res };
                }
            }
            let mean = 1.0 / n_rep as f32;
            for (k, s) in k_out[g * hd..].iter_mut().zip(&sum) {
                *k += s * mean;
            }
        }
        let root = (hd as f32).sqrt();
        for head in q_out.chunks_exact_mut(hd).chain(k_out.chunks_exact_mut(hd)) {
            l2_normalize(head, L2_EPS);
            head.iter_mut().for_each(|x| *x *= root);
        }
        for (head, t) in k_out.chunks_exact_mut(hd).zip(&*self.temperature) {
            head.iter_mut().for_each(|x| *x *= t);
        }
        for head in qk.chunks_exact_mut(hd) {
            apply_rope(&mut head[..hp.n_rot], pos, hp.rope_theta);
        }
    }
}

/// `build_attn` over every row so far, `q` the batch's queries.
fn attend(
    hp: &Zaya1Hparams,
    cache: &LayerCache,
    q: &[f32],
    start: usize,
    graph: AttnGraph,
) -> Vec<f32> {
    let (nh, hd) = (hp.n_head, hp.head_dim);
    let n = q.len() / (nh * hd);
    let score = Score::per_head_width(None);
    if graph == AttnGraph::Flash && takes_tiled(n, hd) {
        return causal_gqa_attention_prefill_tiled(
            q,
            &cache.k.view().to_f32_cow_read_as(KvDtype::F16),
            &cache.v.view().to_f32_cow_read_as(KvDtype::F16),
            nh,
            N_KV,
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
            cache.k.view().slice(0..seen * N_KV * hd),
            cache.v.view().slice(0..seen * N_KV * hd),
            nh,
            N_KV,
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
