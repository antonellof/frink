//! The gated delta product (`build_gdp`, `nemochonk.cpp:352-411`): a
//! causal convolution over the projected queries, keys and values, then
//! three updates of one fast-weight state per token. The decay applies
//! before the first update, and the query reads after the last.
//!
//! The query, key and value of a head are 128, 128 and 64 wide. Upstream
//! pads the value with zeros into a square state; the padded rows stay
//! zero and are not kept here
//! ([`frink_core::gdn::delta_product_step`]).

use frink_core::gdn::{delta_product_step, gdn_l2_norm, DeltaDims, HeadMap};
use frink_core::ggml_f32::vec_silu;
use frink_core::mamba2::{conv_rows, softplus};
use frink_core::recurrent_state::RecurrentState;
use frink_core::weight_matrix::WeightMatrix;

use super::NemochonkHparams;
use crate::models::deepseek4::graph::mul_mat;
use crate::norm::NormOp;

/// `ssm.state_size`: a head's key width.
pub const D_KEY: usize = 128;
/// `ssm.inner_size / ssm.group_count`: a head's value width.
pub const D_VALUE: usize = 64;
/// `ssm_householder_count` (`:24`).
pub const UPDATES: usize = 3;
/// `ssm.conv_kernel`.
pub const D_CONV: usize = 4;
/// The l2 norms' epsilon (`:380-381`).
const L2_EPS: f32 = 1e-6;

/// The convolution's channels: one query and three keys and values.
pub fn channels(groups: usize) -> usize {
    groups * (D_KEY + UPDATES * (D_KEY + D_VALUE))
}

/// One recurrent layer's tensors.
pub struct Gdp {
    pub wq: WeightMatrix,
    pub wk: WeightMatrix,
    pub wv: WeightMatrix,
    pub wo: WeightMatrix,
    pub gate: WeightMatrix,
    /// `[channels][D_CONV]`.
    pub conv: Vec<f32>,
    pub alpha: WeightMatrix,
    pub beta: WeightMatrix,
    /// `ssm_a`, stored negative.
    pub a: Vec<f32>,
    pub dt_bias: Vec<f32>,
    /// `ssm_norm`, a weight per head AND channel ([`NormOp::RmsGrouped`]
    /// over the heads).
    pub norm: NormOp,
}

impl Gdp {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        vec![
            (&self.wq, "attn_q"),
            (&self.wk, "attn_k"),
            (&self.wv, "attn_v"),
            (&self.wo, "attn_output"),
            (&self.gate, "attn_gate"),
            (&self.alpha, "ssm_alpha"),
            (&self.beta, "ssm_beta"),
        ]
    }

    pub fn zero_state(hp: &NemochonkHparams) -> RecurrentState {
        RecurrentState::zeros(
            (D_CONV - 1) * channels(hp.groups),
            hp.groups * D_VALUE * D_KEY,
        )
    }

    /// `n` consecutive tokens, `x` their normed reads of the streams.
    pub fn forward(
        &self,
        hp: &NemochonkHparams,
        state: &mut RecurrentState,
        x: &[f32],
        n: usize,
    ) -> Vec<f32> {
        let h = hp.groups;
        let width = channels(h);
        let projected = [&self.wq, &self.wk, &self.wv].map(|w| (mul_mat(w, x, n), w.rows()));
        let mut qkv = Vec::with_capacity(n * width);
        for t in 0..n {
            for (rows, w) in &projected {
                qkv.extend_from_slice(&rows[t * w..(t + 1) * w]);
            }
        }
        let mut mixed = vec![0f32; n * width];
        conv_rows(
            &mut state.conv,
            &self.conv,
            width,
            D_CONV,
            &qkv,
            width,
            n,
            &mut mixed,
            |_, sum| sum,
        );
        mixed.chunks_exact_mut(width).for_each(vec_silu);

        let beta: Vec<f32> = mul_mat(&self.beta, x, n)
            .iter()
            .map(|b| 1.0 / (1.0 + (-b).exp()))
            .collect();
        let decay: Vec<f32> = mul_mat(&self.alpha, x, n)
            .chunks_exact(h)
            .flat_map(|row| row.iter().zip(&self.dt_bias).zip(&self.a))
            .map(|((x, b), a)| {
                let g = softplus(x + b) * a;
                if hp.decay_min < 0.0 {
                    g.min(0.0).max(hp.decay_min)
                } else {
                    g
                }
            })
            .collect();

        let dims = DeltaDims {
            n_k_heads: h,
            n_v_heads: h,
            head_dim: D_KEY,
            map: HeadMap::Tiled,
        };
        let inner = h * D_VALUE;
        let mut out = vec![0f32; n * inner];
        for (t, (row, out)) in mixed
            .chunks_exact_mut(width)
            .zip(out.chunks_exact_mut(inner))
            .enumerate()
        {
            let (q, kv) = row.split_at_mut(h * D_KEY);
            let (k, v) = kv.split_at_mut(UPDATES * h * D_KEY);
            for heads in [&mut *q, &mut *k] {
                for head in heads.as_chunks_mut::<D_KEY>().0 {
                    gdn_l2_norm(head, L2_EPS);
                }
            }
            delta_product_step(
                dims,
                D_VALUE,
                UPDATES,
                &mut state.ssm,
                q,
                k,
                v,
                &decay[t * h..(t + 1) * h],
                &beta[t * UPDATES * h..(t + 1) * UPDATES * h],
                out,
            );
        }
        // Gated first, then normed per head: the reverse of Qwen3.5's.
        let mut gated = mul_mat(&self.gate, x, n);
        gated.chunks_exact_mut(inner).for_each(vec_silu);
        gated.iter_mut().zip(&out).for_each(|(g, o)| *g *= o);
        let normed: Vec<f32> = gated
            .chunks_exact(inner)
            .flat_map(|row| self.norm.apply(row, hp.rms_eps))
            .collect();
        mul_mat(&self.wo, &normed, n)
    }
}
