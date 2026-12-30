//! Kimi's delta attention (`build_kda_layer`): Q, K and V through a causal
//! depthwise convolution each, and the gated delta rule
//! ([`frink_core::gdn`]) with a decay for every key channel of a head. The
//! output is normed head by head and gated by a sigmoid.
//!
//! Kimi K3's engine has the same recurrence token by token from its own
//! tensors ([`crate::kda`]); this one follows ggml's op, a ubatch at a time.

use std::sync::Arc;

use frink_core::gdn::{delta_step, gdn_l2_norm, DeltaDims, HeadMap};
use frink_core::ggml_f32::vec_silu;
use frink_core::mamba2::{conv_step, softplus};
use frink_core::matmul::rms_norm;
use frink_core::recurrent_state::RecurrentState;
use frink_core::weight_matrix::WeightMatrix;

use super::{Glm5NextHparams, KdaHparams};
use crate::models::deepseek4::graph::mul_mat;
use crate::models::deepseek4::hc::sigmoid;

/// `build_gdn_l2_norm`'s epsilon here, whatever the header's norms use
/// (`:832`).
const L2_EPS: f32 = 1e-6;

/// One layer's tensors. `d_inner` is `n_head * head_dim`.
pub struct Kda {
    pub dims: DeltaDims,
    pub d_conv: usize,
    /// `attn_q`, `attn_k` and `attn_v`, `[d_inner, n_embd]`.
    pub qkv: [WeightMatrix; 3],
    /// `ssm_conv1d_q`, `_k` and `_v` one after the other,
    /// `[3 * d_inner][d_conv]`.
    pub taps: Vec<f32>,
    /// `ssm_f_a` then `ssm_f_b`: the decay gate, at low rank.
    pub decay: [WeightMatrix; 2],
    /// `ssm_dt.bias`, `[d_inner]`.
    pub decay_bias: Arc<[f32]>,
    /// `ssm_a`, `[n_head]`, stored negative.
    pub a: Arc<[f32]>,
    /// `ssm_beta`, `[n_head, n_embd]`.
    pub beta: WeightMatrix,
    /// `ssm_g_a` then `ssm_g_b`: the output gate, at low rank.
    pub gate: [WeightMatrix; 2],
    /// `ssm_norm`, `[head_dim]`.
    pub norm: Arc<[f32]>,
    pub wo: WeightMatrix,
}

/// The log decay of one key channel from its gate's value and its head's
/// `ssm_a` (`:805-816`).
fn log_decay(gate: f32, a: f32, lower_bound: Option<f32>) -> f32 {
    match lower_bound {
        Some(bound) => sigmoid(-(gate * a)) * bound,
        None => softplus(gate) * a,
    }
}

impl Kda {
    pub fn dims(n_head: usize, kda: KdaHparams) -> DeltaDims {
        DeltaDims {
            n_k_heads: n_head,
            n_v_heads: n_head,
            head_dim: kda.head_dim,
            map: HeadMap::Tiled,
        }
    }

    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let [q, k, v] = &self.qkv;
        vec![
            (q, "attn_q"),
            (k, "attn_k"),
            (v, "attn_v"),
            (&self.decay[0], "ssm_f_a"),
            (&self.decay[1], "ssm_f_b"),
            (&self.beta, "ssm_beta"),
            (&self.gate[0], "ssm_g_a"),
            (&self.gate[1], "ssm_g_b"),
            (&self.wo, "attn_output"),
        ]
    }

    pub fn zero_state(&self) -> RecurrentState {
        RecurrentState::zeros(
            (self.d_conv - 1) * self.taps.len() / self.d_conv,
            self.dims.state_len(),
        )
    }

    /// `n` tokens, `x` their normed inputs.
    pub fn forward(
        &self,
        hp: &Glm5NextHparams,
        state: &mut RecurrentState,
        x: &[f32],
        n: usize,
    ) -> Vec<f32> {
        let (hd, d_inner) = (self.dims.head_dim, self.wo.cols());
        let two = |[a, b]: &[WeightMatrix; 2]| mul_mat(b, &mul_mat(a, x, n), n);
        let projected = self.qkv.each_ref().map(|w| mul_mat(w, x, n));
        let mut decay = two(&self.decay);
        for row in decay.chunks_exact_mut(d_inner) {
            for (c, (g, bias)) in row.iter_mut().zip(self.decay_bias.iter()).enumerate() {
                *g = log_decay(*g + bias, self.a[c / hd], hp.kda.gate_lower_bound);
            }
        }
        let mut beta = mul_mat(&self.beta, x, n);
        beta.iter_mut().for_each(|b| *b = sigmoid(*b));

        let n_head = self.a.len();
        let mut out = vec![0f32; n * d_inner];
        let mut qkv = vec![0f32; 3 * d_inner];
        for (i, out) in out.chunks_exact_mut(d_inner).enumerate() {
            let token = i * d_inner..(i + 1) * d_inner;
            let input = projected.each_ref().map(|p| &p[token.clone()]).concat();
            conv_step(&mut state.conv, &self.taps, self.d_conv, &input, &mut qkv);
            // Three tensors upstream, so three runs of lanes.
            qkv.chunks_exact_mut(d_inner).for_each(vec_silu);
            let (qk, v) = qkv.split_at_mut(2 * d_inner);
            qk.chunks_exact_mut(hd)
                .for_each(|head| gdn_l2_norm(head, L2_EPS));
            let (q, k) = qk.split_at(d_inner);
            delta_step(
                self.dims,
                &mut state.ssm,
                q,
                k,
                v,
                &decay[token],
                &beta[i * n_head..(i + 1) * n_head],
                out,
            );
        }
        let gate = two(&self.gate);
        for (out, gate) in out.chunks_exact_mut(hd).zip(gate.chunks_exact(hd)) {
            let normed = rms_norm(out, &self.norm, hp.rms_eps);
            for ((o, x), g) in out.iter_mut().zip(normed).zip(gate) {
                *o = x * sigmoid(*g);
            }
        }
        mul_mat(&self.wo, &out, n)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The bound is the largest forgetting there is, and a closed gate
    /// forgets nothing. Without one the decay has no floor.
    #[test]
    fn the_lower_bound_is_the_floor_of_the_log_decay() {
        let a = -2.0;
        assert_eq!(log_decay(40.0, a, Some(-5.0)), -5.0);
        assert!(log_decay(-40.0, a, Some(-5.0)).abs() < 1e-30);
        assert_eq!(log_decay(0.0, a, Some(-5.0)), -2.5);
        assert_eq!(log_decay(40.0, a, None), -80.0);
        assert_eq!(log_decay(0.0, a, None), 2f32.ln() * a);
    }
}
