//! Kimi's delta attention, as `glm5-next.cpp` (`build_kda_layer`),
//! `kimi-linear.cpp`, `kimi-k3.cpp`, `kimi-k31.cpp`, `bailingmoe3.cpp` and
//! `raon1-mini.cpp` have it: Q, K and V through a causal depthwise
//! convolution each, and the gated delta rule ([`frink_core::gdn`]) with a
//! decay for every key channel of a head. The output is normed head by head
//! and gated by a sigmoid.
//!
//! The engine of Kimi K3 directories has the same recurrence token by token
//! from its own tensors ([`crate::kda`]); this one follows ggml's op, a ubatch at a time.

use std::sync::Arc;

use frink_core::gdn::{delta_step, gdn_l2_norm, l2_normalize, DeltaDims, HeadMap};
use frink_core::ggml_f32::vec_silu;
use frink_core::mamba2::{conv_step, softplus};
use frink_core::matmul::rms_norm;
use frink_core::recurrent_state::RecurrentState;
use frink_core::weight_matrix::WeightMatrix;

use crate::gdn::sigmoid;
use crate::loader::LoadError;
use crate::models::deepseek4::graph::mul_mat;
use crate::models::deepseek4::load::Reader;

/// How a graph makes the two gates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum KdaGates {
    /// Both of two matrices of low rank, `ssm_f_a`, `ssm_f_b` and `ssm_g_a`,
    /// `ssm_g_b`.
    LowRank,
    /// The output gate of one, `ssm_g`.
    WholeOutput,
    /// Each of one, `ssm_f_a` and `ssm_g_a`, with `ssm_a` stored positive.
    Whole,
}

/// What a file's keys, and the graph that reads them, say of these layers.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KdaHparams {
    /// `ssm.conv_kernel`.
    pub d_conv: usize,
    /// `kda.head_dim`: a head's key and value width.
    pub head_dim: usize,
    /// `kda.gate_lower_bound`: the log decay is this times a sigmoid
    /// rather than a softplus.
    pub gate_lower_bound: Option<f32>,
    /// Of the output's norm.
    pub rms_eps: f32,
    /// `build_gdn_l2_norm`'s epsilon, on Q and K.
    pub l2_eps: f32,
    /// Whether that is the least the norm is taken for (`ggml_l2_norm`)
    /// rather than a term under its root (`build_gdn_l2_norm`).
    pub l2_floor: bool,
    pub gates: KdaGates,
    /// The width between a low-rank decay gate's two matrices.
    pub decay_rank: usize,
    /// Whether a decay without a bound is `-softplus(-(gate * a))` rather
    /// than `softplus(gate) * a`.
    pub rate_inside: bool,
    /// Whether a head writes by another gate than it erases by
    /// (`ssm_rda`).
    pub writes_apart: bool,
}

/// One layer's tensors. `d_inner` is `n_head * head_dim`.
pub struct Kda {
    pub hp: KdaHparams,
    pub dims: DeltaDims,
    /// `attn_q`, `attn_k` and `attn_v`, `[d_inner, n_embd]`.
    pub qkv: [WeightMatrix; 3],
    /// `ssm_conv1d_q`, `_k` and `_v` one after the other,
    /// `[3 * d_inner][d_conv]`.
    pub taps: Vec<f32>,
    /// The decay gate: `ssm_f_a`, then `ssm_f_b` where it is of low rank.
    pub decay: Vec<WeightMatrix>,
    /// `ssm_dt.bias`, `[d_inner]`.
    pub decay_bias: Arc<[f32]>,
    /// `ssm_a`, `[n_head]`, negative.
    pub a: Arc<[f32]>,
    /// `ssm_beta`, `[n_head, n_embd]`.
    pub beta: WeightMatrix,
    /// `ssm_rda`, `[n_head, n_embd]`: what the write gate has beyond
    /// `beta`, before the sigmoid.
    pub write: Option<WeightMatrix>,
    /// The output gate, as [`KdaGates`] says.
    pub gate: Vec<WeightMatrix>,
    /// `ssm_norm`, `[head_dim]`.
    pub norm: Arc<[f32]>,
    pub wo: WeightMatrix,
}

/// What the device reads beside a layer's tensors: `ssm_conv1d_{q,k,v}`
/// apart, each projection having its convolution.
#[cfg(feature = "metal")]
pub(crate) struct KdaPlan([Arc<[f32]>; 3]);

#[cfg(feature = "metal")]
impl KdaPlan {
    pub fn new(k: &Kda) -> Self {
        let each = k.taps.len() / 3;
        Self(std::array::from_fn(|i| {
            k.taps[i * each..(i + 1) * each].into()
        }))
    }
}

#[cfg(feature = "metal")]
impl Kda {
    /// The layer as the device takes it, `plan` made of it.
    pub(crate) fn on_metal<'a>(
        &'a self,
        plan: &'a KdaPlan,
    ) -> Result<frink_metal::delta_attn::KdaMetal<'a>, crate::device_plan::Refused> {
        let why = "the delta attention's weights have no Metal kernel";
        let m = |m| crate::device_plan::launch(m, why);
        let each = |chain: &'a [WeightMatrix]| chain.iter().map(m).collect::<Result<_, _>>();
        let [q, k, v] = &self.qkv;
        Ok(frink_metal::delta_attn::KdaMetal {
            n_head: self.dims.n_k_heads,
            head_dim: self.dims.head_dim,
            d_conv: self.hp.d_conv,
            qkv: [m(q)?, m(k)?, m(v)?],
            taps: plan.0.each_ref(),
            decay: each(&self.decay)?,
            decay_bias: &self.decay_bias,
            a: &self.a,
            lower_bound: self.hp.gate_lower_bound,
            rate_inside: self.hp.rate_inside,
            beta: m(&self.beta)?,
            write: self.write.as_ref().map(m).transpose()?,
            gate: each(&self.gate)?,
            norm: &self.norm,
            rms_eps: self.hp.rms_eps,
            l2_eps: self.hp.l2_eps,
            l2_floor: self.hp.l2_floor,
            wo: m(&self.wo)?,
        })
    }
}

/// `x` through one matrix after the other.
fn in_turn(matrices: &[WeightMatrix], x: &[f32], n: usize) -> Vec<f32> {
    let [first, rest @ ..] = matrices else {
        unreachable!("a gate without a matrix");
    };
    rest.iter()
        .fold(mul_mat(first, x, n), |x, m| mul_mat(m, &x, n))
}

/// The log decay of one key channel from its gate's value and its head's
/// `ssm_a` (`glm5-next.cpp:805-816`, `raon1-mini.cpp`'s `build_rda_gate`).
fn log_decay(gate: f32, a: f32, hp: &KdaHparams) -> f32 {
    match hp.gate_lower_bound {
        Some(bound) => sigmoid(-(gate * a)) * bound,
        None if hp.rate_inside => -softplus(-(gate * a)),
        None => softplus(gate) * a,
    }
}

/// What V is scaled by where a head writes with `sigmoid(beta + more)` and
/// erases with `sigmoid(beta)`: the one over the other.
fn write_share(beta: f32, more: f32) -> f32 {
    (softplus(-beta) - softplus(-(beta + more))).exp()
}

impl Kda {
    /// The tensors of block `r`, `d` the model's width, `ssm_a` of the
    /// shape `a_dims`, which holds a number a head.
    pub(crate) fn load(
        r: &Reader<'_>,
        (d, n_head): (usize, usize),
        a_dims: &[usize],
        hp: KdaHparams,
    ) -> Result<Kda, LoadError> {
        let d_inner = n_head * hp.head_dim;
        let taps = |of: &str| r.f32s(&format!("ssm_conv1d_{of}"), &[hp.d_conv, 1, d_inner]);
        let two = |name: &str, rank: usize| -> Result<Vec<WeightMatrix>, LoadError> {
            Ok(vec![
                r.mat(&format!("{name}_a"), &[d, rank])?,
                r.mat(&format!("{name}_b"), &[rank, d_inner])?,
            ])
        };
        let decay = || two("ssm_f", hp.decay_rank);
        let one = |name: &str| Ok::<_, LoadError>(vec![r.mat(name, &[d, d_inner])?]);
        let (decay, gate) = match hp.gates {
            KdaGates::LowRank => (decay()?, two("ssm_g", hp.head_dim)?),
            KdaGates::WholeOutput => (decay()?, one("ssm_g")?),
            KdaGates::Whole => (one("ssm_f_a")?, one("ssm_g_a")?),
        };
        let mut a = r.named("ssm_a", a_dims)?;
        if hp.gates == KdaGates::Whole {
            a.iter_mut().for_each(|a| *a = -*a);
        }
        Ok(Kda {
            hp,
            dims: DeltaDims {
                n_k_heads: n_head,
                n_v_heads: n_head,
                head_dim: hp.head_dim,
                map: HeadMap::Tiled,
            },
            qkv: [
                r.mat("attn_q", &[d, d_inner])?,
                r.mat("attn_k", &[d, d_inner])?,
                r.mat("attn_v", &[d, d_inner])?,
            ],
            taps: [taps("q")?, taps("k")?, taps("v")?].concat(),
            decay,
            decay_bias: r.named("ssm_dt.bias", &[d_inner])?.into(),
            a: a.into(),
            beta: r.mat("ssm_beta", &[d, n_head])?,
            write: hp
                .writes_apart
                .then(|| r.mat("ssm_rda", &[d, n_head]))
                .transpose()?,
            gate,
            norm: r.vec("ssm_norm", &[hp.head_dim])?.into(),
            wo: r.mat("attn_output", &[d_inner, d])?,
        })
    }

    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let [q, k, v] = &self.qkv;
        let mut m = vec![
            (q, "attn_q"),
            (k, "attn_k"),
            (v, "attn_v"),
            (&self.beta, "ssm_beta"),
            (&self.wo, "attn_output"),
        ];
        m.extend(self.write.iter().map(|w| (w, "ssm_rda")));
        m.extend(self.decay.iter().map(|g| (g, "ssm_f")));
        m.extend(self.gate.iter().map(|g| (g, "ssm_g")));
        m
    }

    pub fn zero_state(&self) -> RecurrentState {
        RecurrentState::zeros(
            (self.hp.d_conv - 1) * self.taps.len() / self.hp.d_conv,
            self.dims.state_len(),
        )
    }

    /// `n` tokens, `x` their normed inputs.
    pub fn forward(&self, state: &mut RecurrentState, x: &[f32], n: usize) -> Vec<f32> {
        let (hp, hd, d_inner) = (&self.hp, self.dims.head_dim, self.wo.cols());
        let projected = self.qkv.each_ref().map(|w| mul_mat(w, x, n));
        let mut decay = in_turn(&self.decay, x, n);
        for row in decay.chunks_exact_mut(d_inner) {
            for (c, (g, bias)) in row.iter_mut().zip(self.decay_bias.iter()).enumerate() {
                *g = log_decay(*g + bias, self.a[c / hd], hp);
            }
        }
        let mut beta = mul_mat(&self.beta, x, n);
        let write = self.write.as_ref().map(|w| {
            let more = mul_mat(w, x, n);
            let shares = beta.iter().zip(more).map(|(&b, m)| write_share(b, m));
            shares.collect::<Vec<f32>>()
        });
        beta.iter_mut().for_each(|b| *b = sigmoid(*b));

        let n_head = self.a.len();
        let mut out = vec![0f32; n * d_inner];
        let mut qkv = vec![0f32; 3 * d_inner];
        for (i, out) in out.chunks_exact_mut(d_inner).enumerate() {
            let token = i * d_inner..(i + 1) * d_inner;
            let input = projected.each_ref().map(|p| &p[token.clone()]).concat();
            conv_step(&mut state.conv, &self.taps, hp.d_conv, &input, &mut qkv);
            // Three tensors upstream, so three runs of lanes.
            qkv.chunks_exact_mut(d_inner).for_each(vec_silu);
            let (qk, v) = qkv.split_at_mut(2 * d_inner);
            if let Some(shares) = &write {
                let heads = v.chunks_exact_mut(hd).zip(&shares[i * n_head..]);
                heads.for_each(|(head, share)| head.iter_mut().for_each(|v| *v *= share));
            }
            let unit = if hp.l2_floor {
                l2_normalize
            } else {
                gdn_l2_norm
            };
            qk.chunks_exact_mut(hd)
                .for_each(|head| unit(head, hp.l2_eps));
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
        let gate = in_turn(&self.gate, x, n);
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

    fn hp(gate_lower_bound: Option<f32>, rate_inside: bool) -> KdaHparams {
        KdaHparams {
            d_conv: 4,
            head_dim: 32,
            gate_lower_bound,
            rms_eps: 1e-6,
            l2_eps: 1e-6,
            l2_floor: false,
            gates: KdaGates::LowRank,
            decay_rank: 32,
            rate_inside,
            writes_apart: false,
        }
    }

    /// The bound is the largest forgetting there is, and a closed gate
    /// forgets nothing. Without one the decay has no floor.
    #[test]
    fn the_lower_bound_is_the_floor_of_the_log_decay() {
        let (a, bounded, free) = (-2.0, hp(Some(-5.0), false), hp(None, false));
        assert_eq!(log_decay(40.0, a, &bounded), -5.0);
        assert!(log_decay(-40.0, a, &bounded).abs() < 1e-30);
        assert_eq!(log_decay(0.0, a, &bounded), -2.5);
        assert_eq!(log_decay(40.0, a, &free), -80.0);
        assert_eq!(log_decay(0.0, a, &free), 2f32.ln() * a);
    }

    /// The rate inside the softplus says how fast the gate opens, and not
    /// what an open one is worth at 0.
    #[test]
    fn a_rate_inside_the_softplus_scales_the_gate_alone() {
        let (a, inside) = (-2.0, hp(None, true));
        assert_eq!(log_decay(40.0, a, &inside), -80.0);
        assert_eq!(log_decay(0.0, a, &inside), -(2f32.ln()));
        assert_eq!(log_decay(1.0, a, &inside), -softplus(2.0));
    }

    #[test]
    fn a_head_writes_by_its_own_gate() {
        assert_eq!(write_share(0.7, 0.0), 1.0);
        for (beta, more) in [(0.7f32, -1.5f32), (-2.0, 3.0)] {
            let want = sigmoid(beta + more) / sigmoid(beta);
            assert!((write_share(beta, more) / want - 1.0).abs() < 1e-6);
        }
    }
}
