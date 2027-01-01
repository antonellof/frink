//! The time mix of RWKV-7 (`src/models/rwkv7-base.cpp:33-175` at the pin,
//! `447c7e64`), which `rwkv7` and `arwkv7` both run.
//!
//! A token's row `x` is mixed with the one before it, each time with weights
//! of its own, into what makes the receptance, the decay, the key, the value,
//! the in-context learning rate and the gate. The recurrence over a matrix a
//! head is `frink_core::ggml_f32::wkv7`.

use std::sync::Arc;

use frink_core::gdn::l2_normalize;
use frink_core::ggml_f32::{vec_sum, wkv7, WkvRows};
use frink_core::matmul::layer_norm;
use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::TensorSource;

use super::rwkv::{count, RwkvHparams};
use crate::gdn::sigmoid;
use crate::loader::required::refuse;
use crate::loader::LoadError;
use crate::models::deepseek4::graph::mul_mat;
use crate::models::deepseek4::load::Reader;

/// `ggml_l2_norm`'s epsilon (`:107`).
const KEY_EPS: f32 = 1e-12;
/// The group norm's (`:137`, `rwkv6-base.cpp:165`).
const GROUP_EPS: f32 = 64e-5;

/// Ranks of the low-rank terms (`rwkv7.cpp:6-9`).
#[derive(Debug, Clone, PartialEq)]
pub struct Ranks {
    pub decay: usize,
    pub iclr: usize,
    pub value_mix: usize,
    pub gate: usize,
}

impl Ranks {
    pub(super) fn read(file: &impl TensorSource, arch: &str) -> Result<Self, LoadError> {
        let rank = |name: &str| count(file, arch, &format!("attention.{name}"));
        Ok(Self {
            decay: rank("decay_lora_rank")?,
            iclr: rank("iclr_lora_rank")?,
            value_mix: rank("value_residual_mix_lora_rank")?,
            gate: file
                .metadata_u64(&format!("{arch}.attention.gate_lora_rank"))
                .unwrap_or(0) as usize,
        })
    }
}

/// `up @ f(down @ x)`, and a bias where the graph adds one.
pub struct LowRank {
    pub down: WeightMatrix,
    pub up: WeightMatrix,
    pub bias: Option<Arc<[f32]>>,
}

impl LowRank {
    pub(super) fn apply(&self, x: &[f32], n: usize, f: impl Fn(f32) -> f32) -> Vec<f32> {
        let mut inner = mul_mat(&self.down, x, n);
        inner.iter_mut().for_each(|v| *v = f(*v));
        let mut out = mul_mat(&self.up, &inner, n);
        if let Some(bias) = &self.bias {
            add_bias(&mut out, bias);
        }
        out
    }
}

/// Adds `bias` to every row of `x`.
pub(super) fn add_bias(x: &mut [f32], bias: &[f32]) {
    for row in x.chunks_exact_mut(bias.len()) {
        row.iter_mut().zip(bias).for_each(|(v, b)| *v += b);
    }
}

/// `time_mix_ln`, the weight and the bias, over each head of every row of `x`.
pub(super) fn norm_heads(x: &mut [f32], [weight, bias]: &[Arc<[f32]>; 2], head_size: usize) {
    for row in x.chunks_exact_mut(weight.len()) {
        let heads = row.chunks_exact_mut(head_size);
        let params = weight
            .chunks_exact(head_size)
            .zip(bias.chunks_exact(head_size));
        for (head, (w, b)) in heads.zip(params) {
            head.copy_from_slice(&layer_norm(head, w, b, GROUP_EPS));
        }
    }
}

/// One layer's time mix.
pub struct TimeMix {
    /// `time_mix_lerp_fused`: a row each for the receptance, the decay, the
    /// key, the value, the learning rate and, where there is one, the gate.
    pub(super) lerp: Arc<[f32]>,
    pub(super) receptance: WeightMatrix,
    pub(super) key: WeightMatrix,
    pub(super) value: WeightMatrix,
    pub(super) decay: LowRank,
    pub(super) learning_rate: LowRank,
    /// How much of the first layer's value a later one takes; `None` in the
    /// first.
    pub(super) first_value: Option<LowRank>,
    pub(super) gate: Option<LowRank>,
    pub(super) k_k: Arc<[f32]>,
    pub(super) k_a: Arc<[f32]>,
    pub(super) r_k: Arc<[f32]>,
    /// `time_mix_ln`, the weight and the bias of a norm over each head.
    pub(super) group_norm: Option<[Arc<[f32]>; 2]>,
    pub(super) output: WeightMatrix,
}

/// `(before - x) * lerp + x`.
pub(super) fn mixed(x: &[f32], before: &[f32], lerp: &[f32]) -> Vec<f32> {
    x.iter()
        .zip(before)
        .zip(lerp.iter().cycle())
        .map(|((x, before), lerp)| {
            let moved = (before - x) * lerp;
            moved + x
        })
        .collect()
}

/// `time_mix_{letter}{1,2}`, and `time_mix_{letter}0` where `bias`.
fn low_rank(
    r: &Reader<'_>,
    letter: char,
    rank: usize,
    bias: bool,
    d: usize,
) -> Result<LowRank, LoadError> {
    Ok(LowRank {
        down: r.mat(&format!("time_mix_{letter}1"), &[d, rank])?,
        up: r.mat(&format!("time_mix_{letter}2"), &[rank, d])?,
        bias: match bias {
            true => Some(r.vec(&format!("time_mix_{letter}0"), &[d])?.into()),
            false => None,
        },
    })
}

impl TimeMix {
    /// Layer `il`'s. `every_part` where the graph's loader asks for the gate
    /// and the group norm (`rwkv7.cpp:91-108`); `arwkv7.cpp:73-97` takes a
    /// file without either.
    pub(super) fn load(
        r: &Reader<'_>,
        il: usize,
        hp: &RwkvHparams,
        ranks: &Ranks,
        every_part: bool,
    ) -> Result<Self, LoadError> {
        let d = hp.n_embd;
        // The first layer has the three tensors too, of another width, and
        // the graph never reads them.
        let first_value = low_rank(
            r,
            'v',
            if il == 0 { ranks.iclr } else { ranks.value_mix },
            true,
            d,
        )?;
        let gated = every_part || (r.has("time_mix_g1") && r.has("time_mix_g2"));
        let name = "time_mix_lerp_fused";
        let lerp = match r.vec(name, &[d, 1, 1, 6]) {
            Err(_) if !every_part => {
                let five = r.vec(name, &[d, 1, 1, 5])?;
                if gated {
                    return Err(refuse(
                        hp.arch,
                        format!(
                            "`blk.{il}.{name}.weight` has 5 mixes and the layer has a gate, which \
                             reads a sixth (rwkv7-base.cpp:61-63)"
                        ),
                    ));
                }
                five
            }
            six => six?,
        };
        let normed = every_part || r.has("time_mix_ln");
        let group_norm = match normed {
            true => Some([
                r.vec("time_mix_ln", &[d])?.into(),
                r.named("time_mix_ln.bias", &[d])?.into(),
            ]),
            false => None,
        };
        let square = |name: &str| r.mat(name, &[d, d]);
        Ok(Self {
            lerp: lerp.into(),
            receptance: square("time_mix_receptance")?,
            key: square("time_mix_key")?,
            value: square("time_mix_value")?,
            decay: low_rank(r, 'w', ranks.decay, true, d)?,
            learning_rate: low_rank(r, 'a', ranks.iclr, true, d)?,
            first_value: (il > 0).then_some(first_value),
            gate: match gated {
                true => Some(low_rank(r, 'g', ranks.gate, false, d)?),
                false => None,
            },
            k_k: r.vec("time_mix_k_k", &[d])?.into(),
            k_a: r.vec("time_mix_k_a", &[d])?.into(),
            r_k: r.vec("time_mix_r_k", &[d])?.into(),
            group_norm,
            output: square("time_mix_output")?,
        })
    }

    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let mut all = vec![
            (&self.receptance, "time_mix_receptance"),
            (&self.key, "time_mix_key"),
            (&self.value, "time_mix_value"),
            (&self.output, "time_mix_output"),
        ];
        let terms = [
            Some(&self.decay),
            Some(&self.learning_rate),
            self.first_value.as_ref(),
            self.gate.as_ref(),
        ];
        for term in terms.into_iter().flatten() {
            all.push((&term.down, "time_mix_lora_down"));
            all.push((&term.up, "time_mix_lora_up"));
        }
        all
    }

    /// The rows `x` of consecutive tokens, `before` the row ahead of each,
    /// over the sequence's `state`. The first layer leaves its values in
    /// `first`, where the others read them.
    pub fn forward(
        &self,
        x: &[f32],
        before: &[f32],
        first: &mut Option<Vec<f32>>,
        state: &mut [f32],
        head_size: usize,
    ) -> Vec<f32> {
        let d = self.k_k.len();
        let n = x.len() / d;
        let mut lerps = self.lerp.chunks_exact(d);
        let mut next = || mixed(x, before, lerps.next().expect("a mix for each reader"));
        let (xr, xw, xk, xv, xa) = (next(), next(), next(), next(), next());

        let r = mul_mat(&self.receptance, &xr, n);
        let mut w = self.decay.apply(&xw, n, f32::tanh);
        w.iter_mut()
            .for_each(|w| *w = (sigmoid(*w) * -0.606_531).exp());
        let mut k = mul_mat(&self.key, &xk, n);
        let mut v = mul_mat(&self.value, &xv, n);
        match (&self.first_value, first.as_ref()) {
            (Some(mix), Some(first)) => {
                let share = mix.apply(&xv, n, |v| v);
                for ((v, first), share) in v.iter_mut().zip(first).zip(share) {
                    let taken = (first - *v) * sigmoid(share);
                    *v += taken;
                }
            }
            (None, None) => *first = Some(v.clone()),
            _ => unreachable!("the first layer alone has no mix, and runs first"),
        }
        let gate = self.gate.as_ref().map(|g| g.apply(&next(), n, sigmoid));
        let mut a = self.learning_rate.apply(&xa, n, |v| v);
        a.iter_mut().for_each(|a| *a = sigmoid(*a));

        let by_channel = |x: &[f32], scale: &[f32]| -> Vec<f32> {
            x.iter()
                .zip(scale.iter().cycle())
                .map(|(x, s)| x * s)
                .collect()
        };
        let mut unit = by_channel(&k, &self.k_k);
        for head in unit.chunks_exact_mut(head_size) {
            l2_normalize(head, KEY_EPS);
        }
        let scaled = by_channel(&k, &self.k_a);
        for ((k, ka), a) in k.iter_mut().zip(&scaled).zip(&a) {
            let less = a * ka - ka;
            *k += less;
        }

        let minus: Vec<f32> = unit.iter().map(|u| -u).collect();
        let times_a: Vec<f32> = unit.iter().zip(&a).map(|(u, a)| u * a).collect();
        let mut out = vec![0f32; x.len()];
        let rows = WkvRows {
            r: &r,
            w: &w,
            k: &k,
            v: &v,
            a: &minus,
            b: &times_a,
        };
        wkv7(head_size, rows, state, &mut out);
        if let Some(norm) = &self.group_norm {
            norm_heads(&mut out, norm, head_size);
        }
        // What the token itself adds, beside the state.
        let kr: Vec<f32> = k.iter().zip(&r).map(|(k, r)| k * r).collect();
        let seen = by_channel(&kr, &self.r_k);
        let heads = out
            .chunks_exact_mut(head_size)
            .zip(v.chunks_exact(head_size));
        for ((out, v), seen) in heads.zip(seen.chunks_exact(head_size)) {
            let sum = vec_sum(seen);
            for (o, v) in out.iter_mut().zip(v) {
                let own = v * sum;
                *o += own;
            }
        }
        if let Some(gate) = gate {
            out.iter_mut().zip(gate).for_each(|(o, g)| *o *= g);
        }
        mul_mat(&self.output, &out, n)
    }
}
