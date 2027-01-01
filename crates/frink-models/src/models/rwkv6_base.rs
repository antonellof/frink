//! The time mix of RWKV-6 (`src/models/rwkv6-base.cpp:38-175` at the pin,
//! `447c7e64`), which `rwkv6` and `rwkv6qwen2` both run.
//!
//! A token's row is mixed with the one before it five times, into what makes
//! the decay, the key, the value, the receptance and the gate, and how much of
//! each comes from a low-rank term of the token itself beside a fixed weight.
//! The recurrence over a matrix a head is `frink_core::ggml_f32::wkv6`.

use std::sync::Arc;

use frink_core::ggml_f32::{silu_row, wkv6, Wkv6Rows};
use frink_core::tensor::Tensor;
use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::TensorSource;

use super::rwkv::{count, RwkvHparams};
use super::rwkv6::RWKV6_ARCH;
use super::rwkv7_base::{add_bias, mixed, norm_heads, LowRank};
use crate::gdn::sigmoid;
use crate::loader::required::refuse;
use crate::loader::LoadError;
use crate::models::deepseek4::graph::mul_mat;
use crate::models::deepseek4::load::Reader;

/// The mixes, in the order the two tensors hold them.
const MIXES: [char; 5] = ['w', 'k', 'v', 'r', 'g'];

/// What the time mix reads of the header (`rwkv6.cpp:6-7`).
#[derive(Debug, Clone, PartialEq)]
pub struct Ranks {
    /// Of a mix's low-rank term.
    pub mix: usize,
    pub decay: usize,
    /// Heads of keys and values, each read by as many heads in a row.
    pub n_head_kv: usize,
}

impl Ranks {
    pub(super) fn read(
        file: &impl TensorSource,
        arch: &'static str,
        n_head: usize,
    ) -> Result<Self, LoadError> {
        // The key absent, llama.cpp takes the heads'; 0 is one a head.
        let heads = |key: &str| {
            let key = format!("{arch}.attention.{key}");
            match (file.metadata(&key), file.metadata_u64(&key)) {
                (Some(_), None) => Err(refuse(arch, format!("`{key}` is not one number"))),
                (_, v) => Ok(v),
            }
        };
        let n_head_kv = match heads("head_count_kv")?.or(heads("head_count")?) {
            None | Some(0) => n_head,
            Some(v) => v as usize,
        };
        if n_head_kv != n_head && (arch == RWKV6_ARCH || !n_head.is_multiple_of(n_head_kv)) {
            return Err(refuse(
                arch,
                format!("{n_head_kv} heads of keys and values for {n_head} heads"),
            ));
        }
        Ok(Self {
            mix: count(file, arch, "time_mix_extra_dim")?,
            decay: count(file, arch, "time_decay_extra_dim")?,
            n_head_kv,
        })
    }
}

/// A projection and, in some `rwkv6qwen2` files, its bias.
pub struct Linear {
    pub(super) weight: WeightMatrix,
    pub(super) bias: Option<Arc<[f32]>>,
}

impl Linear {
    fn apply(&self, x: &[f32], n: usize) -> Vec<f32> {
        let mut out = mul_mat(&self.weight, x, n);
        if let Some(bias) = &self.bias {
            add_bias(&mut out, bias);
        }
        out
    }
}

/// Which recurrence, and what goes with it.
pub enum Recurrence {
    /// `rwkv6`: `time_mix_first`, `time_mix_ln`'s weight and bias over each
    /// head, and a SiLU gate.
    Wkv6 {
        first: Arc<[f32]>,
        group_norm: [Arc<[f32]>; 2],
    },
    /// `rwkv6qwen2`: the gated linear attention, keys scaled by what the decay
    /// takes, and a sigmoid gate.
    GatedLinear,
}

/// One layer's time mix.
pub struct TimeMix {
    /// `time_mix_lerp_x`, for the low-rank terms.
    pub(super) lerp_x: Arc<[f32]>,
    /// `time_mix_w1`, the five terms' first halves in one matrix.
    pub(super) mix_down: WeightMatrix,
    /// `time_mix_w2`, a matrix a term.
    pub(super) mix_up: [WeightMatrix; 5],
    /// The fixed weights, a row a mix.
    pub(super) lerp: Arc<[f32]>,
    pub(super) decay: LowRank,
    pub(super) key: Linear,
    pub(super) value: Linear,
    pub(super) receptance: Linear,
    pub(super) gate: WeightMatrix,
    pub(super) output: WeightMatrix,
    pub(super) recurrence: Recurrence,
    /// How many heads in a row read one of keys and values.
    pub(super) kv_repeat: usize,
}

impl TimeMix {
    pub(super) fn load(
        r: &Reader<'_>,
        il: usize,
        hp: &RwkvHparams,
        ranks: &Ranks,
    ) -> Result<Self, LoadError> {
        let (d, s) = (hp.n_embd, hp.head_size);
        let plain = hp.arch == RWKV6_ARCH;
        let kv = ranks.n_head_kv * s;
        let fused = "time_mix_lerp_fused";
        let lerp = match plain && !r.has(fused) {
            // A file from before the converter fused them.
            true => MIXES
                .iter()
                .map(|m| r.vec(&format!("time_mix_lerp_{m}"), &[d]))
                .collect::<Result<Vec<_>, _>>()?
                .concat(),
            false => r.vec(fused, &[d, 1, 1, 5])?,
        };
        // llama.cpp would run its other recurrence, and that reads a norm this
        // architecture's loader does not load (rwkv6-base.cpp:52, :165).
        if !plain && r.has("time_mix_first") {
            return Err(refuse(
                hp.arch,
                format!("`blk.{il}.time_mix_first.weight` is `rwkv6`'s, and its graph has no norm"),
            ));
        }
        let linear = |name: &str, out: usize| -> Result<Linear, LoadError> {
            let bias = format!("{name}.bias");
            Ok(Linear {
                weight: r.mat(name, &[d, out])?,
                bias: match !plain && r.has_named(&bias) {
                    true => Some(r.named(&bias, &[out])?.into()),
                    false => None,
                },
            })
        };
        // One matrix a term of a tensor that llama-quantize leaves F32.
        let up = r.f32s("time_mix_w2", &[ranks.mix, d, 5])?;
        let mut up = up.chunks_exact(ranks.mix * d);
        let mix_up = std::array::from_fn(|_| {
            let term = up.next().expect("its shape was checked").to_vec();
            WeightMatrix::F32(Tensor::new(term, vec![d, ranks.mix]))
        });
        Ok(Self {
            lerp_x: r.vec("time_mix_lerp_x", &[d])?.into(),
            mix_down: r.mat("time_mix_w1", &[d, ranks.mix * 5])?,
            mix_up,
            lerp: lerp.into(),
            decay: LowRank {
                down: r.mat("time_mix_decay_w1", &[d, ranks.decay])?,
                up: r.mat("time_mix_decay_w2", &[ranks.decay, d])?,
                bias: Some(r.vec("time_mix_decay", &[d])?.into()),
            },
            key: linear("time_mix_key", kv)?,
            value: linear("time_mix_value", kv)?,
            receptance: linear("time_mix_receptance", d)?,
            gate: r.mat("time_mix_gate", &[d, d])?,
            output: r.mat("time_mix_output", &[d, d])?,
            recurrence: match plain {
                true => Recurrence::Wkv6 {
                    first: r.vec("time_mix_first", &[s, d / s])?.into(),
                    group_norm: [
                        r.vec("time_mix_ln", &[d])?.into(),
                        r.named("time_mix_ln.bias", &[d])?.into(),
                    ],
                },
                false => Recurrence::GatedLinear,
            },
            kv_repeat: d / kv,
        })
    }

    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        let mut all = vec![
            (&self.mix_down, "time_mix_lora_down"),
            (&self.decay.down, "time_mix_lora_down"),
            (&self.decay.up, "time_mix_lora_up"),
            (&self.key.weight, "time_mix_key"),
            (&self.value.weight, "time_mix_value"),
            (&self.receptance.weight, "time_mix_receptance"),
            (&self.gate, "time_mix_gate"),
            (&self.output, "time_mix_output"),
        ];
        all.extend(self.mix_up.iter().map(|m| (m, "time_mix_lora_up")));
        all
    }

    /// The rows `x` mixed with the ones `before` them, once for each of
    /// [`MIXES`]: `(term + lerp) * (before - x) + x`.
    fn mixes(&self, x: &[f32], before: &[f32], n: usize) -> [Vec<f32>; 5] {
        let d = self.lerp_x.len();
        let mut terms = mul_mat(&self.mix_down, &mixed(x, before, &self.lerp_x), n);
        terms.iter_mut().for_each(|t| *t = t.tanh());
        let rank = terms.len() / (5 * n.max(1));
        std::array::from_fn(|i| {
            let lerp = &self.lerp[i * d..(i + 1) * d];
            let mut out = Vec::with_capacity(x.len());
            let rows = x.chunks_exact(d).zip(before.chunks_exact(d));
            for ((x, before), terms) in rows.zip(terms.chunks_exact(5 * rank)) {
                // A token at a time, as ggml broadcasts this product.
                let term = mul_mat(&self.mix_up[i], &terms[i * rank..(i + 1) * rank], 1);
                let each = x.iter().zip(before).zip(term.iter().zip(lerp));
                out.extend(each.map(|((x, before), (term, lerp))| {
                    let moved = (term + lerp) * (before - x);
                    moved + x
                }));
            }
            out
        })
    }

    /// The rows `x` of consecutive tokens, `before` the row ahead of each,
    /// over the sequence's `state`.
    pub fn forward(
        &self,
        x: &[f32],
        before: &[f32],
        state: &mut [f32],
        head_size: usize,
    ) -> Vec<f32> {
        let d = self.lerp_x.len();
        let n = x.len() / d;
        let [xw, xk, xv, xr, xg] = self.mixes(x, before, n);

        let r = self.receptance.apply(&xr, n);
        let by_head = |x: Vec<f32>| match self.kv_repeat {
            1 => x,
            times => x
                .chunks_exact(head_size)
                .flat_map(|head| head.repeat(times))
                .collect(),
        };
        let mut k = by_head(self.key.apply(&xk, n));
        let v = by_head(self.value.apply(&xv, n));
        let mut gate = mul_mat(&self.gate, &xg, n);
        let mut w = self.decay.apply(&xw, n, f32::tanh);
        w.iter_mut().for_each(|w| *w = (-w.exp()).exp());

        let first = match &self.recurrence {
            Recurrence::Wkv6 { first, .. } => {
                for gate in gate.chunks_exact_mut(d) {
                    gate.copy_from_slice(&silu_row(gate));
                }
                Some(&first[..])
            }
            Recurrence::GatedLinear => {
                gate.iter_mut().for_each(|g| *g = sigmoid(*g));
                for (k, w) in k.iter_mut().zip(&w) {
                    let less = *k * w;
                    *k -= less;
                }
                None
            }
        };
        let mut out = vec![0f32; x.len()];
        let rows = Wkv6Rows {
            k: &k,
            v: &v,
            r: &r,
            w: &w,
            first,
        };
        wkv6(head_size, rows, state, &mut out);
        if let Recurrence::Wkv6 { group_norm, .. } = &self.recurrence {
            norm_heads(&mut out, group_norm, head_size);
        }
        out.iter_mut().zip(gate).for_each(|(o, g)| *o *= g);
        mul_mat(&self.output, &out, n)
    }
}
