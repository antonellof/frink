//! A layer's token mixer: attention without positions, whose fused
//! projection has a low-rank term with a gate a pass (`metis16.cpp:302-314`),
//! or Mamba-2 ([`Mamba2`]).

use frink_core::attention::AttnGraph;
use frink_core::kv_store::KvDtype;
use frink_core::recurrent_state::RecurrentState;
use frink_core::weight_matrix::WeightMatrix;

use crate::host_attention::{attend, Heads, Rows};
use crate::mamba2::Mamba2;
use crate::models::deepseek4::graph::mul_mat;

pub enum Mixer {
    Attention(Box<Attention>),
    /// With the epsilon of its group norm.
    Mamba2(Box<Mamba2>, f32),
}

/// One layer's attention.
pub struct Attention {
    pub(super) heads: Heads,
    /// `attn_qkv`, the rows of Q, then K's, then V's.
    pub qkv: WeightMatrix,
    pub lora_down: WeightMatrix,
    pub lora_up: WeightMatrix,
    /// `attn_pass_gate`, one a pass.
    pub gates: Vec<f32>,
    pub out: WeightMatrix,
}

/// What one layer of one pass keeps of a sequence.
pub enum LayerCache {
    Attention(AttnRows),
    Mamba2(RecurrentState),
}

/// An attention layer's K and V rows.
pub struct AttnRows(Rows);

impl Mixer {
    pub fn matrices(&self) -> Vec<(&WeightMatrix, &'static str)> {
        match self {
            Self::Attention(a) => vec![
                (&a.qkv, "attn_qkv"),
                (&a.lora_down, "attn_pass_lora_down"),
                (&a.lora_up, "attn_pass_lora_up"),
                (&a.out, "attn_output"),
            ],
            Self::Mamba2(m, _) => vec![(&m.in_proj, "ssm_in"), (&m.out_proj, "ssm_out")],
        }
    }

    /// A fresh sequence's.
    pub fn new_cache(&self, dtype: KvDtype) -> LayerCache {
        match self {
            Self::Attention(_) => LayerCache::Attention(AttnRows(Rows::new(dtype))),
            Self::Mamba2(m, _) => LayerCache::Mamba2(m.zero_state()),
        }
    }

    /// `n` tokens from position `start` on in pass `pass`, `x` their normed
    /// rows.
    pub fn forward(
        &self,
        cache: &mut LayerCache,
        x: &[f32],
        n: usize,
        pass: usize,
        start: usize,
        graph: AttnGraph,
    ) -> Vec<f32> {
        match (self, cache) {
            (Self::Attention(a), LayerCache::Attention(c)) => {
                a.forward(&mut c.0, x, n, a.gates[pass], start, graph)
            }
            (Self::Mamba2(m, eps), LayerCache::Mamba2(s)) => m.forward_rows(x, n, s, *eps),
            _ => unreachable!("new_cache builds each layer's own kind"),
        }
    }
}

impl Attention {
    fn forward(
        &self,
        rows: &mut Rows,
        x: &[f32],
        n: usize,
        gate: f32,
        start: usize,
        graph: AttnGraph,
    ) -> Vec<f32> {
        let mut qkv = mul_mat(&self.qkv, x, n);
        let low = mul_mat(&self.lora_up, &mul_mat(&self.lora_down, x, n), n);
        qkv.iter_mut().zip(&low).for_each(|(a, b)| *a += b * gate);
        let (q_len, kv_len) = (
            self.heads.n_head * self.heads.head_dim,
            self.heads.n_kv * self.heads.head_dim,
        );
        let mut q = Vec::with_capacity(n * q_len);
        for row in qkv.chunks_exact(q_len + 2 * kv_len) {
            let (own, kv) = row.split_at(q_len);
            q.extend_from_slice(own);
            rows.k.extend_from_f32(&kv[..kv_len]);
            rows.v.extend_from_f32(&kv[kv_len..]);
        }
        mul_mat(&self.out, &attend(self.heads, rows, &q, start, graph), n)
    }
}
