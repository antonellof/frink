//! The tensors of one layer's attention and indexer: the same names and
//! shapes in every graph that has them.

use frink_core::kv_q8::rotation_block;
use frink_gguf::ShardedGguf;

use super::attn::{LatentAttn, LatentShape};
use super::index::{hadamard, BlockPool, Indexer};
use super::HeadRope;
use crate::loader::required::check_shape;
use crate::loader::{split_expert_tensor, LoadError};
use crate::models::deepseek4::load::Reader;

/// The tensors of an indexer, by the names a layer without one may carry
/// them under too.
const INDEXER_TENSORS: [&str; 7] = [
    "indexer.k_norm.weight",
    "indexer.k_norm.bias",
    "indexer.proj.weight",
    "indexer.attn_k.weight",
    "indexer.attn_q_b.weight",
    "indexer_compressor_gate.weight",
    "indexer_compressor_ape.weight",
];

/// The widths a header gives a layer's attention.
#[derive(Debug, Clone)]
pub struct AttnDims {
    pub n_embd: usize,
    pub q_lora: usize,
    /// `attention.kv_lora_rank`: the latent.
    pub kv_lora: usize,
    /// `attention.key_length_mla`: a query head, the rotated channels
    /// among them.
    pub k_head: usize,
    /// `attention.value_length_mla`.
    pub v_head: usize,
    /// Whether there is an `attn_k_norm` and an `attn_gate`.
    pub normed_and_gated: bool,
    pub shape: LatentShape,
}

/// What a header says of an indexer.
#[derive(Debug, Clone)]
pub struct IndexDims {
    pub heads: usize,
    pub head_dim: usize,
    /// The keys a token keeps.
    pub kept: usize,
    pub k_norm_eps: f32,
    pub rope: Option<HeadRope>,
    /// Whether keys are cached under a Hadamard rotation (`lid_k_hdmd`).
    pub rotated: bool,
    /// The positions a key stands for, where it is pooled.
    pub block: Option<usize>,
}

impl IndexDims {
    /// Why llama.cpp has no graph for an indexer head this wide: it
    /// multiplies a head by a rotation as wide as the largest power of two
    /// from 64 on that divides it, which has to be the head.
    pub fn unrotatable(&self) -> Option<String> {
        (self.rotated && rotation_block(self.head_dim) != self.head_dim).then(|| {
            format!(
                "`attention.indexer.key_length` = {} is not a power of two from 64 on: \
                 llama.cpp's rotation of the index keys has no such width \
                 (llama-kv-cache.cpp:411-430)",
                self.head_dim
            )
        })
    }
}

/// Block `il`'s attention, with an indexer of its own as `index` says.
pub fn load_attn(
    file: &ShardedGguf,
    il: usize,
    dims: &AttnDims,
    index: Option<&IndexDims>,
) -> Result<LatentAttn, LoadError> {
    let r = Reader::block(file, il);
    let AttnDims {
        n_embd: d,
        q_lora,
        kv_lora,
        k_head,
        v_head,
        normed_and_gated,
        ref shape,
    } = *dims;
    let nh = shape.n_head;
    let n_rot = shape.rope.as_ref().map_or(0, |r| r.n_rot);
    let by_head = |name: &str, dims: [usize; 3]| {
        let name = format!("blk.{il}.{name}.weight");
        check_shape(file, &name, &dims)?;
        split_expert_tensor(file, &name, nh)
    };
    if index.is_none() {
        // The converter may leave a shared layer's in.
        for name in INDEXER_TENSORS.map(|t| format!("blk.{il}.{t}")) {
            if file.find_tensor(&name).is_some() {
                file.note_consumed(&name);
            }
        }
    }
    Ok(LatentAttn {
        shape: shape.clone(),
        q_a: r.mat("attn_q_a", &[d, q_lora])?,
        q_a_norm: r.vec("attn_q_a_norm", &[q_lora])?.into(),
        q_b: r.mat("attn_q_b", &[q_lora, nh * k_head])?,
        kv_a: r.mat("attn_kv_a_mqa", &[d, kv_lora + n_rot])?,
        kv_a_norm: r.vec("attn_kv_a_norm", &[kv_lora])?.into(),
        k_b: by_head("attn_k_b", [k_head - n_rot, kv_lora, nh])?,
        v_b: by_head("attn_v_b", [kv_lora, v_head, nh])?,
        wo: r.mat("attn_output", &[nh * v_head, d])?,
        rope_norm: normed_and_gated
            .then(|| r.vec("attn_k_norm", &[n_rot]))
            .transpose()?
            .map(Into::into),
        gate: normed_and_gated
            .then(|| r.mat("attn_gate", &[d, nh]))
            .transpose()?,
        indexer: index.map(|ix| load_indexer(&r, dims, ix)).transpose()?,
    })
}

fn load_indexer(r: &Reader<'_>, of: &AttnDims, ix: &IndexDims) -> Result<Indexer, LoadError> {
    let (d, dim) = (of.n_embd, ix.head_dim);
    let pool = |block| -> Result<BlockPool, LoadError> {
        Ok(BlockPool {
            block,
            gate: r.mat("indexer_compressor_gate", &[d, dim])?,
            ape: r.vec("indexer_compressor_ape", &[dim, block])?.into(),
        })
    };
    Ok(Indexer {
        heads: ix.heads,
        kept: ix.kept,
        q_b: r.mat("indexer.attn_q_b", &[of.q_lora, ix.heads * dim])?,
        k: r.mat("indexer.attn_k", &[d, dim])?,
        k_norm: r.vec("indexer.k_norm", &[dim])?.into(),
        k_norm_bias: r.named("indexer.k_norm.bias", &[dim])?.into(),
        k_norm_eps: ix.k_norm_eps,
        proj: r.mat("indexer.proj", &[d, ix.heads])?,
        rope: ix.rope.clone(),
        rotation: ix.rotated.then(|| hadamard(dim)),
        pool: ix.block.map(pool).transpose()?,
    })
}
