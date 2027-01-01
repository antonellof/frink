//! The tensors of one layer's attention and indexer: the same names and
//! shapes in every graph that has them. [`load_grouped`] is the grouped-query
//! attention's.

use frink_core::kv_q8::rotation_block;
use frink_gguf::ShardedGguf;

use super::attn::{LatentAttn, LatentShape, QueryLatent, RowMaker};
use super::gain::HeadGain;
use super::grouped::{BlockIndexer, BlockRule, GroupedAttn, GroupedShape};
use super::index::{hadamard, BlockPool, Indexer, Projected};
use super::HeadRope;
use crate::loader::required::check_shape;
use crate::loader::{split_expert_tensor, LoadError};
use crate::models::deepseek4::load::Reader;

/// The tensors of an indexer, by the names a layer without one may carry
/// them under too.
pub(crate) const INDEXER_TENSORS: [&str; 9] = [
    "indexer.k_norm.weight",
    "indexer.k_norm.bias",
    "indexer.proj.weight",
    "indexer.attn_k.weight",
    "indexer.attn_q_b.weight",
    "indexer_compressor_gate.weight",
    "indexer_compressor_ape.weight",
    "indexer_compressor_value.weight",
    "indexer_compressor_norm.weight",
];

/// What an `attn_gate` has a value for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum GateWidth {
    Head,
    /// Every channel of a head's answer.
    Channel,
}

/// The widths a header gives a layer's attention.
#[derive(Debug, Clone)]
pub struct AttnDims {
    pub n_embd: usize,
    /// `attention.q_lora_rank`; `None` makes the queries of the layer's
    /// input, by `attn_q`.
    pub q_lora: Option<usize>,
    /// `attention.kv_lora_rank`: the latent.
    pub kv_lora: usize,
    /// `attention.key_length_mla`: a query head, the channels that are
    /// rotated or left as they are among them.
    pub k_head: usize,
    /// `attention.value_length_mla`.
    pub v_head: usize,
    /// Whether there is an `attn_k_norm`, on the rotated channels of a row.
    pub tail_normed: bool,
    /// The `attn_gate`, where there is one.
    pub gate: Option<GateWidth>,
    /// Whether there is an `attn_ssmax`, and on a layer with an indexer an
    /// `indexer.ssmax` and an `indexer.q_norm`.
    pub ssmax: bool,
    /// Whether there are `attn_sinks`.
    pub sinks: bool,
    pub shape: LatentShape,
}

/// What a header says of an indexer.
#[derive(Debug, Clone)]
pub struct IndexDims {
    pub heads: usize,
    pub head_dim: usize,
    /// The keys a token keeps of those it scores.
    pub kept: usize,
    pub k_norm_eps: f32,
    /// Whether `indexer.k_norm` has a bias, and is then a LayerNorm.
    pub k_norm_bias: bool,
    pub rope: Option<HeadRope>,
    /// The first channel that `rope` turns.
    pub rope_from: usize,
    /// Whether keys are cached under a Hadamard rotation (`lid_k_hdmd`).
    pub rotated: bool,
    /// Where a key stands for a block of positions.
    pub pool: Option<PoolDims>,
}

/// What a header says of the blocks a key stands for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PoolDims {
    /// `attention.indexer.kpool`.
    pub block: usize,
    /// See [`Projected`].
    pub projected: bool,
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

/// What a header says of a model whose layers are [`GroupedAttn`].
#[derive(Debug, Clone)]
pub struct GroupedDims {
    pub shape: GroupedShape,
    pub rule: BlockRule,
    /// `attention.indexer.key_length`.
    pub index_dim: usize,
}

/// A layer of grouped-query attention, with an indexer where `indexed` says.
pub(super) fn load_grouped(
    r: &Reader<'_>,
    n_embd: usize,
    of: &GroupedDims,
    indexed: bool,
) -> Result<GroupedAttn, LoadError> {
    let GroupedShape {
        n_head,
        n_head_kv,
        head_dim,
        ..
    } = of.shape;
    let (heads, kv, dim) = (n_head * head_dim, n_head_kv * head_dim, of.index_dim);
    let indexer = || -> Result<_, LoadError> {
        Ok(BlockIndexer {
            rule: of.rule,
            q: r.mat("indexer.q_proj", &[n_embd, n_head_kv * dim])?,
            k: r.mat("indexer.k_proj", &[n_embd, dim])?,
            q_norm: r.vec("indexer.q_norm", &[dim])?.into(),
            k_norm: r.vec("indexer.k_norm", &[dim])?.into(),
        })
    };
    Ok(GroupedAttn {
        shape: of.shape.clone(),
        q: r.mat("attn_q", &[n_embd, heads])?,
        k: r.mat("attn_k", &[n_embd, kv])?,
        v: r.mat("attn_v", &[n_embd, kv])?,
        wo: r.mat("attn_output", &[heads, n_embd])?,
        q_norm: r.vec("attn_q_norm", &[head_dim])?.into(),
        k_norm: r.vec("attn_k_norm", &[head_dim])?.into(),
        indexer: indexed.then(indexer).transpose()?,
    })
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
        tail_normed,
        gate,
        ssmax,
        sinks,
        ref shape,
    } = *dims;
    let nh = shape.n_head;
    let tail = shape.tail();
    let by_head = |name: &str, dims: [usize; 3]| {
        let name = format!("blk.{il}.{name}.weight");
        check_shape(file, &name, &dims)?;
        split_expert_tensor(file, &name, nh)
    };
    let query_latent = |q_lora| -> Result<_, LoadError> {
        Ok(QueryLatent {
            a: r.mat("attn_q_a", &[d, q_lora])?,
            norm: r.vec("attn_q_a_norm", &[q_lora])?.into(),
        })
    };
    let rows = || -> Result<_, LoadError> {
        Ok(RowMaker {
            kv_a: r.mat("attn_kv_a_mqa", &[d, kv_lora + tail])?,
            kv_a_norm: r.vec("attn_kv_a_norm", &[kv_lora])?.into(),
            rope_norm: tail_normed
                .then(|| r.vec("attn_k_norm", &[tail]))
                .transpose()?
                .map(Into::into),
        })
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
        q_a: q_lora.map(query_latent).transpose()?,
        q: match q_lora {
            Some(q_lora) => r.mat("attn_q_b", &[q_lora, nh * k_head])?,
            None => r.mat("attn_q", &[d, nh * k_head])?,
        },
        gain: ssmax.then(|| head_gain(&r, "attn_ssmax", nh)).transpose()?,
        rows: shape.rows_from.is_none().then(rows).transpose()?,
        k_b: by_head("attn_k_b", [k_head - tail, kv_lora, nh])?,
        v_b: by_head("attn_v_b", [kv_lora, v_head, nh])?,
        wo: r.mat("attn_output", &[nh * v_head, d])?,
        gate: match gate {
            None => None,
            Some(GateWidth::Head) => Some(r.mat("attn_gate", &[d, nh])?),
            Some(GateWidth::Channel) => Some(r.mat("attn_gate", &[d, nh * v_head])?),
        },
        sinks: sinks
            .then(|| r.vec("attn_sinks", &[nh]))
            .transpose()?
            .map(Into::into),
        indexer: index.map(|ix| load_indexer(&r, dims, ix)).transpose()?,
    })
}

/// `name`'s weight and bias, a value a head.
fn head_gain(r: &Reader<'_>, name: &str, heads: usize) -> Result<HeadGain, LoadError> {
    Ok(HeadGain {
        s: r.vec(name, &[heads])?.into(),
        b: r.named(&format!("{name}.bias"), &[heads])?.into(),
    })
}

fn load_indexer(r: &Reader<'_>, of: &AttnDims, ix: &IndexDims) -> Result<Indexer, LoadError> {
    let (d, dim) = (of.n_embd, ix.head_dim);
    let projected = || -> Result<_, LoadError> {
        Ok(Projected {
            value: r.mat("indexer_compressor_value", &[dim, dim])?,
            norm: r.vec("indexer_compressor_norm", &[dim])?.into(),
        })
    };
    let pool = |of: PoolDims| -> Result<BlockPool, LoadError> {
        let gate_of = if of.projected { dim } else { d };
        Ok(BlockPool {
            block: of.block,
            gate: r.mat("indexer_compressor_gate", &[gate_of, dim])?,
            ape: r.vec("indexer_compressor_ape", &[dim, of.block])?.into(),
            projected: of.projected.then(projected).transpose()?,
        })
    };
    let k_norm_bias = || r.named("indexer.k_norm.bias", &[dim]);
    let q_norm = || -> Result<_, LoadError> {
        let weight = r.vec("indexer.q_norm", &[d])?.into();
        Ok((weight, r.named("indexer.q_norm.bias", &[d])?.into()))
    };
    Ok(Indexer {
        heads: ix.heads,
        kept: ix.kept,
        q_b: r.mat(
            "indexer.attn_q_b",
            &[of.q_lora.unwrap_or(d), ix.heads * dim],
        )?,
        q_norm: of.ssmax.then(q_norm).transpose()?,
        gain: of
            .ssmax
            .then(|| head_gain(r, "indexer.ssmax", ix.heads))
            .transpose()?,
        k: r.mat("indexer.attn_k", &[d, dim])?,
        k_norm: r.vec("indexer.k_norm", &[dim])?.into(),
        k_norm_bias: ix
            .k_norm_bias
            .then(k_norm_bias)
            .transpose()?
            .map(Into::into),
        k_norm_eps: ix.k_norm_eps,
        proj: r.mat("indexer.proj", &[d, ix.heads])?,
        rope: ix.rope.clone(),
        rope_from: ix.rope_from,
        rotation: ix.rotated.then(|| hadamard(dim)),
        pool: ix.pool.map(pool).transpose()?,
    })
}
