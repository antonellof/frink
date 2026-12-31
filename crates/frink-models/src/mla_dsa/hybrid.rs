//! The header of a model whose layers are Kimi's delta attention where
//! `attention.head_count_kv` is 0 and latent attention where it is 1
//! (`kimi-linear.cpp`, `kimi-k3.cpp`, `kimi-k31.cpp`, `bailingmoe3.cpp`,
//! `raon1-mini.cpp`).

use frink_gguf::TensorSource;

use super::header::{Family, Layers, Trunk};
use super::mixer::DeltaLayers;
use crate::delta_attn::{KdaGates, KdaHparams};
use crate::layer_shapes::read_u64_trunk_layers;
use crate::loader::LoadError;
use crate::mtp_blocks::trunk_layers;

/// A tensor of a layer that is refused, and why.
pub type Other = (&'static str, &'static str);

pub const JOINT_QKV: Other = (
    "attn_qkv",
    "a delta attention layer's Q, K and V in one tensor; only separate `attn_q`, `attn_k` and \
     `attn_v` are served",
);

pub const JOINT_KV_B: Other = (
    "attn_kv_b",
    "the layout of files older than the cache of latents, in which `attn_k_b` and `attn_v_b` \
     are one tensor",
);

pub fn refuse_tensors(
    f: &Family,
    file: &impl TensorSource,
    n_layer: usize,
    others: &[Other],
) -> Result<(), LoadError> {
    for (il, (name, why)) in (0..n_layer).flat_map(|il| others.iter().map(move |o| (il, o))) {
        let name = format!("blk.{il}.{name}.weight");
        if file.find_tensor(&name).is_some() {
            return Err(f.no(format!("`{name}`: {why}")));
        }
    }
    Ok(())
}

/// Which layers are delta attention.
fn delta_at(f: &Family, file: &impl TensorSource) -> Result<Vec<bool>, LoadError> {
    let n_all = f.count(file, "block_count")?;
    let name = f.key("attention.head_count_kv");
    let kv = read_u64_trunk_layers(file, &name, &trunk_layers(file, f.arch, n_all)?)?
        .ok_or_else(|| LoadError::MissingHparam(name.clone()))?;
    if let Some(n) = kv.iter().find(|&&n| n > 1) {
        return Err(f.no(format!(
            "`{name}` holds {n}: a layer is delta attention (0) or caches one row a position (1)"
        )));
    }
    if !(kv.contains(&0) && kv.contains(&1)) {
        return Err(f.no(format!(
            "`{name}` gives every layer the same kind: llama.cpp aborts on it, building the \
             inputs of a history that no layer has"
        )));
    }
    Ok(kv.iter().map(|&n| n == 0).collect())
}

/// The layers of `trunk`, with `ssm_a` of the shape `a_dims`. `own` changes
/// what an architecture has of the delta attention that Kimi Linear has not.
pub fn layers(
    f: Family,
    file: &impl TensorSource,
    trunk: &Trunk,
    a_dims: Vec<usize>,
    own: impl FnOnce(KdaHparams) -> KdaHparams,
) -> Result<Layers, LoadError> {
    let shape = &trunk.attn.shape;
    let row = trunk.attn.kv_lora + shape.tail();
    let cached = f.count(file, "attention.key_length")?;
    if cached != row {
        return Err(f.no(format!(
            "`attention.key_length` = {cached} is not {row}, `attention.kv_lora_rank` and \
             `rope.dimension_count` together, the width of a cached row"
        )));
    }
    let hp = own(KdaHparams {
        d_conv: f.count(file, "ssm.conv_kernel")?,
        head_dim: f.count(file, "kda.head_dim")?,
        gate_lower_bound: None,
        rms_eps: shape.rms_eps,
        // Of `f_norm_rms_eps` too (`kimi-linear.cpp:345`).
        l2_eps: shape.rms_eps,
        l2_floor: false,
        gates: KdaGates::LowRank,
        decay_rank: f.count(file, "kda.head_dim")?,
        rate_inside: false,
        writes_apart: false,
    });
    if hp.d_conv < 2 {
        return Err(f.no("`ssm.conv_kernel` = 1 leaves the convolution no history"));
    }
    Ok(Layers {
        delta: Some(DeltaLayers {
            hp,
            a_dims,
            at: delta_at(&f, file)?,
        }),
        ..Layers::alike(f, trunk, vec![false; trunk.n_layer])?
    })
}
