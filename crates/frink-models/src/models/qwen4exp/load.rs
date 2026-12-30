//! `load_arch_hparams` and `load_arch_tensors` of `qwen4exp.cpp`
//! (`:47-477`). Every header upstream throws on is refused here by name,
//! before a size in the file sizes an allocation.

use std::sync::Arc;

use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::HostScope;
use frink_gguf::{GgmlType, GgufValue, ShardedGguf, TensorSource};
use frink_moe::ExpertWeights;

use super::attend::Attention;
use super::ffn::{Ffn, Routed};
use super::hc::{Head, Inject, Reduce, Site};
use super::index::Indexer;
use super::ple::{Hash, Ple};
use super::{
    LayerKind, Mixer, Pair, Qwen4expEngine, Qwen4expHparams, Qwen4expLayer, Qwen4expWeights, Rope,
    QWEN4EXP_ARCH,
};
use crate::decoder::MoeWeights;
use crate::gdn::{recurrent_layers, Gdn, GdnHparams};
use crate::layer_shapes::read_u64_per_layer;
use crate::loader::required::{check_shape, opt_integers, refuse, req_f32, req_u64};
use crate::loader::rope_scaling::{declared_factor, scaling_type};
use crate::loader::routed_experts::{GateAhead, RoutedExperts};
use crate::loader::{load_f32_vec, LoadError};
use crate::models::deepseek4::load::Reader;
use crate::mtp_blocks::{note_mtp_blocks_skipped, trunk_layers, TrunkLayers};
use crate::norm::NormOp;
use crate::routing_counts::RoutingCounts;
use crate::row_table::RowTable;
use crate::shared_gate::{SharedExpertGate, SharedGateForm};

/// `LLAMA_MAX_PLE_NGRAM` and `LLAMA_MAX_PLE_HEADS`.
const MAX_NGRAM: usize = 8;
const MAX_HASH_HEADS: usize = 64;

fn no(why: impl Into<String>) -> LoadError {
    refuse(QWEN4EXP_ARCH, why)
}

fn key(suffix: &str) -> String {
    format!("{QWEN4EXP_ARCH}.{suffix}")
}

/// A required count upstream throws on at 0 (`qwen4exp_require_nonzero`).
fn count(file: &impl TensorSource, name: &str) -> Result<usize, LoadError> {
    match req_u64(file, &key(name))? {
        0 => Err(no(format!("`{name}` = 0 (qwen4exp.cpp:59-84)"))),
        v if v > i32::MAX as u64 => Err(no(format!("`{name}` = {v} is not a usable count"))),
        v => Ok(v as usize),
    }
}

/// An optional array of counts.
fn counts(file: &impl TensorSource, name: &str) -> Result<Option<Vec<u64>>, LoadError> {
    opt_integers(file, QWEN4EXP_ARCH, name, GgufValue::as_u64)
}

/// `hparams.n_layer()`.
fn trunk(file: &impl TensorSource) -> Result<TrunkLayers, LoadError> {
    let n_all = req_u64(file, &key("block_count"))? as usize;
    trunk_layers(file, QWEN4EXP_ARCH, n_all)
}

/// Which trunk layers are recurrent (`:187-196`).
fn recurrent(file: &impl TensorSource, trunk: &TrunkLayers) -> Result<Vec<bool>, LoadError> {
    let name = "attention.recurrent_layers";
    if let Some(v) = file.metadata(&key(name)) {
        // One value for every layer upstream, and then no layer attends or
        // every one does.
        if !matches!(v, GgufValue::Array(_)) {
            return Err(no(format!("`{name}` is {v:?}, not an array")));
        }
    }
    let mask = recurrent_layers(file, QWEN4EXP_ARCH, trunk.block_count, trunk.n_layers)?;
    Ok(mask
        .ok_or_else(|| no("no rule for its recurrent layers"))?
        .layers)
}

/// `attention.compress_ratios` (`:88-105`): the one block size, 0 when no
/// layer has one, and which layers are cut into blocks, the MTP block
/// among them.
fn blocks(
    file: &impl TensorSource,
    trunk: &TrunkLayers,
    top_k: usize,
) -> Result<(usize, Vec<bool>), LoadError> {
    let name = "attention.compress_ratios";
    let ratios = read_u64_per_layer(file, &key(name), trunk.block_count)?
        .unwrap_or_else(|| vec![0; trunk.block_count]);
    let mut set = ratios.iter().copied().filter(|&r| r != 0);
    let block = set.next().unwrap_or(0);
    if let Some(other) = set.find(|&r| r != block) {
        return Err(no(format!(
            "`{name}` holds {block} and {other}: the layers share one block size \
             (qwen4exp.cpp:96)"
        )));
    }
    if block == 1 || block != 0 && !(top_k as u64).is_multiple_of(block) {
        return Err(no(format!(
            "`{name}` = {block} must be above 1 and divide `attention.indexer.top_k` {top_k} \
             (qwen4exp.cpp:102)"
        )));
    }
    let cut = ratios.iter().map(|&r| r != 0).collect();
    Ok((block as usize, cut))
}

/// What the header says about the n-gram table's layer.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct PleHeader {
    pub layer: usize,
    pub hash: Hash,
    pub kernel: usize,
    /// `embedding_length_per_layer_input`: a table row.
    pub width: usize,
}

/// `ple.*` (`:112-184`), `None` when no layer reads the table.
pub(super) fn ple_header(
    file: &impl TensorSource,
    layers: &[LayerKind],
    n_embd: usize,
) -> Result<Option<PleHeader>, LoadError> {
    let listed = counts(file, "ple.layers")?.unwrap_or_default();
    let layer = match listed[..] {
        [] => return Ok(None),
        [il] => il as usize,
        _ => {
            return Err(no(format!(
                "`ple.layers` lists {} layers: one is supported (qwen4exp.cpp:122)",
                listed.len()
            )))
        }
    };
    if layers.get(layer) != Some(&LayerKind::Linear) {
        return Err(no(format!(
            "`ple.layers` names layer {layer}, which is not a linear-attention layer of the \
             trunk (qwen4exp.cpp:199-203)"
        )));
    }
    let n_gram = count(file, "ple.ngram_size")?;
    if !(2..=MAX_NGRAM).contains(&n_gram) {
        return Err(no(format!(
            "`ple.ngram_size` = {n_gram}, outside 2..={MAX_NGRAM} (qwen4exp.cpp:145)"
        )));
    }
    let heads_per_ngram = count(file, "ple.heads_per_ngram")?;
    let n_heads = (n_gram - 1) * heads_per_ngram;
    if n_heads > MAX_HASH_HEADS {
        return Err(no(format!(
            "`ple.heads_per_ngram` = {heads_per_ngram} makes {n_heads} heads, over \
             {MAX_HASH_HEADS} (qwen4exp.cpp:149)"
        )));
    }
    let kernel = count(file, "ple.conv_kernel")?;
    let eos = req_u64(file, &key("ple.eos_token_id"))? as usize;
    // 0 is upstream's "not said" (`qwen4exp.cpp:138`).
    let image = file.metadata_u64(&key("ple.image_token_id")).unwrap_or(0) as usize;
    let width = count(file, "embedding_length_per_layer_input")?;
    if width * n_heads != n_embd {
        return Err(no(format!(
            "`embedding_length_per_layer_input` {width} over {n_heads} heads is not the \
             {n_embd} values `ple_key` reads"
        )));
    }
    let first = |name: &str, n: usize| -> Result<Vec<u64>, LoadError> {
        let mut v = counts(file, name)?.ok_or_else(|| LoadError::MissingHparam(key(name)))?;
        if v.len() < n {
            return Err(no(format!(
                "`{name}` has {} entries for {n} (qwen4exp.cpp:41)",
                v.len()
            )));
        }
        v.truncate(n);
        Ok(v)
    };
    let multipliers = first("ple.layer_multipliers", n_gram)?;
    let offsets = first("ple.head_offsets", n_heads)?;
    let buckets = first("ple.head_vocab_sizes", n_heads)?;
    let max = i32::MAX as u64;
    for (h, (&o, &b)) in offsets.iter().zip(&buckets).enumerate() {
        if b == 0 || o > max || b > max || o + b > max {
            return Err(no(format!(
                "`ple.head_offsets` {o} and `ple.head_vocab_sizes` {b} of head {h} are not a \
                 range of rows (qwen4exp.cpp:167)"
            )));
        }
        let mut earlier = offsets.iter().zip(&buckets).take(h);
        if earlier.any(|(&o2, &b2)| o < o2 + b2 && o2 < o + b) {
            return Err(no(format!(
                "`ple.head_offsets`: the rows of head {h} overlap an earlier head's \
                 (qwen4exp.cpp:180)"
            )));
        }
    }
    // Each fits: checked against `i32::MAX`.
    let narrow = |v: Vec<u64>| v.into_iter().map(|v| v as u32).collect();
    Ok(Some(PleHeader {
        layer,
        hash: Hash {
            n_gram,
            heads_per_ngram,
            multipliers,
            buckets: narrow(buckets),
            offsets: narrow(offsets),
            eos,
            image: if image == 0 { eos } else { image },
        },
        kernel,
        width,
    }))
}

/// The heads of the full-attention layers and their rotation.
struct Heads {
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
    rope: Rope,
}

fn heads(
    file: &impl TensorSource,
    n_embd: usize,
    index_head_dim: usize,
) -> Result<Heads, LoadError> {
    let n_head = count(file, "attention.head_count")?;
    // An absent `head_count_kv` is `head_count`.
    let n_head_kv = match file.metadata(&key("attention.head_count_kv")) {
        None => n_head,
        Some(_) => count(file, "attention.head_count_kv")?,
    };
    if !n_head.is_multiple_of(n_head_kv) {
        return Err(no(format!(
            "`attention.head_count` {n_head} over `head_count_kv` {n_head_kv}"
        )));
    }
    let width_of = |s: &str| {
        file.metadata_u64(&key(s))
            .map_or(n_embd / n_head, |v| v as usize)
    };
    let head_dim = width_of("attention.key_length");
    let value_length = width_of("attention.value_length");
    if value_length != head_dim || head_dim == 0 {
        return Err(no(format!(
            "`attention.key_length` {head_dim} and `value_length` {value_length} must be one \
             width (qwen4exp.cpp:536)"
        )));
    }
    // Absent, the type reads as linear, whose factor alone scales.
    let kind = scaling_type(file, QWEN4EXP_ARCH);
    let factor = declared_factor(file, QWEN4EXP_ARCH).unwrap_or(1.0);
    let is = |k: &str| kind.eq_ignore_ascii_case(k);
    if !is("none") && (!is("linear") || factor != 1.0) {
        return Err(no(format!(
            "`rope.scaling.type` = \"{kind}\" with `rope.scaling.factor` {factor}: no scaled \
             rotation is served"
        )));
    }
    let n_rot = file
        .metadata_u64(&key("rope.dimension_count"))
        .map_or(head_dim, |v| v as usize);
    if n_rot == 0 || !n_rot.is_multiple_of(2) || n_rot > head_dim || n_rot > index_head_dim {
        return Err(no(format!(
            "`rope.dimension_count` = {n_rot} must be even and fit the attention head \
             ({head_dim}) and the indexer head ({index_head_dim})"
        )));
    }
    let rotation =
        crate::mrope::read_rotation(file, QWEN4EXP_ARCH, head_dim.min(index_head_dim), n_rot)
            .map_err(no)?
            .ok_or_else(|| no("`rope.dimension_sections` declares no M-RoPE"))?;
    Ok(Heads {
        n_head,
        n_head_kv,
        head_dim,
        rope: Rope {
            theta: file.metadata_f32(&key("rope.freq_base")).unwrap_or(10000.0),
            n_rot,
            band_stream: rotation.band_stream,
        },
    })
}

/// What a file's keys say.
pub(super) struct Header {
    pub hp: Qwen4expHparams,
    pub trunk: TrunkLayers,
    /// The MTP block's mixer, which every block past the trunk has.
    pub mtp: LayerKind,
    pub ple: Option<PleHeader>,
    /// The dense feed-forward's width, or the routed experts'.
    ff: usize,
    ff_shared: usize,
}

/// `load_arch_hparams` after the common loader's reads of the keys this
/// graph uses.
pub(super) fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    let trunk = trunk(file)?;
    if file.metadata("prism.hadamard.version").is_some() {
        return Err(no("folded weights (`prism.hadamard`) are not served"));
    }
    let n_all = trunk.block_count;
    let n_embd = count(file, "embedding_length")?;
    for name in [
        "conv_kernel",
        "inner_size",
        "state_size",
        "time_step_rank",
        "group_count",
    ] {
        count(file, &format!("ssm.{name}"))?;
    }
    GdnHparams::read(file, QWEN4EXP_ARCH)?;

    let streams = count(file, "hyper_connection.count")?;
    if streams == 1 {
        return Err(no(
            "`hyper_connection.count` = 1 must be greater than one (qwen4exp.cpp:70)",
        ));
    }
    let index_top_k = count(file, "attention.indexer.top_k")?;
    let index_head_dim = count(file, "attention.indexer.key_length")?;
    let (block, cut) = blocks(file, &trunk, index_top_k)?;
    let full = |cut: &bool| LayerKind::Full {
        block: cut.then_some(block),
    };
    let mtp = full(cut.last().unwrap_or(&false));
    let layers: Vec<LayerKind> = recurrent(file, &trunk)?
        .into_iter()
        .zip(&cut)
        .map(|(recurrent, cut)| match recurrent {
            true => LayerKind::Linear,
            false => full(cut),
        })
        .collect();

    let experts = crate::expert_counts::read_expert_counts(file, QWEN4EXP_ARCH, n_all)?;
    if experts.n_expert_groups > 1 {
        return Err(no("grouped expert routing is not served"));
    }
    let n_expert = experts.n_expert as usize;
    let n_expert_used = experts.uniform_used(QWEN4EXP_ARCH)? as usize;
    let uniform = |name: &str| -> Result<usize, LoadError> {
        let widths = read_u64_per_layer(file, &key(name), n_all)?.unwrap_or_default();
        match widths.first() {
            Some(first) if widths.iter().any(|w| w != first) => {
                Err(no(format!("`{name}` differs from layer to layer")))
            }
            first => Ok(first.copied().unwrap_or(0) as usize),
        }
    };
    let n_ff = uniform("feed_forward_length")?;
    let or = |width: usize, fallback: usize| if width == 0 { fallback } else { width };
    let (ff, ff_shared) = if n_expert == 0 {
        (n_ff, 0)
    } else {
        let shared = file
            .metadata_u64(&key("expert_shared_feed_forward_length"))
            .unwrap_or(0) as usize;
        (
            or(
                uniform("expert_feed_forward_length")?,
                n_ff / n_expert_used.max(1),
            ),
            or(shared, n_ff),
        )
    };
    if ff == 0 || n_expert > 0 && ff_shared == 0 {
        return Err(no("`feed_forward_length` and the expert widths are 0"));
    }
    let heads = heads(file, n_embd, index_head_dim)?;
    let hp = Qwen4expHparams {
        n_layer: trunk.n_layers,
        n_embd,
        n_vocab: file
            .find_tensor("token_embd.weight")
            .and_then(|t| t.shape.get(1).copied())
            .unwrap_or(0) as usize,
        rms_eps: req_f32(file, &key("attention.layer_norm_rms_epsilon"))?,
        streams,
        low_rank: count(file, "hyper_connection.low_rank")?,
        n_head: heads.n_head,
        n_head_kv: heads.n_head_kv,
        head_dim: heads.head_dim,
        rope: heads.rope,
        index_heads: count(file, "attention.indexer.head_count")?,
        index_head_dim,
        index_blocks: index_top_k.checked_div(block).unwrap_or(0),
        n_expert,
        n_expert_used,
        layers,
    };
    let ple = ple_header(file, &hp.layers, n_embd)?;
    Ok(Header {
        hp,
        trunk,
        mtp,
        ple,
        ff,
        ff_shared,
    })
}

/// The norm of the streams, stored `[n_embd, streams]` or flat
/// (`TENSOR_ALLOW_RESHAPE`).
pub(super) fn stream_norm(
    r: &Reader<'_>,
    name: &str,
    hp: &Qwen4expHparams,
) -> Result<Arc<[f32]>, LoadError> {
    r.f32s(name, &[hp.n_embd * hp.streams])
        .or_else(|_| r.f32s(name, &[hp.n_embd, hp.streams]))
        .map(Arc::from)
}

/// `hc_{site}_*`: the merged `[down | inject]` when the file has it.
fn load_site(r: &Reader<'_>, site: &str, hp: &Qwen4expHparams) -> Result<Site, LoadError> {
    let (width, rank) = (hp.streams * hp.n_embd, hp.low_rank);
    let joined = format!("hc_{site}_down_inject");
    let (down, inject) = if r.has(&joined) {
        (r.mat(&joined, &[width, rank + hp.streams])?, Inject::Joined)
    } else {
        (
            r.mat(&format!("hc_{site}_down"), &[width, rank])?,
            Inject::Separate(r.mat(&format!("hc_{site}_inject"), &[width, hp.streams])?),
        )
    };
    Ok(Site {
        reduce: Reduce {
            norm: stream_norm(r, &format!("hc_{site}_norm"), hp)?,
            down,
            up: r.mat(&format!("hc_{site}_up"), &[rank, width])?,
        },
        inject,
    })
}

fn load_attention(
    r: &Reader<'_>,
    hp: &Qwen4expHparams,
    block: Option<usize>,
) -> Result<Attention, LoadError> {
    let (d, hd) = (hp.n_embd, hp.head_dim);
    let (ih, id) = (hp.index_heads, hp.index_head_dim);
    if r.has("attn_qkv") {
        return Err(no(
            "a full-attention layer stores `attn_qkv` in one tensor; only separate `attn_q`, \
             `attn_k` and `attn_v` are served",
        ));
    }
    // Upstream requires the indexer's tensors where no ratio is set too,
    // and there reads none of them.
    let indexer = Indexer {
        block: block.unwrap_or(0),
        wq: r.mat("indexer.q_proj", &[d, ih * id])?,
        wk: r.mat("indexer.k_proj", &[d, id])?,
        q_norm: r.f32s("indexer.q_norm", &[id])?.into(),
        k_norm: r.f32s("indexer.k_norm", &[id])?.into(),
    };
    Ok(Attention {
        wq: r.mat("attn_q", &[d, 2 * hd * hp.n_head])?,
        wk: r.mat("attn_k", &[d, hd * hp.n_head_kv])?,
        wv: r.mat("attn_v", &[d, hd * hp.n_head_kv])?,
        wo: r.mat("attn_output", &[hd * hp.n_head, d])?,
        q_norm: r.f32s("attn_q_norm", &[hd])?.into(),
        k_norm: r.f32s("attn_k_norm", &[hd])?.into(),
        indexer: block.is_some().then_some(indexer),
    })
}

/// `ffn_{gate,up,down}{suffix}`.
fn load_swiglu(
    r: &Reader<'_>,
    suffix: &str,
    d: usize,
    ff: usize,
) -> Result<ExpertWeights, LoadError> {
    Ok(ExpertWeights {
        gate: r.mat(&format!("ffn_gate{suffix}"), &[d, ff])?,
        up: r.mat(&format!("ffn_up{suffix}"), &[d, ff])?,
        down: r.mat(&format!("ffn_down{suffix}"), &[ff, d])?,
    })
}

fn load_routed(
    file: &ShardedGguf,
    il: usize,
    header: &Header,
    routed: &mut RoutedExperts,
) -> Result<Routed, LoadError> {
    let (hp, ff) = (&header.hp, header.ff);
    let (d, ne) = (hp.n_embd, hp.n_expert);
    let r = Reader::block(file, il);
    if r.has("ffn_gate_up_exps") {
        return Err(no(
            "`ffn_gate_up_exps` holds the experts' gate and up in one tensor; only separate \
             `ffn_gate_exps` and `ffn_up_exps` are served",
        ));
    }
    let exps = ["gate", "up", "down"].map(|s| format!("blk.{il}.ffn_{s}_exps.weight"));
    check_shape(file, &exps[0], &[d, ff, ne])?;
    check_shape(file, &exps[1], &[d, ff, ne])?;
    check_shape(file, &exps[2], &[ff, d, ne])?;
    Ok(Routed {
        routed: MoeWeights {
            router: r.mat("ffn_gate_inp", &[d, ne])?,
            experts: routed.load_layer(file, il, [&exps[0], &exps[1], &exps[2]], ne)?,
            // The shared expert and its gate are `Routed`'s.
            shared_experts: Vec::new(),
            shared_expert_gate: None,
            norm_weight: NormOp::None,
            exp_probs_bias: None,
            ffn_sub_norm: None,
            down_scale: None,
            dense_bias: None,
            exps_norm: None,
            latent: None,
            expert_norms: None,
            parallel_sum_scale: None,
            parallel: None,
            activation_counts: RoutingCounts::new(ne, hp.n_expert_used).into(),
            #[cfg(feature = "metal")]
            packed_q4: Default::default(),
        },
        shared: load_swiglu(&r, "_shexp", d, header.ff_shared)?,
        shared_gate: SharedExpertGate {
            row: r.f32s("ffn_gate_inp_shexp", &[d])?.into(),
            form: SharedGateForm::for_architecture(QWEN4EXP_ARCH),
        },
    })
}

/// `per_layer_token_embd.scale` (`:263-266`).
fn table_scale(file: &ShardedGguf) -> Result<Option<f32>, LoadError> {
    let name = "per_layer_token_embd.scale";
    let Some(info) = file.find_tensor(name) else {
        return Ok(None);
    };
    if info.dtype != GgmlType::F32 {
        return Err(LoadError::UnsupportedDtype(name.into(), info.dtype));
    }
    check_shape(file, name, &[1])?;
    Ok(Some(load_f32_vec(file, name)?[0]))
}

/// The table's layer, and the table opened but not read.
fn load_ple(file: &ShardedGguf, header: &Header) -> Result<Option<Ple>, LoadError> {
    let Some(p) = &header.ple else {
        return Ok(None);
    };
    let hp = &header.hp;
    let (d, width) = (hp.n_embd, hp.n_embd * hp.streams);
    let r = Reader::block(file, p.layer);
    let conv = r
        .vec("ple_conv1d", &[p.kernel, 1, width])
        .or_else(|_| r.vec("ple_conv1d", &[p.kernel, width]))?;
    Ok(Some(Ple {
        layer: p.layer,
        hash: p.hash.clone(),
        table: RowTable::open(file, QWEN4EXP_ARCH, p.width, p.hash.n_rows())?,
        scale: table_scale(file)?,
        key: r.mat("ple_key", &[d, width])?,
        value: r.mat("ple_value", &[d, d])?,
        key_norm: stream_norm(&r, "ple_norm_key", hp)?,
        query_norm: stream_norm(&r, "ple_norm_query", hp)?,
        conv_norm: stream_norm(&r, "ple_norm_conv", hp)?,
        conv: conv.into(),
    }))
}

/// Block `il`, whose mixer is `kind`.
fn load_layer(
    file: &ShardedGguf,
    il: usize,
    kind: LayerKind,
    header: &Header,
    routed: &mut RoutedExperts,
) -> Result<Qwen4expLayer, LoadError> {
    let (hp, r) = (&header.hp, Reader::block(file, il));
    let d = hp.n_embd;
    Ok(Qwen4expLayer {
        hc_attn: load_site(&r, "attn", hp)?,
        mixer: match kind {
            LayerKind::Linear => Mixer::Linear(Box::new(Gdn::load(file, QWEN4EXP_ARCH, il, d)?)),
            LayerKind::Full { block } => Mixer::Full(Box::new(load_attention(&r, hp, block)?)),
        },
        hc_ffn: load_site(&r, "ffn", hp)?,
        ffn: if hp.n_expert == 0 {
            Ffn::Dense(Box::new(load_swiglu(&r, "", d, header.ff)?))
        } else {
            Ffn::Routed(Box::new(load_routed(file, il, header, routed)?))
        },
    })
}

/// `{prefix}_{norm,down,up}`: what reduces the streams for the output.
fn load_reduce(r: &Reader<'_>, prefix: &str, hp: &Qwen4expHparams) -> Result<Reduce, LoadError> {
    let (width, rank) = (hp.width(), hp.low_rank);
    Ok(Reduce {
        norm: stream_norm(r, &format!("{prefix}_norm"), hp)?,
        down: r.mat(&format!("{prefix}_down"), &[width, rank])?,
        up: r.mat(&format!("{prefix}_up"), &[rank, width])?,
    })
}

/// The engine over `layers`, between the file's token table and its
/// output.
#[allow(clippy::too_many_arguments)]
fn assemble(
    file: &ShardedGguf,
    header: Header,
    mut layers: Vec<Qwen4expLayer>,
    routed: RoutedExperts,
    head: Head,
    ple: Option<Ple>,
    pair: Option<Pair>,
    host: HostScope,
) -> Result<Qwen4expEngine, LoadError> {
    let mut moes: Vec<Option<&mut MoeWeights>> =
        layers.iter_mut().map(|l| l.ffn.routed_mut()).collect();
    routed.attach(file, &mut moes, GateAhead::Never("the Qwen4 engine"))?;
    let (top, hp) = (Reader::top(file), header.hp);
    let weights = Qwen4expWeights {
        tok_embd: top.mat("token_embd", &[hp.n_embd, hp.n_vocab])?,
        layers,
        ple,
        head,
        output: top
            .has("output")
            .then(|| top.mat("output", &[hp.n_embd, hp.n_vocab]))
            .transpose()?,
        pair,
    };
    let engine = Qwen4expEngine {
        hp,
        weights,
        kv_dtype: KvDtype::F16,
        flash_attn: Default::default(),
        #[cfg(feature = "metal")]
        device_plan: Default::default(),
        fail_batch: Default::default(),
    };
    engine.probe_kernels();
    drop(host);
    #[cfg(feature = "metal")]
    engine.probe_device_run();
    Ok(engine)
}

/// Reads a `qwen4exp` file into its engine, its experts streamed through
/// a store of `expert_cache_bytes` when given.
pub fn load_qwen4exp_engine(
    file: &ShardedGguf,
    expert_cache_bytes: Option<u64>,
) -> Result<Qwen4expEngine, LoadError> {
    let arch = file.metadata_str("general.architecture").unwrap_or("");
    if arch != QWEN4EXP_ARCH {
        return Err(LoadError::UnsupportedArchitecture(arch.to_string()));
    }
    // Streamed experts run on the host in every build (`super::metal`), so
    // the expert store's slots are host memory.
    let host = HostScope::new();
    let header = read_hparams(file)?;
    if header.trunk.n_mtp_blocks > 0 && file.find_tensor("blk.0.hc_attn_norm.weight").is_none() {
        return Err(no(
            "the file holds the MTP head alone, which drafts for a model and does not run as one \
             (qwen4exp.cpp:224): name it with -md beside the model's own file",
        ));
    }
    note_mtp_blocks_skipped(file, &header.trunk);
    let mut routed = RoutedExperts::new(expert_cache_bytes);
    let kinds = header.hp.layers.iter().enumerate();
    let layers = kinds
        .map(|(il, &kind)| load_layer(file, il, kind, &header, &mut routed))
        .collect::<Result<_, _>>()?;
    let head = Head::Trunk(load_reduce(&Reader::top(file), "output_hc", &header.hp)?);
    let ple = load_ple(file, &header)?;
    let engine = assemble(file, header, layers, routed, head, ple, None, host)?;
    crate::loader::assert_every_tensor_consumed(file)?;
    frink_core::kernel_registry::seal_or_error()
        .map_err(|e| LoadError::StrictKernels(e.to_string()))?;
    Ok(engine)
}

/// Reads the one block past the trunk as an engine of one layer
/// (`graph_mtp`), its experts resident.
pub(super) fn load_mtp_block(
    file: &ShardedGguf,
    mut header: Header,
) -> Result<Qwen4expEngine, LoadError> {
    let host = HostScope::new();
    let (il, kind) = (header.trunk.n_layers, header.mtp);
    let mut routed = RoutedExperts::new(None);
    let layer = load_layer(file, il, kind, &header, &mut routed)?;
    let r = Reader::block(file, il);
    let hp = &mut header.hp;
    (hp.n_layer, hp.layers) = (1, vec![kind]);
    let (d, width) = (hp.n_embd, hp.width());
    let pair = Pair {
        enorm: r.f32s("nextn.enorm", &[d])?.into(),
        hnorm: r.f32s("nextn.hnorm", &[width])?.into(),
        eh_proj: r.mat("nextn.eh_proj", &[2 * d, d])?,
    };
    let head = Head::Mtp(load_reduce(&r, "nextn.hc_head", hp)?);
    assemble(
        file,
        header,
        vec![layer],
        routed,
        head,
        None,
        Some(pair),
        host,
    )
}
