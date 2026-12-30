//! `load_arch_hparams` and `load_arch_tensors` of `glm5-next.cpp`
//! (`:7-184`), and the refusals: every assertion and throw of that file,
//! and the forms this engine does not have, each by name.

use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::{HostScope, WeightMatrix};
use frink_gguf::{GgufValue, ShardedGguf, TensorSource};
use frink_moe::{ExpertWeights, GatingFunction};

use super::dsa::Dsa;
use super::index::Indexer;
use super::kda::Kda;
use super::{
    Ffn, Glm5NextEngine, Glm5NextHparams, Glm5NextLayer, Glm5NextWeights, IndexHparams, KdaHparams,
    LayerKind, Mixer, MlaHparams, GLM5_NEXT_ARCH,
};
use crate::act_layers::{clamp_form, read_f32_per_layer, SwigluClamps};
use crate::decoder::MoeWeights;
use crate::layer_shapes::read_u64_per_layer;
use crate::loader::required::{check_shape, opt_integers, refuse, req_f32, req_u64};
use crate::loader::routed_experts::{GateAhead, RoutedExperts};
use crate::loader::{split_expert_tensor, LoadError};
use crate::models::deepseek4::hc::{HcParams, HC_MULT};
use crate::models::deepseek4::load::{load_moe, MoeShape, Reader};
use crate::models::deepseek4::moe::{Routing, Selection};
use crate::mtp_blocks::{note_mtp_blocks_skipped, trunk_layers, TrunkLayers};

/// `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`, and what an absent or zero
/// key means (`:34-37`).
const GATING_SIGMOID: u64 = 2;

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

fn no(why: impl Into<String>) -> LoadError {
    refuse(GLM5_NEXT_ARCH, why)
}

fn key(name: &str) -> String {
    format!("{GLM5_NEXT_ARCH}.{name}")
}

/// A required count that must not be 0.
fn count(file: &impl TensorSource, name: &str) -> Result<usize, LoadError> {
    match req_u64(file, &key(name))? {
        0 => Err(no(format!("`{name}` is 0"))),
        v => Ok(v as usize),
    }
}

/// `hparams.n_layer()`.
fn trunk(file: &impl TensorSource) -> Result<TrunkLayers, LoadError> {
    let n_all = req_u64(file, &key("block_count"))? as usize;
    let trunk = trunk_layers(file, GLM5_NEXT_ARCH, n_all)?;
    if trunk.n_mtp_blocks > 0 && file.find_tensor("blk.0.attn_norm.weight").is_none() {
        return Err(no(
            "the file holds the MTP head alone, which llama.cpp loads as a draft model \
             (glm5-next.cpp:76); drafting with it is not served",
        ));
    }
    Ok(trunk)
}

/// Which trunk layers are linear, and which of the others have an indexer
/// of their own (`:23-25`, `:52-53`).
fn layer_kinds(file: &impl TensorSource, trunk: &TrunkLayers) -> Result<Vec<LayerKind>, LoadError> {
    let name = "attention.head_count_kv";
    let kv = read_u64_per_layer(file, &key(name), trunk.block_count)?
        .ok_or_else(|| LoadError::MissingHparam(key(name)))?;
    if let Some(n) = kv.iter().find(|&&n| n > 1) {
        return Err(no(format!(
            "`{name}` holds {n}: a layer is linear (0) or caches one latent a position (1)"
        )));
    }
    let name = "attention.indexer.types";
    let full = opt_integers(file, GLM5_NEXT_ARCH, name, |v| match v {
        GgufValue::Bool(b) => Some(*b),
        _ => None,
    })?;
    if let Some(full) = full.as_ref().filter(|f| f.len() != trunk.n_layers) {
        return Err(no(format!(
            "`{name}` has {} entries for {} layers",
            full.len(),
            trunk.n_layers
        )));
    }
    let kinds: Vec<LayerKind> = kv[..trunk.n_layers]
        .iter()
        .enumerate()
        .map(|(il, &kv)| match kv {
            0 => LayerKind::Linear,
            _ => LayerKind::Latent {
                indexer: full.as_ref().is_none_or(|f| f[il]),
            },
        })
        .collect();
    match kinds.iter().find(|&&k| k != LayerKind::Linear) {
        None => Err(no(
            "every layer is linear (`attention.head_count_kv` is 0): llama.cpp builds the \
             indexer's inputs over a cache such a file does not have",
        )),
        Some(LayerKind::Latent { indexer: false }) => Err(no(format!(
            "the first latent-attention layer has no indexer (`{name}`), and there is none \
             before it to share (glm5-next.cpp:1070)"
        ))),
        Some(_) => Ok(kinds),
    }
}

/// `n_embd_head_*` and the ranks. The attention caches one latent of
/// `kv_lora_rank` a position and rotates nothing.
fn latent(file: &impl TensorSource) -> Result<MlaHparams, LoadError> {
    let kv_lora = count(file, "attention.kv_lora_rank")?;
    for name in ["attention.key_length", "attention.value_length"] {
        let width = count(file, name)?;
        if width != kv_lora {
            return Err(no(format!(
                "`{name}` = {width} is not `attention.kv_lora_rank` {kv_lora}, the width of a \
                 cached row"
            )));
        }
    }
    // Absent it is a head's width, never 0.
    let n_rot = file.metadata_u64(&key("rope.dimension_count"));
    if n_rot != Some(0) {
        return Err(no(format!(
            "`rope.dimension_count` = {n_rot:?} must be 0: the latent attention has no \
             rotation (glm5-next.cpp:1033)"
        )));
    }
    Ok(MlaHparams {
        q_lora: count(file, "attention.q_lora_rank")?,
        kv_lora,
        k_head_dim: count(file, "attention.key_length_mla")?,
        v_head_dim: count(file, "attention.value_length_mla")?,
    })
}

/// `attention.indexer.*`.
fn index(file: &impl TensorSource) -> Result<IndexHparams, LoadError> {
    let block = count(file, "attention.indexer.kpool")?;
    let top_k = count(file, "attention.indexer.top_k")?;
    if block == 1 || !top_k.is_multiple_of(block) {
        return Err(no(format!(
            "`attention.indexer.kpool` = {block} must be above 1 and divide \
             `attention.indexer.top_k` {top_k} (glm5-next.cpp:51)"
        )));
    }
    let tail = "attention.indexer.kpool_select_tail";
    if file.metadata_bool(&key(tail)) == Some(false) {
        return Err(no(format!(
            "`{tail}` = false: a token before the end of the first block would have nothing \
             to read"
        )));
    }
    Ok(IndexHparams {
        heads: count(file, "attention.indexer.head_count")?,
        head_dim: count(file, "attention.indexer.key_length")?,
        block,
        kept: top_k / block,
    })
}

/// What a file's keys say.
pub(super) struct Header {
    pub hp: Glm5NextHparams,
    trunk: TrunkLayers,
    /// `leading_dense_block_count`.
    n_dense: usize,
    /// The dense layers' width.
    n_ff: usize,
    /// The routed experts' width, layer by layer.
    n_ff_exp: Vec<u64>,
    n_expert_shared: usize,
    pub routing: Routing,
    pub clamps: SwigluClamps,
}

/// `load_arch_hparams` after the common loader's reads of the keys this
/// graph uses.
pub(super) fn read_hparams(file: &impl TensorSource) -> Result<Header, LoadError> {
    let trunk = trunk(file)?;
    if file.metadata("prism.hadamard.version").is_some() {
        return Err(no("folded weights (`prism.hadamard`) are not served"));
    }
    let n_all = trunk.block_count;
    let rms_eps = req_f32(file, &key("attention.layer_norm_rms_epsilon"))?;
    let streams = count(file, "hyper_connection.count")?;
    if streams != HC_MULT {
        return Err(no(format!(
            "`hyper_connection.count` = {streams}; the graph asserts {HC_MULT} \
             (glm5-next.cpp:59)"
        )));
    }
    let hc = HcParams {
        sinkhorn_iters: count(file, "hyper_connection.sinkhorn_iterations")?,
        eps: req_f32(file, &key("hyper_connection.epsilon"))?,
        rms_eps,
    };
    let kda = KdaHparams {
        d_conv: count(file, "ssm.conv_kernel")?,
        head_dim: count(file, "kda.head_dim")?,
        gate_lower_bound: file
            .metadata_f32(&key("kda.gate_lower_bound"))
            .filter(|&b| b > f32::NEG_INFINITY),
    };
    if kda.d_conv < 2 {
        return Err(no(
            "`ssm.conv_kernel` = 1 leaves the convolution no history",
        ));
    }

    let experts = crate::expert_counts::read_expert_counts(file, GLM5_NEXT_ARCH, n_all)?;
    if experts.n_expert_groups > 1 {
        return Err(no("grouped expert routing is not served"));
    }
    let gating = file.metadata_u64(&key("expert_gating_func")).unwrap_or(0);
    if ![0, GATING_SIGMOID].contains(&gating) {
        return Err(no(format!(
            "`expert_gating_func` = {gating}: only a sigmoid ({GATING_SIGMOID}, or none) is \
             served"
        )));
    }
    let routing = Routing {
        n_expert_used: experts.uniform_used(GLM5_NEXT_ARCH)? as usize,
        gating: GatingFunction::Sigmoid,
        weight_norm: file
            .metadata_bool(&key("expert_weights_norm"))
            .unwrap_or(false)
            .into(),
        scale: file
            .metadata_f32(&key("expert_weights_scale"))
            .unwrap_or(0.0),
    };
    let n_dense = file
        .metadata_u64(&key("leading_dense_block_count"))
        .unwrap_or(0) as usize;
    let name = "expert_feed_forward_length";
    let n_ff_exp = read_u64_per_layer(file, &key(name), n_all)?
        .ok_or_else(|| LoadError::MissingHparam(key(name)))?;
    let n_expert_shared = count(file, "expert_shared_count")?;
    if n_dense < trunk.n_layers {
        if experts.n_expert == 0 || routing.n_expert_used == 0 {
            return Err(no(
                "`expert_count` and `expert_used_count` must not be 0 with routed layers",
            ));
        }
        if let Some(il) = (n_dense..trunk.n_layers).find(|&il| n_ff_exp[il] == 0) {
            return Err(no(format!("`{name}` is 0 on routed layer {il}")));
        }
    }
    let n_ff = match n_dense {
        0 => 0,
        _ => count(file, "feed_forward_length")?,
    };
    // Absent, the routed experts' limits are 0 (no clamp), and the shared
    // expert's are the routed ones' (`:38-41`).
    let limits = |name: &str| -> Result<Option<Vec<f32>>, LoadError> {
        file.metadata(&key(name))
            .map(|_| read_f32_per_layer(file, &key(name), n_all))
            .transpose()
    };
    let routed = limits("swiglu_clamp_exp")?.unwrap_or_else(|| vec![0.0; n_all]);
    let dense = limits("swiglu_clamp_shexp")?.unwrap_or_else(|| routed.clone());

    let hp = Glm5NextHparams {
        n_layer: trunk.n_layers,
        n_embd: count(file, "embedding_length")?,
        n_vocab: file
            .find_tensor("token_embd.weight")
            .and_then(|t| t.shape.get(1).copied())
            .unwrap_or(0) as usize,
        n_head: count(file, "attention.head_count")?,
        rms_eps,
        // Optional upstream and without a default there.
        norm_eps: req_f32(file, &key("attention.layer_norm_epsilon"))?,
        hc,
        kda,
        mla: latent(file)?,
        index: index(file)?,
        n_expert: experts.n_expert as usize,
        n_expert_used: routing.n_expert_used,
        layers: layer_kinds(file, &trunk)?,
    };
    Ok(Header {
        hp,
        trunk,
        n_dense,
        n_ff,
        n_ff_exp,
        n_expert_shared,
        routing,
        clamps: SwigluClamps::new(routed, dense, clamp_form(GLM5_NEXT_ARCH)),
    })
}

fn load_kda(r: &Reader<'_>, hp: &Glm5NextHparams) -> Result<Kda, LoadError> {
    let (d, nh) = (hp.n_embd, hp.n_head);
    let (hd, d_conv) = (hp.kda.head_dim, hp.kda.d_conv);
    let d_inner = nh * hd;
    if r.has("attn_qkv") {
        return Err(no(
            "a linear layer stores `attn_qkv` in one tensor; only separate `attn_q`, `attn_k` \
             and `attn_v` are served (and all glm5-next.cpp:795 reads)",
        ));
    }
    let taps = |of: &str| r.f32s(&format!("ssm_conv1d_{of}"), &[d_conv, 1, d_inner]);
    let two = |name: &str| -> Result<[WeightMatrix; 2], LoadError> {
        Ok([
            r.mat(&format!("{name}_a"), &[d, hd])?,
            r.mat(&format!("{name}_b"), &[hd, d_inner])?,
        ])
    };
    Ok(Kda {
        dims: Kda::dims(nh, hp.kda),
        d_conv,
        qkv: [
            r.mat("attn_q", &[d, d_inner])?,
            r.mat("attn_k", &[d, d_inner])?,
            r.mat("attn_v", &[d, d_inner])?,
        ],
        taps: [taps("q")?, taps("k")?, taps("v")?].concat(),
        decay: two("ssm_f")?,
        decay_bias: r.named("ssm_dt.bias", &[d_inner])?.into(),
        a: r.named("ssm_a", &[nh])?.into(),
        beta: r.mat("ssm_beta", &[d, nh])?,
        gate: two("ssm_g")?,
        norm: r.vec("ssm_norm", &[hd])?.into(),
        wo: r.mat("attn_output", &[d_inner, d])?,
    })
}

fn load_indexer(r: &Reader<'_>, hp: &Glm5NextHparams) -> Result<Indexer, LoadError> {
    let (d, ix) = (hp.n_embd, hp.index);
    let dim = ix.head_dim;
    Ok(Indexer {
        q_b: r.mat("indexer.attn_q_b", &[hp.mla.q_lora, ix.heads * dim])?,
        k: r.mat("indexer.attn_k", &[d, dim])?,
        k_norm: r.vec("indexer.k_norm", &[dim])?.into(),
        k_norm_bias: r.named("indexer.k_norm.bias", &[dim])?.into(),
        proj: r.mat("indexer.proj", &[d, ix.heads])?,
        gate: r.mat("indexer_compressor_gate", &[d, dim])?,
        ape: r.vec("indexer_compressor_ape", &[dim, ix.block])?.into(),
    })
}

fn load_dsa(
    file: &ShardedGguf,
    il: usize,
    hp: &Glm5NextHparams,
    indexer: bool,
) -> Result<Dsa, LoadError> {
    let r = Reader::block(file, il);
    let (d, nh) = (hp.n_embd, hp.n_head);
    let MlaHparams {
        q_lora,
        kv_lora,
        k_head_dim,
        v_head_dim,
    } = hp.mla;
    let by_head = |name: &str, dims: [usize; 3]| {
        let name = format!("blk.{il}.{name}.weight");
        check_shape(file, &name, &dims)?;
        split_expert_tensor(file, &name, nh)
    };
    if !indexer {
        // The converter may leave a shared layer's in (`:154`).
        for name in INDEXER_TENSORS.map(|t| format!("blk.{il}.{t}")) {
            if file.find_tensor(&name).is_some() {
                file.note_consumed(&name);
            }
        }
    }
    Ok(Dsa {
        q_a: r.mat("attn_q_a", &[d, q_lora])?,
        q_a_norm: r.vec("attn_q_a_norm", &[q_lora])?.into(),
        q_b: r.mat("attn_q_b", &[q_lora, nh * k_head_dim])?,
        kv_a: r.mat("attn_kv_a_mqa", &[d, kv_lora])?,
        kv_a_norm: r.vec("attn_kv_a_norm", &[kv_lora])?.into(),
        k_b: by_head("attn_k_b", [k_head_dim, kv_lora, nh])?,
        v_b: by_head("attn_v_b", [kv_lora, v_head_dim, nh])?,
        wo: r.mat("attn_output", &[nh * v_head_dim, d])?,
        indexer: indexer.then(|| load_indexer(&r, hp)).transpose()?,
    })
}

fn load_ffn(
    r: &Reader<'_>,
    il: usize,
    header: &Header,
    routed: &mut RoutedExperts,
) -> Result<Ffn, LoadError> {
    let d = header.hp.n_embd;
    if il < header.n_dense {
        let dense = ExpertWeights {
            gate: r.mat("ffn_gate", &[d, header.n_ff])?,
            up: r.mat("ffn_up", &[d, header.n_ff])?,
            down: r.mat("ffn_down", &[header.n_ff, d])?,
        };
        return Ok(Ffn::Dense(Box::new(dense), header.clamps.dense(il)));
    }
    let shape = MoeShape {
        n_embd: d,
        n_expert: header.hp.n_expert,
        n_ff_exp: header.n_ff_exp[il] as usize,
        n_expert_shared: header.n_expert_shared,
    };
    let moe = load_moe(
        r,
        il,
        &shape,
        Selection::Scored,
        header.routing,
        &header.clamps,
        routed,
    )?;
    Ok(Ffn::Routed(Box::new(moe)))
}

/// Reads a `glm5-next` file into its engine, its experts streamed through
/// a store of `expert_cache_bytes` when given.
pub fn load_glm5_next_engine(
    file: &ShardedGguf,
    expert_cache_bytes: Option<u64>,
) -> Result<Glm5NextEngine, LoadError> {
    let arch = file.metadata_str("general.architecture").unwrap_or("");
    if arch != GLM5_NEXT_ARCH {
        return Err(LoadError::UnsupportedArchitecture(arch.to_string()));
    }
    // Held here too, so that the expert store's slots are host memory: a
    // sequence on the device streams no expert.
    let host = HostScope::new();
    let header = read_hparams(file)?;
    let hp = &header.hp;
    note_mtp_blocks_skipped(file, &header.trunk);
    let d = hp.n_embd;
    let mut routed = RoutedExperts::new(expert_cache_bytes);
    let mut layers = Vec::with_capacity(hp.n_layer);
    for (il, kind) in hp.layers.iter().enumerate() {
        let r = Reader::block(file, il);
        layers.push(Glm5NextLayer {
            hc_attn: r.hc_site("attn", d)?,
            attn_norm: r.vec("attn_norm", &[d])?.into(),
            mixer: match *kind {
                LayerKind::Linear => Mixer::Linear(Box::new(load_kda(&r, hp)?)),
                LayerKind::Latent { indexer } => {
                    Mixer::Latent(Box::new(load_dsa(file, il, hp, indexer)?))
                }
            },
            hc_ffn: r.hc_site("ffn", d)?,
            ffn_norm: r.vec("ffn_norm", &[d])?.into(),
            ffn: load_ffn(&r, il, &header, &mut routed)?,
        });
    }
    let mut moes: Vec<Option<&mut MoeWeights>> =
        layers.iter_mut().map(|l| l.ffn.routed_mut()).collect();
    routed.attach(
        file,
        &mut moes,
        GateAhead::Never("the GLM-5.3-Flash engine"),
    )?;
    let top = Reader::top(file);
    let weights = Glm5NextWeights {
        tok_embd: top.mat("token_embd", &[d, hp.n_vocab])?,
        layers,
        output_norm: top.vec("output_norm", &[d])?.into(),
        output: top.mat("output", &[d, hp.n_vocab])?,
    };
    crate::loader::assert_every_tensor_consumed(file)?;
    let engine = Glm5NextEngine {
        hp: header.hp,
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
    frink_core::kernel_registry::seal_or_error()
        .map_err(|e| LoadError::StrictKernels(e.to_string()))?;
    Ok(engine)
}
