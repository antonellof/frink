//! `load_arch_hparams` and `load_arch_tensors` of `deepseek4.cpp`
//! (`:11-177`).

use frink_core::attention::Yarn;
use frink_core::ggml_f32::contracted;
use frink_core::kv_store::KvDtype;
use frink_core::tensor::Tensor;
use frink_core::weight_matrix::{HostScope, WeightMatrix};
use frink_gguf::{GgmlType, GgufValue, ShardedGguf, TensorSource};
use frink_moe::ExpertWeights;

use super::attend::{Attention, Indexer, Rope};
use super::compress::{Compressor, Geometry};
use super::hc::{HcHead, HcParams, HcSite, HC_MIX, HC_MULT};
use super::moe::{Moe, Selection};
use super::{Deepseek4Engine, Deepseek4Hparams, Deepseek4Layer, Deepseek4Weights, DEEPSEEK4_ARCH};
use crate::act_layers::{clamp_form, read_f32_per_layer, SwigluClamps};
use crate::decoder::{ExpertBacking, MoeWeights};
use crate::loader::required::{check_shape, refuse, req_f32, req_u64};
use crate::loader::rope_scaling::{declared_factor, scaling_type, yarn_scaling_from_gguf};
use crate::loader::routed_experts::{GateAhead, RoutedExperts};
use crate::loader::{load_f32_vec, load_weight_matrix, slice_quantized_rows, LoadError};
use crate::mtp_blocks::{note_mtp_blocks_skipped, trunk_layers, TrunkLayers};
use crate::norm::NormOp;
use crate::rope_overrides::RopeOverrides;
use crate::routing_counts::RoutingCounts;

/// `LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS`.
const GATING_SQRT_SOFTPLUS: u64 = 4;

fn no(why: impl Into<String>) -> LoadError {
    refuse(DEEPSEEK4_ARCH, why)
}

/// `hparams.n_layer()`: the blocks before the MTP ones, or all of them
/// when the file has no MTP head whatever its count says (`:12-18`).
fn trunk(file: &impl TensorSource) -> Result<TrunkLayers, LoadError> {
    let n_all = req_u64(file, "deepseek4.block_count")? as usize;
    let trunk = trunk_layers(file, DEEPSEEK4_ARCH, n_all)?;
    let probe = format!("blk.{}.nextn.eh_proj.weight", trunk.n_layers);
    Ok(
        if trunk.n_mtp_blocks > 0 && file.find_tensor(&probe).is_none() {
            TrunkLayers::all(trunk.block_count)
        } else {
            trunk
        },
    )
}

/// `attention.compress_ratios` (`:49-55`, `:150`): at least one entry
/// per block, the extra ones dead.
fn geometry(
    file: &impl TensorSource,
    trunk: &TrunkLayers,
) -> Result<Vec<Option<Geometry>>, LoadError> {
    let key = "deepseek4.attention.compress_ratios";
    let Some(GgufValue::Array(items)) = file.metadata(key) else {
        return Err(LoadError::MissingHparam(key.into()));
    };
    if items.len() < trunk.block_count {
        return Err(no(format!(
            "`{key}` has {} entries for {} blocks; llama.cpp throws on it too \
             (deepseek4.cpp:51-53)",
            items.len(),
            trunk.block_count
        )));
    }
    items[..trunk.n_layers]
        .iter()
        .enumerate()
        .map(|(il, v)| {
            let ratio = v
                .as_u64()
                .ok_or_else(|| no(format!("`{key}` entry {il} is not a count: {v:?}")))?;
            Geometry::of_ratio(ratio).map_err(|r| {
                no(format!(
                    "compression ratio {r} on layer {il}: only 0, 4 and 128 are defined \
                     (deepseek4.cpp:150)"
                ))
            })
        })
        .collect()
}

/// The compressed layers' rotation: the file's YaRN over
/// `compress_rope_freq_base`, its magnitude cancelled by
/// `dsv4_rope_attn_factor`.
fn compressed_rope(file: &impl TensorSource, n_rot: usize) -> Result<Rope, LoadError> {
    let ov = RopeOverrides::NONE;
    let freq_base = req_f32(file, "deepseek4.attention.compress_rope_freq_base")?;
    let kind = scaling_type(file, DEEPSEEK4_ARCH);
    let factor = declared_factor(file, DEEPSEEK4_ARCH);
    let is = |k: &str| kind.eq_ignore_ascii_case(k);
    if !is("yarn") && !is("none") && factor.is_some_and(|f| f != 1.0) {
        return Err(no(format!(
            "`rope.scaling.type` = \"{kind}\" with a factor: only YaRN is served (the \
             converter writes no other)"
        )));
    }
    let orig = file
        .metadata_u64("deepseek4.rope.scaling.original_context_length")
        .map(|v| v as usize);
    let yarn = yarn_scaling_from_gguf(file, DEEPSEEK4_ARCH, orig, &ov).map_err(no)?;
    Ok(Rope {
        n_rot,
        freq_base,
        yarn: yarn.map(|y| {
            let attn_factor = if y.ext_factor == 0.0 {
                1.0
            } else {
                1.0 / contracted(0.1, (1.0 / (1.0 / y.factor)).ln(), 1.0)
            };
            Yarn::new(y, n_rot, freq_base, attn_factor)
        }),
    })
}

/// `load_arch_hparams` after the common loader's reads of the keys this
/// graph uses.
pub(super) fn read_hparams(
    file: &impl TensorSource,
) -> Result<(Deepseek4Hparams, TrunkLayers), LoadError> {
    let k = |s: &str| format!("{DEEPSEEK4_ARCH}.{s}");
    let count = |s: &str| req_u64(file, &k(s)).map(|v| v as usize);
    let trunk = trunk(file)?;
    let n_all = trunk.block_count;

    let experts = crate::expert_counts::read_expert_counts(file, DEEPSEEK4_ARCH, n_all)?;
    if experts.n_expert_groups > 1 {
        return Err(no("grouped expert routing is not served"));
    }
    if req_u64(file, &k("expert_gating_func"))? != GATING_SQRT_SOFTPLUS {
        return Err(no(
            "`expert_gating_func` is not sqrtsoftplus (4); llama.cpp throws on it too \
             (deepseek4.cpp:58-60)",
        ));
    }
    let n_embd = count("embedding_length")?;
    let n_head = count("attention.head_count")?;
    let head_dim = file
        .metadata_u64(&k("attention.key_length"))
        .map_or(n_embd / n_head.max(1), |v| v as usize);
    let value_length = file
        .metadata_u64(&k("attention.value_length"))
        .map_or(n_embd / n_head.max(1), |v| v as usize);
    let n_rot = file
        .metadata_u64(&k("rope.dimension_count"))
        .map_or(head_dim, |v| v as usize);
    let index_head_dim = count("attention.indexer.key_length")?;
    let o_groups = count("attention.output_group_count")?;
    let hc = HcParams {
        sinkhorn_iters: count("hyper_connection.sinkhorn_iterations")?,
        eps: req_f32(file, &k("hyper_connection.epsilon"))?,
        rms_eps: req_f32(file, &k("attention.layer_norm_rms_epsilon"))?,
    };
    let clamp_exp = read_f32_per_layer(file, &k("swiglu_clamp_exp"), n_all)?;
    let clamp_shexp = match file.metadata(&k("swiglu_clamp_shexp")) {
        Some(_) => read_f32_per_layer(file, &k("swiglu_clamp_shexp"), n_all)?,
        None => clamp_exp.clone(),
    };
    let n_ff_exp =
        crate::layer_shapes::read_u64_per_layer(file, &k("expert_feed_forward_length"), n_all)?
            .ok_or_else(|| LoadError::MissingHparam(k("expert_feed_forward_length")))?[0];
    let geometry = geometry(file, &trunk)?;

    let hp = Deepseek4Hparams {
        n_layer: trunk.n_layers,
        n_embd,
        n_vocab: file
            .find_tensor("token_embd.weight")
            .and_then(|t| t.shape.get(1).copied())
            .unwrap_or(0) as usize,
        n_head,
        head_dim,
        n_lora_q: count("attention.q_lora_rank")?,
        n_swa: count("attention.sliding_window")?,
        o_groups,
        o_lora: count("attention.output_lora_rank")?,
        rms_eps: hc.rms_eps,
        index_heads: count("attention.indexer.head_count")?,
        index_head_dim,
        index_top_k: count("attention.indexer.top_k")?,
        index_rotation: frink_core::kv_q8::rotation_block(index_head_dim),
        n_expert: experts.n_expert as usize,
        n_expert_used: experts.uniform_used(DEEPSEEK4_ARCH)? as usize,
        n_ff_exp: n_ff_exp as usize,
        n_expert_shared: count("expert_shared_count")?,
        expert_weights_norm: file
            .metadata_bool(&k("expert_weights_norm"))
            .ok_or_else(|| LoadError::MissingHparam(k("expert_weights_norm")))?,
        expert_weights_scale: req_f32(file, &k("expert_weights_scale"))?,
        n_hash_layers: count("hash_layer_count")?,
        clamp_exp,
        clamp_shexp,
        rope_raw: Rope {
            n_rot,
            freq_base: file.metadata_f32(&k("rope.freq_base")).unwrap_or(10000.0),
            yarn: None,
        },
        // Checked below, before anything rotates.
        rope_compressed: Rope {
            n_rot,
            freq_base: 0.0,
            yarn: None,
        },
        geometry,
        hc,
    };
    validate(&hp, value_length, count("hyper_connection.count")?)?;
    let rope_compressed = compressed_rope(file, n_rot)?;
    Ok((
        Deepseek4Hparams {
            rope_compressed,
            ..hp
        },
        trunk,
    ))
}

/// What upstream asserts (or cannot run) and this engine takes as given.
fn validate(hp: &Deepseek4Hparams, value_length: usize, hc_count: usize) -> Result<(), LoadError> {
    if hc_count != HC_MULT {
        return Err(no(format!(
            "`hyper_connection.count` = {hc_count}; the graph asserts {HC_MULT} \
             (deepseek4.cpp:355)"
        )));
    }
    if hp.hc.sinkhorn_iters == 0 {
        return Err(no(
            "`hyper_connection.sinkhorn_iterations` = 0; ggml asserts at least one",
        ));
    }
    if hp.head_dim != value_length {
        return Err(no(format!(
            "`attention.key_length` {} and `value_length` {value_length} differ; K and V are \
             one row here (deepseek4.cpp:881)",
            hp.head_dim
        )));
    }
    if hp.n_embd == 0
        || hp.n_head == 0
        || hp.head_dim == 0
        || hp.o_groups == 0
        || !hp.n_head.is_multiple_of(hp.o_groups)
        || hp.n_swa == 0
        || hp.index_heads == 0
        || hp.index_top_k == 0
        || hp.n_expert_used == 0
        || hp.n_expert_shared == 0
    {
        return Err(no(
            "invalid attention or expert dimensions (a zero count, or \
             `attention.output_group_count` not dividing the heads)",
        ));
    }
    let n_rot = hp.rope_raw.n_rot;
    if n_rot == 0 || !n_rot.is_multiple_of(2) || n_rot > hp.head_dim || n_rot > hp.index_head_dim {
        return Err(no(format!(
            "`rope.dimension_count` = {n_rot} must be even and fit the attention head ({}) and \
             the indexer head ({})",
            hp.head_dim, hp.index_head_dim
        )));
    }
    let has_indexer = hp.geometry.iter().flatten().any(|g| g.overlap);
    if has_indexer && hp.index_rotation == 0 {
        return Err(no(format!(
            "`attention.indexer.key_length` = {} is not a multiple of 64: llama.cpp builds no \
             rotation for the indexer cache then and drops the compressed blocks from the \
             attention, which is not served",
            hp.index_head_dim
        )));
    }
    if hp.head_dim == hp.index_head_dim {
        return Err(no(format!(
            "`attention.key_length` and `attention.indexer.key_length` are both {}: libllama at \
             the pin never returns from building the cache of such a file \
             (llama-kv-cache.cpp:328-336), so there is no reference to hold it to",
            hp.head_dim
        )));
    }
    Ok(())
}

/// A tensor read in the shape `create_tensor` asks for.
struct Reader<'a> {
    file: &'a ShardedGguf,
    prefix: String,
}

impl Reader<'_> {
    fn mat(&self, name: &str, dims: &[usize]) -> Result<WeightMatrix, LoadError> {
        let name = format!("{}{name}.weight", self.prefix);
        check_shape(self.file, &name, dims)?;
        load_weight_matrix(self.file, &name)
    }

    fn vec(&self, name: &str, dims: &[usize]) -> Result<Vec<f32>, LoadError> {
        let name = format!("{}{name}.weight", self.prefix);
        check_shape(self.file, &name, dims)?;
        load_f32_vec(self.file, &name)
    }

    fn hc_site(&self, site: &str, n_embd: usize) -> Result<HcSite, LoadError> {
        let scale = self.vec(&format!("hc_{site}_scale"), &[3])?;
        Ok(HcSite {
            fun: self.mat(&format!("hc_{site}_fn"), &[HC_MULT * n_embd, HC_MIX])?,
            base: self.vec(&format!("hc_{site}_base"), &[HC_MIX])?,
            scale: [scale[0], scale[1], scale[2]],
        })
    }

    /// `{base}_{kv,gate,ape,norm}`.
    fn compressor(
        &self,
        base: &str,
        geometry: Geometry,
        n_embd: usize,
        head_dim: usize,
    ) -> Result<Compressor, LoadError> {
        let width = geometry.width_factor() * head_dim;
        Ok(Compressor {
            geometry,
            head_dim,
            kv: self.mat(&format!("{base}_kv"), &[n_embd, width])?,
            gate: self.mat(&format!("{base}_gate"), &[n_embd, width])?,
            ape: self.vec(&format!("{base}_ape"), &[width, geometry.ratio])?,
            norm: self.vec(&format!("{base}_norm"), &[head_dim])?,
        })
    }
}

/// `m`'s rows in `parts` equal runs.
fn split_rows(m: &WeightMatrix, parts: usize) -> Result<Vec<WeightMatrix>, LoadError> {
    let n = m.rows() / parts;
    (0..parts)
        .map(|g| {
            let dense = |t: &Tensor| {
                let cols = t.cols();
                Tensor::new(
                    t.data[g * n * cols..(g + 1) * n * cols].to_vec(),
                    vec![n, cols],
                )
            };
            match m {
                WeightMatrix::F32(t) => Ok(WeightMatrix::F32(dense(t))),
                WeightMatrix::Bf16(t) => Ok(WeightMatrix::Bf16(dense(t))),
                _ => slice_quantized_rows(m, g * n, n).ok_or_else(|| {
                    no(
                        "`attn_output_a` is stored in a type whose rows cannot be split into \
                        head groups",
                    )
                }),
            }
        })
        .collect()
}

fn load_attention(
    r: &Reader<'_>,
    hp: &Deepseek4Hparams,
    geometry: Option<Geometry>,
) -> Result<Attention, LoadError> {
    let (d, nh, hd, q_lora) = (hp.n_embd, hp.n_head, hp.head_dim, hp.n_lora_q);
    let low_rank = hp.o_groups * hp.o_lora;
    let o_a = r.mat("attn_output_a", &[nh * hd / hp.o_groups, low_rank])?;
    let compressor = geometry
        .map(|g| r.compressor("attn_compressor", g, d, hd))
        .transpose()?;
    let indexer = match geometry.filter(|g| g.overlap) {
        Some(g) => Some(Indexer {
            q_b: r.mat(
                "indexer.attn_q_b",
                &[q_lora, hp.index_heads * hp.index_head_dim],
            )?,
            proj: r.mat("indexer.proj", &[d, hp.index_heads])?,
            compressor: r.compressor("indexer_compressor", g, d, hp.index_head_dim)?,
        }),
        None => None,
    };
    Ok(Attention {
        q_a: r.mat("attn_q_a", &[d, q_lora])?,
        q_a_norm: r.vec("attn_q_a_norm", &[q_lora])?,
        q_b: r.mat("attn_q_b", &[q_lora, nh * hd])?,
        kv: r.mat("attn_kv", &[d, hd])?,
        kv_norm: r.vec("attn_kv_a_norm", &[hd])?,
        sinks: r.vec("attn_sinks", &[nh])?,
        o_a: split_rows(&o_a, hp.o_groups)?,
        o_b: r.mat("attn_output_b", &[low_rank, d])?,
        compressor,
        indexer,
    })
}

/// `ffn_gate_tid2eid`: every entry must name an expert.
fn load_token_table(
    file: &ShardedGguf,
    il: usize,
    hp: &Deepseek4Hparams,
) -> Result<Vec<u32>, LoadError> {
    let name = format!("blk.{il}.ffn_gate_tid2eid.weight");
    check_shape(file, &name, &[hp.n_expert_used, hp.n_vocab])?;
    let dtype = file.find_tensor(&name).map(|t| t.dtype);
    if dtype != Some(GgmlType::I32) {
        return Err(no(format!("`{name}` is {dtype:?}, not I32")));
    }
    file.tensor_bytes(&name)?
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| {
            let e = i32::from_le_bytes(*b);
            u32::try_from(e)
                .ok()
                .filter(|&e| (e as usize) < hp.n_expert)
                .ok_or_else(|| no(format!("`{name}` names expert {e} of {}", hp.n_expert)))
        })
        .collect()
}

fn load_moe(
    r: &Reader<'_>,
    il: usize,
    hp: &Deepseek4Hparams,
    clamps: &SwigluClamps,
    routed: &mut RoutedExperts,
) -> Result<Moe, LoadError> {
    let (d, ff, ne) = (hp.n_embd, hp.n_ff_exp, hp.n_expert);
    let exps = ["gate", "up", "down"].map(|s| format!("blk.{il}.ffn_{s}_exps.weight"));
    check_shape(r.file, &exps[0], &[d, ff, ne])?;
    check_shape(r.file, &exps[1], &[d, ff, ne])?;
    check_shape(r.file, &exps[2], &[ff, d, ne])?;
    let experts: ExpertBacking =
        routed.load_layer(r.file, il, [&exps[0], &exps[1], &exps[2]], ne)?;
    let (selection, exp_probs_bias) = if il < hp.n_hash_layers {
        (Selection::ByToken(load_token_table(r.file, il, hp)?), None)
    } else {
        let name = format!("blk.{il}.exp_probs_b.bias");
        check_shape(r.file, &name, &[ne])?;
        (Selection::Scored, Some(load_f32_vec(r.file, &name)?))
    };
    // The router bias of image tokens, which a text model never reads.
    let vl = format!("blk.{il}.exp_probs_b_vl.bias");
    if r.file.find_tensor(&vl).is_some() {
        r.file.note_consumed(&vl);
    }
    let sh = ff * hp.n_expert_shared;
    Ok(Moe {
        routed: MoeWeights {
            router: r.mat("ffn_gate_inp", &[d, ne])?,
            experts,
            shared_experts: vec![ExpertWeights {
                gate: r.mat("ffn_gate_shexp", &[d, sh])?,
                up: r.mat("ffn_up_shexp", &[d, sh])?,
                down: r.mat("ffn_down_shexp", &[sh, d])?,
            }],
            shared_expert_gate: None,
            // The norm runs on the hyper-connection's output, outside.
            norm_weight: NormOp::None,
            exp_probs_bias,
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
        selection,
        expert_act: clamps.routed(il),
        shared_act: clamps.dense(il),
    })
}

/// Reads a `deepseek4` file into its engine, its experts streamed
/// through a store of `expert_cache_bytes` when given.
pub fn load_deepseek4_engine(
    file: &ShardedGguf,
    expert_cache_bytes: Option<u64>,
) -> Result<Deepseek4Engine, LoadError> {
    let arch = file.metadata_str("general.architecture").unwrap_or("");
    if arch != DEEPSEEK4_ARCH {
        return Err(LoadError::UnsupportedArchitecture(arch.to_string()));
    }
    // The engine runs on the host in every build; held here too, so that
    // the expert store's slots are host memory.
    let _host = HostScope::new();
    let (hp, trunk) = read_hparams(file)?;
    note_mtp_blocks_skipped(file, &trunk);
    let d = hp.n_embd;
    let top = Reader {
        file,
        prefix: String::new(),
    };
    let clamps = SwigluClamps::new(
        hp.clamp_exp.clone(),
        hp.clamp_shexp.clone(),
        clamp_form(DEEPSEEK4_ARCH),
    );
    let mut routed = RoutedExperts::new(expert_cache_bytes);
    let mut layers = Vec::with_capacity(hp.n_layer);
    for (il, &geometry) in hp.geometry.iter().enumerate() {
        let r = Reader {
            file,
            prefix: format!("blk.{il}."),
        };
        layers.push(Deepseek4Layer {
            hc_attn: r.hc_site("attn", d)?,
            attn_norm: r.vec("attn_norm", &[d])?,
            attn: load_attention(&r, &hp, geometry)?,
            hc_ffn: r.hc_site("ffn", d)?,
            ffn_norm: r.vec("ffn_norm", &[d])?,
            moe: load_moe(&r, il, &hp, &clamps, &mut routed)?,
        });
    }
    let mut moes: Vec<&mut MoeWeights> = layers.iter_mut().map(|l| &mut l.moe.routed).collect();
    routed.attach(file, &mut moes, GateAhead::Never("the DeepSeek-V4 engine"))?;
    let weights = Deepseek4Weights {
        tok_embd: top.mat("token_embd", &[d, hp.n_vocab])?,
        layers,
        hc_head: HcHead {
            fun: top.mat("output_hc_fn", &[HC_MULT * d, HC_MULT])?,
            base: top.vec("output_hc_base", &[HC_MULT])?,
            scale: top.vec("output_hc_scale", &[1])?[0],
        },
        output_norm: top.vec("output_norm", &[d])?,
        output: top.mat("output", &[d, hp.n_vocab])?,
    };
    crate::loader::assert_every_tensor_consumed(file)?;
    let engine = Deepseek4Engine {
        hp,
        weights,
        kv_dtype: KvDtype::F16,
    };
    engine.probe_kernels();
    frink_core::kernel_registry::seal_or_error()
        .map_err(|e| LoadError::StrictKernels(e.to_string()))?;
    Ok(engine)
}

#[cfg(test)]
mod tests {
    use super::*;
    use frink_gguf::{GgufError, MmapHandle, TensorInfo};

    /// The fixture's header with some keys replaced, or removed.
    struct Edited<'a> {
        file: &'a ShardedGguf,
        edits: Vec<(String, Option<GgufValue>)>,
    }

    impl TensorSource for Edited<'_> {
        fn metadata(&self, key: &str) -> Option<&GgufValue> {
            match self.edits.iter().find(|(k, _)| k == key) {
                Some((_, value)) => value.as_ref(),
                None => TensorSource::metadata(self.file, key),
            }
        }
        fn find_tensor(&self, name: &str) -> Option<&TensorInfo> {
            TensorSource::find_tensor(self.file, name)
        }
        fn tensor_bytes(&self, name: &str) -> Result<&[u8], GgufError> {
            TensorSource::tensor_bytes(self.file, name)
        }
        fn tensor_mapped_range(
            &self,
            name: &str,
        ) -> Result<(std::sync::Arc<MmapHandle>, std::ops::Range<usize>), GgufError> {
            TensorSource::tensor_mapped_range(self.file, name)
        }
    }

    /// A header that counts an MTP block the file does not hold (the
    /// converter drops it) has only decoder layers (`:12-18`).
    #[test]
    fn a_count_of_mtp_blocks_without_their_tensors_is_ignored() {
        let open = |name: &str| {
            let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
            ShardedGguf::open(format!("{dir}/{name}")).unwrap()
        };
        let file = open("deepseek4_tiny.gguf");
        let counted = Edited {
            file: &file,
            edits: vec![(
                "deepseek4.nextn_predict_layers".into(),
                Some(GgufValue::U32(1)),
            )],
        };
        let t = trunk(&counted).unwrap();
        assert_eq!((t.n_layers, t.n_mtp_blocks), (t.block_count, 0));
        let t = trunk(&open("deepseek4_mtp_tiny.gguf")).unwrap();
        assert_eq!((t.n_layers, t.n_mtp_blocks), (t.block_count - 1, 1));
    }

    /// Each value upstream asserts on, throws on or cannot run is refused
    /// with the key's own name, never read as something else.
    #[test]
    fn a_header_this_graph_cannot_run_is_refused_by_name() {
        use GgufValue::{Array, U32};
        let file = ShardedGguf::open(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/fixtures/deepseek4_tiny.gguf"
        ))
        .unwrap();
        let read = |edits: &[(&str, Option<GgufValue>)]| {
            read_hparams(&Edited {
                file: &file,
                edits: edits
                    .iter()
                    .map(|(k, v)| (format!("deepseek4.{k}"), v.clone()))
                    .collect(),
            })
            .map(|(hp, _)| hp)
        };
        read(&[]).expect("the fixture's own header reads");
        let ratios = |v: &[u32]| Some(Array(v.iter().map(|&r| U32(r)).collect()));
        for (key, value, says) in [
            (
                "hyper_connection.count",
                Some(U32(2)),
                "hyper_connection.count",
            ),
            (
                "hyper_connection.sinkhorn_iterations",
                Some(U32(0)),
                "sinkhorn_iterations",
            ),
            ("expert_gating_func", Some(U32(2)), "expert_gating_func"),
            (
                "attention.compress_ratios",
                ratios(&[0, 4, 128, 4, 0, 2]),
                "compression ratio 2",
            ),
            (
                "attention.compress_ratios",
                ratios(&[0, 4]),
                "compress_ratios",
            ),
            ("attention.value_length", Some(U32(16)), "value_length"),
            (
                "attention.output_group_count",
                Some(U32(3)),
                "output_group_count",
            ),
            ("attention.indexer.top_k", Some(U32(0)), "zero count"),
            (
                "attention.indexer.key_length",
                Some(U32(48)),
                "multiple of 64",
            ),
            ("rope.dimension_count", Some(U32(7)), "rope.dimension_count"),
            (
                "rope.scaling.type",
                Some(GgufValue::String("linear".into())),
                "only YaRN",
            ),
            ("expert_weights_norm", None, "expert_weights_norm"),
            ("swiglu_clamp_exp", None, "swiglu_clamp_exp"),
            (
                "attention.compress_rope_freq_base",
                None,
                "compress_rope_freq_base",
            ),
        ] {
            let Err(err) = read(&[(key, value.clone())]) else {
                panic!("{key} = {value:?} must be refused");
            };
            let err = err.to_string();
            assert!(err.contains(says), "{key} = {value:?}: {err}");
        }
        // libllama never returns from building this one's cache.
        let Err(err) = read(&[
            ("attention.key_length", Some(U32(64))),
            ("attention.value_length", Some(U32(64))),
            ("attention.indexer.key_length", Some(U32(64))),
        ]) else {
            panic!("equal head widths must be refused");
        };
        assert!(err.to_string().contains("never returns"), "{err}");
        // Optional: the routed experts' clamp stands in.
        let hp = read(&[("swiglu_clamp_shexp", None)]).unwrap();
        assert_eq!(hp.clamp_shexp, hp.clamp_exp);
    }
}
