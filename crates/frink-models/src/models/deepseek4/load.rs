//! `load_arch_hparams` and `load_arch_tensors` of `deepseek4.cpp`
//! (`:11-175`), which `deepseek41.cpp` calls or repeats. What that file
//! adds is read in [`crate::models::deepseek41`].

use frink_core::attention::Yarn;
use frink_core::ggml_f32::contracted;
use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::{HostScope, WeightMatrix};
use frink_gguf::{GgmlType, GgufValue, ShardedGguf, TensorSource};
use frink_moe::{ExpertWeights, GatingFunction, GluAct, WeightNorm};

use super::attend::{Attention, IndexKeys, Rope};
use super::compress::{Compressor, Geometry};
use super::hc::{HcForm, HcHead, HcParams, HcSite, HC_MIX, HC_MULT};
use super::moe::{Ffn, Moe, Routing, Selection};
use super::select::{History, Indexer};
use super::{
    Deepseek4Engine, Deepseek4Hparams, Deepseek4Layer, Deepseek4Weights, DEEPSEEK41_ARCH,
    DEEPSEEK4_ARCH,
};
use crate::act_layers::{clamp_form, read_f32_per_layer, SwigluClamps};
use crate::decoder::{ExpertBacking, MoeWeights};
use crate::engram::load::{engram_header, load_engram, EngramHeader};
use crate::loader::required::{check_shape, refuse, req_f32, req_u64};
use crate::loader::rope_scaling::{declared_factor, scaling_type, yarn_scaling_from_gguf};
use crate::loader::routed_experts::{GateAhead, RoutedExperts};
use crate::loader::{load_f32_vec, load_weight_matrix, slice_quantized_rows, LoadError};
use crate::models::deepseek41;
use crate::mtp_blocks::{note_mtp_blocks_skipped, trunk_layers, TrunkLayers};
use crate::norm::NormOp;
use crate::rope_overrides::RopeOverrides;
use crate::routed_batch::Latent;
use crate::routing_counts::RoutingCounts;

/// `LLAMA_EXPERT_GATING_FUNC_TYPE_SQRT_SOFTPLUS`.
const GATING_SQRT_SOFTPLUS: u64 = 4;

/// `hparams.n_layer()`: the blocks before the MTP ones, or all of them
/// when the file has no MTP head whatever its count says (`:12-18`).
fn trunk(file: &impl TensorSource, arch: &str) -> Result<TrunkLayers, LoadError> {
    let n_all = req_u64(file, &format!("{arch}.block_count"))? as usize;
    let trunk = trunk_layers(file, arch, n_all)?;
    let probe = format!("blk.{}.nextn.eh_proj.weight", trunk.n_layers);
    Ok(
        if trunk.n_mtp_blocks > 0 && file.find_tensor(&probe).is_none() {
            TrunkLayers::all(trunk.block_count)
        } else {
            trunk
        },
    )
}

/// `attention.compress_ratios` (`:47-53`, `:143-145`): at least one entry
/// per block, the extra ones dead.
fn compress_ratios(
    file: &impl TensorSource,
    arch: &str,
    trunk: &TrunkLayers,
) -> Result<Vec<u64>, LoadError> {
    let no = |why: String| refuse(arch, why);
    let key = format!("{arch}.attention.compress_ratios");
    let Some(GgufValue::Array(items)) = file.metadata(&key) else {
        return Err(LoadError::MissingHparam(key));
    };
    if items.len() < trunk.block_count {
        return Err(no(format!(
            "`{key}` has {} entries for {} blocks; llama.cpp throws on it too \
             (deepseek4.cpp:49-51)",
            items.len(),
            trunk.block_count
        )));
    }
    items[..trunk.n_layers]
        .iter()
        .enumerate()
        .map(|(il, v)| {
            v.as_u64()
                .ok_or_else(|| no(format!("`{key}` entry {il} is not a count: {v:?}")))
        })
        .collect()
}

/// `deepseek4`'s layers: each holds its own blocks, and the overlapped
/// ones choose among them.
fn own_histories(ratios: &[u64]) -> Result<Vec<Option<History>>, LoadError> {
    let of = |(il, &ratio): (usize, &u64)| {
        let geometry = Geometry::of_ratio(ratio).map_err(|r| {
            refuse(
                DEEPSEEK4_ARCH,
                format!(
                    "compression ratio {r} on layer {il}: only 0, 4 and 128 are defined \
                     (deepseek4.cpp:144)"
                ),
            )
        })?;
        Ok(geometry.map(|geometry| History {
            geometry,
            rows: il,
            select: geometry.overlap.then_some(il),
        }))
    };
    ratios.iter().enumerate().map(of).collect()
}

/// The compressed layers' rotation: the file's YaRN over
/// `compress_rope_freq_base`, its magnitude cancelled by
/// `dsv4_rope_attn_factor`.
fn compressed_rope(file: &impl TensorSource, arch: &str, n_rot: usize) -> Result<Rope, LoadError> {
    let no = |why: String| refuse(arch, why);
    let ov = RopeOverrides::NONE;
    let freq_base = req_f32(file, &format!("{arch}.attention.compress_rope_freq_base"))?;
    let kind = scaling_type(file, arch);
    let factor = declared_factor(file, arch);
    let is = |k: &str| kind.eq_ignore_ascii_case(k);
    if !is("yarn") && !is("none") && factor.is_some_and(|f| f != 1.0) {
        return Err(no(format!(
            "`rope.scaling.type` = \"{kind}\" with a factor: only YaRN is served (the \
             converter writes no other)"
        )));
    }
    let orig = file
        .metadata_u64(&format!("{arch}.rope.scaling.original_context_length"))
        .map(|v| v as usize);
    let yarn = yarn_scaling_from_gguf(file, arch, orig, &ov).map_err(no)?;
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

/// What a file's keys say.
pub(in crate::models) struct Header {
    pub hp: Deepseek4Hparams,
    trunk: TrunkLayers,
    engram: Option<EngramHeader>,
}

/// `load_arch_hparams` after the common loader's reads of the keys this
/// graph uses.
pub(in crate::models) fn read_hparams(
    file: &impl TensorSource,
    arch: &'static str,
) -> Result<Header, LoadError> {
    let v41 = arch == DEEPSEEK41_ARCH;
    let no = |why: &str| refuse(arch, why);
    let k = |s: &str| format!("{arch}.{s}");
    let count = |s: &str| req_u64(file, &k(s)).map(|v| v as usize);
    let trunk = trunk(file, arch)?;
    let n_all = trunk.block_count;

    let experts = crate::expert_counts::read_expert_counts(file, arch, n_all)?;
    if experts.n_expert_groups > 1 {
        return Err(no("grouped expert routing is not served"));
    }
    if req_u64(file, &k("expert_gating_func"))? != GATING_SQRT_SOFTPLUS {
        return Err(no(
            "`expert_gating_func` is not sqrtsoftplus (4); llama.cpp throws on it too \
             (deepseek4.cpp:56-58)",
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
        form: HcForm::DeepSeek,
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
    let ratios = compress_ratios(file, arch, &trunk)?;
    let index_top_k = count("attention.indexer.top_k")?;
    let (history, candidates, engram) = if v41 {
        let history = deepseek41::histories(file, &ratios)?;
        let candidates = deepseek41::candidates(file, &history, index_top_k)?;
        let engram = engram_header(file, deepseek41::ENGRAM, trunk.n_layers)?;
        (history, candidates, engram)
    } else {
        (own_histories(&ratios)?, None, None)
    };
    let tail_start = v41
        .then(|| {
            let engram_layers = engram.as_ref().map_or(&[][..], |e| &e.layers);
            deepseek41::tail_start(&history, candidates.as_ref(), engram_layers)
        })
        .flatten();
    let n_expert_used = experts.uniform_used(arch)? as usize;
    let weights_normed = file
        .metadata_bool(&k("expert_weights_norm"))
        .ok_or_else(|| LoadError::MissingHparam(k("expert_weights_norm")))?;
    // Required of both; `deepseek41`'s graph has no hash-routed layer and
    // never looks at it.
    let n_hash_layers = count("hash_layer_count")?;

    let hp = Deepseek4Hparams {
        arch,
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
        index_top_k,
        index_rotation: (!v41).then(|| frink_core::kv_q8::rotation_block(index_head_dim)),
        query_heads_normed: !v41,
        n_expert: experts.n_expert as usize,
        n_expert_used,
        n_ff_exp: n_ff_exp as usize,
        n_expert_shared: count("expert_shared_count")?,
        weight_norm: match weights_normed {
            // Not over a single expert (`deepseek41.cpp`), and the sum
            // unclamped (`llama-graph.cpp:2586`).
            true if v41 && n_expert_used == 1 => WeightNorm::Off,
            true if v41 => WeightNorm::SumPlus(1e-20),
            normed => normed.into(),
        },
        expert_weights_scale: req_f32(file, &k("expert_weights_scale"))?,
        n_hash_layers: if v41 { 0 } else { n_hash_layers },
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
        history,
        candidates,
        tail_start,
        lagged_gates: v41,
        hc,
    };
    validate(&hp, value_length, count("hyper_connection.count")?)?;
    let rope_compressed = compressed_rope(file, arch, n_rot)?;
    Ok(Header {
        hp: Deepseek4Hparams {
            rope_compressed,
            ..hp
        },
        trunk,
        engram,
    })
}

/// What upstream asserts (or cannot run) and this engine takes as given.
fn validate(hp: &Deepseek4Hparams, value_length: usize, hc_count: usize) -> Result<(), LoadError> {
    let no = |why: String| refuse(hp.arch, why);
    if hc_count != HC_MULT {
        return Err(no(format!(
            "`hyper_connection.count` = {hc_count}; the graph asserts {HC_MULT} \
             (deepseek4.cpp:368)"
        )));
    }
    if hp.hc.sinkhorn_iters == 0 {
        return Err(no(
            "`hyper_connection.sinkhorn_iterations` = 0; ggml asserts at least one".into(),
        ));
    }
    if hp.head_dim != value_length {
        return Err(no(format!(
            "`attention.key_length` {} and `value_length` {value_length} differ; K and V are \
             one row here (deepseek4.cpp:879)",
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
             `attention.output_group_count` not dividing the heads)"
                .into(),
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
    let Some(index_rotation) = hp.index_rotation else {
        return Ok(());
    };
    let has_indexer = hp.history.iter().flatten().any(|h| h.select.is_some());
    if has_indexer && index_rotation == 0 {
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
pub(crate) struct Reader<'a> {
    file: &'a ShardedGguf,
    prefix: String,
}

impl<'a> Reader<'a> {
    /// The tensors of block `il`.
    pub fn block(file: &'a ShardedGguf, il: usize) -> Self {
        Self {
            file,
            prefix: format!("blk.{il}."),
        }
    }

    /// The tensors outside every block.
    pub fn top(file: &'a ShardedGguf) -> Self {
        Self {
            file,
            prefix: String::new(),
        }
    }

    pub fn has(&self, name: &str) -> bool {
        self.has_named(&format!("{name}.weight"))
    }

    pub fn has_named(&self, name: &str) -> bool {
        let name = format!("{}{name}", self.prefix);
        self.file.find_tensor(&name).is_some()
    }

    pub fn mat(&self, name: &str, dims: &[usize]) -> Result<WeightMatrix, LoadError> {
        let name = format!("{}{name}.weight", self.prefix);
        check_shape(self.file, &name, dims)?;
        load_weight_matrix(self.file, &name)
    }

    pub fn vec(&self, name: &str, dims: &[usize]) -> Result<Vec<f32>, LoadError> {
        self.named(&format!("{name}.weight"), dims)
    }

    /// [`Self::vec`] of a tensor whose name does not end in `.weight`.
    pub fn named(&self, name: &str, dims: &[usize]) -> Result<Vec<f32>, LoadError> {
        let name = format!("{}{name}", self.prefix);
        check_shape(self.file, &name, dims)?;
        load_f32_vec(self.file, &name)
    }

    /// [`Self::vec`] of a tensor the graph multiplies or adds element by
    /// element, for which ggml has a kernel in F32 alone.
    pub fn f32s(&self, name: &str, dims: &[usize]) -> Result<Vec<f32>, LoadError> {
        let full = format!("{}{name}.weight", self.prefix);
        match self.file.find_tensor(&full).map(|t| t.dtype) {
            Some(t) if t != GgmlType::F32 => Err(LoadError::UnsupportedDtype(full, t)),
            _ => self.vec(name, dims),
        }
    }

    pub fn hc_site(&self, site: &str, n_embd: usize) -> Result<HcSite, LoadError> {
        let scale = self.vec(&format!("hc_{site}_scale"), &[3])?;
        Ok(HcSite {
            fun: self.mat(&format!("hc_{site}_fn"), &[HC_MULT * n_embd, HC_MIX])?,
            base: self.vec(&format!("hc_{site}_base"), &[HC_MIX])?.into(),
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
            gate: Some(self.mat(&format!("{base}_gate"), &[n_embd, width])?),
            ape: Some(
                self.vec(&format!("{base}_ape"), &[width, geometry.ratio])?
                    .into(),
            ),
            norm: self.vec(&format!("{base}_norm"), &[head_dim])?.into(),
        })
    }

    /// `deepseek41`'s: no `ape`, and no gate over a single token.
    fn plain_compressor(
        &self,
        geometry: Geometry,
        n_embd: usize,
        head_dim: usize,
    ) -> Result<Compressor, LoadError> {
        let gate = (geometry.ratio > 1)
            .then(|| self.mat("attn_compressor_gate", &[n_embd, head_dim]))
            .transpose()?;
        Ok(Compressor {
            geometry,
            head_dim,
            kv: self.mat("attn_compressor_kv", &[n_embd, head_dim])?,
            gate,
            ape: None,
            norm: self.vec("attn_compressor_norm", &[head_dim])?.into(),
        })
    }
}

/// `m`'s rows in `parts` equal runs.
fn split_rows(arch: &str, m: &WeightMatrix, parts: usize) -> Result<Vec<WeightMatrix>, LoadError> {
    let n = m.rows() / parts;
    (0..parts)
        .map(|g| {
            slice_quantized_rows(m, g * n, n)
                .or_else(|| m.plain_float_rows(g * n, n))
                .ok_or_else(|| {
                    refuse(
                        arch,
                        "`attn_output_a` is stored in a type whose rows cannot be split into \
                        head groups",
                    )
                })
        })
        .collect()
}

fn load_attention(
    r: &Reader<'_>,
    hp: &Deepseek4Hparams,
    il: usize,
) -> Result<Attention, LoadError> {
    let (d, nh, hd, q_lora) = (hp.n_embd, hp.n_head, hp.head_dim, hp.n_lora_q);
    let low_rank = hp.o_groups * hp.o_lora;
    let o_a = r.mat("attn_output_a", &[nh * hd / hp.o_groups, low_rank])?;
    let history = hp.history[il];
    let (mut compressor, mut index_keys) = (None, None);
    if let Some(h) = history.filter(|h| h.rows == il) {
        let (g, idx) = (h.geometry, hp.index_head_dim);
        if hp.arch == DEEPSEEK41_ARCH {
            compressor = Some(r.plain_compressor(g, d, hd)?);
            index_keys = Some(IndexKeys::Projected {
                k: r.mat("indexer.attn_k", &[hd, idx])?,
                norm: r.vec("indexer.k_norm", &[idx])?,
            });
        } else {
            compressor = Some(r.compressor("attn_compressor", g, d, hd)?);
            if h.select.is_some() {
                let keys = r.compressor("indexer_compressor", g, d, idx)?;
                index_keys = Some(IndexKeys::Compressed(keys));
            }
        }
    }
    let indexer = match history.filter(|h| h.select == Some(il)) {
        Some(_) => Some(Indexer {
            q_b: r.mat(
                "indexer.attn_q_b",
                &[q_lora, hp.index_heads * hp.index_head_dim],
            )?,
            proj: r.mat("indexer.proj", &[d, hp.index_heads])?,
        }),
        None => None,
    };
    Ok(Attention {
        q_a: r.mat("attn_q_a", &[d, q_lora])?,
        q_a_norm: r.vec("attn_q_a_norm", &[q_lora])?.into(),
        q_b: r.mat("attn_q_b", &[q_lora, nh * hd])?,
        kv: r.mat("attn_kv", &[d, hd])?,
        kv_norm: r.vec("attn_kv_a_norm", &[hd])?.into(),
        sinks: r.vec("attn_sinks", &[nh])?.into(),
        o_a: split_rows(hp.arch, &o_a, hp.o_groups)?,
        o_b: r.mat("attn_output_b", &[low_rank, d])?,
        compressor,
        index_keys,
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
    let no = |why: String| refuse(hp.arch, why);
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

/// The widths of a layer's [`Moe`].
pub(crate) struct MoeShape {
    pub n_embd: usize,
    pub n_expert: usize,
    pub n_ff_exp: usize,
    /// The shared expert's width.
    pub n_ff_shexp: usize,
    /// Whether a file may leave `exp_probs_b` out.
    pub bias_optional: bool,
    /// The routed experts' own width, `ffn_routed_down` and `_up` beside
    /// them, and the epsilon of their sum's norm, where the file has one.
    pub latent: Option<(usize, f32)>,
}

/// The dense layer's gated linear unit, `n_ff` wide.
pub(crate) fn load_dense(
    r: &Reader<'_>,
    n_embd: usize,
    n_ff: usize,
    act: GluAct,
) -> Result<Ffn, LoadError> {
    let w = ExpertWeights {
        gate: r.mat("ffn_gate", &[n_embd, n_ff])?,
        up: r.mat("ffn_up", &[n_embd, n_ff])?,
        down: r.mat("ffn_down", &[n_ff, n_embd])?,
    };
    Ok(Ffn::Dense(Box::new(w), act))
}

fn load_latent(
    r: &Reader<'_>,
    d: usize,
    (width, rms_eps): (usize, f32),
) -> Result<Latent, LoadError> {
    let norm = || Ok::<_, LoadError>((r.vec("ffn_routed_norm", &[width])?.into(), rms_eps));
    Ok(Latent {
        down: r.mat("ffn_routed_down", &[d, width])?,
        norm: r.has("ffn_routed_norm").then(norm).transpose()?,
        up: r.mat("ffn_routed_up", &[width, d])?,
    })
}

/// `selection` with [`Selection::Scored`] also reads `exp_probs_b`.
pub(crate) fn load_moe(
    r: &Reader<'_>,
    il: usize,
    shape: &MoeShape,
    selection: Selection,
    routing: Routing,
    (expert_act, shared_act): (GluAct, GluAct),
    routed: &mut RoutedExperts,
) -> Result<Moe, LoadError> {
    let (d, ff, ne) = (shape.n_embd, shape.n_ff_exp, shape.n_expert);
    let width = shape.latent.map_or(d, |(width, _)| width);
    let exps = ["gate", "up", "down"].map(|s| format!("blk.{il}.ffn_{s}_exps.weight"));
    check_shape(r.file, &exps[0], &[width, ff, ne])?;
    check_shape(r.file, &exps[1], &[width, ff, ne])?;
    check_shape(r.file, &exps[2], &[ff, width, ne])?;
    let experts: ExpertBacking =
        routed.load_layer(r.file, il, [&exps[0], &exps[1], &exps[2]], ne)?;
    let exp_probs_bias = match selection {
        Selection::ByToken(_) => None,
        Selection::Scored => {
            let name = "exp_probs_b.bias";
            let there = r.file.find_tensor(&format!("{}{name}", r.prefix)).is_some();
            (there || !shape.bias_optional)
                .then(|| r.named(name, &[ne]))
                .transpose()?
        }
    };
    // The router bias of image tokens, which a text model never reads.
    let vl = format!("blk.{il}.exp_probs_b_vl.bias");
    if r.file.find_tensor(&vl).is_some() {
        r.file.note_consumed(&vl);
    }
    let sh = shape.n_ff_shexp;
    Ok(Moe {
        routed: MoeWeights {
            router: r.mat("ffn_gate_inp", &[d, ne])?,
            experts,
            shared_experts: match sh {
                0 => Vec::new(),
                _ => vec![ExpertWeights {
                    gate: r.mat("ffn_gate_shexp", &[d, sh])?,
                    up: r.mat("ffn_up_shexp", &[d, sh])?,
                    down: r.mat("ffn_down_shexp", &[sh, d])?,
                }],
            },
            shared_expert_gate: None,
            // The norm runs on the hyper-connection's output, outside.
            norm_weight: NormOp::None,
            exp_probs_bias,
            ffn_sub_norm: None,
            dense_bias: None,
            exps_norm: None,
            latent: None,
            expert_norms: None,
            chunk: None,
            parallel_sum_scale: None,
            parallel: None,
            activation_counts: RoutingCounts::new(ne, routing.n_expert_used).into(),
            #[cfg(feature = "metal")]
            packed_q4: Default::default(),
        },
        selection,
        routing,
        expert_act,
        shared_act,
        latent: shape.latent.map(|of| load_latent(r, d, of)).transpose()?,
    })
}

/// Reads a `deepseek4` or `deepseek41` file into its engine, its experts streamed
/// through a store of `expert_cache_bytes` when given.
pub fn load_deepseek4_engine(
    file: &ShardedGguf,
    expert_cache_bytes: Option<u64>,
) -> Result<Deepseek4Engine, LoadError> {
    let arch = file.metadata_str("general.architecture").unwrap_or("");
    let Some(arch) = [DEEPSEEK4_ARCH, DEEPSEEK41_ARCH]
        .into_iter()
        .find(|&a| a == arch)
    else {
        return Err(LoadError::UnsupportedArchitecture(arch.to_string()));
    };
    let host = HostScope::new();
    let Header { hp, trunk, engram } = read_hparams(file, arch)?;
    note_mtp_blocks_skipped(file, &trunk);
    let d = hp.n_embd;
    let top = Reader::top(file);
    let clamps = SwigluClamps::new(
        hp.clamp_exp.clone(),
        hp.clamp_shexp.clone(),
        clamp_form(arch),
    );
    let mut routed = RoutedExperts::new(expert_cache_bytes);
    let mut layers = Vec::with_capacity(hp.n_layer);
    let shape = MoeShape {
        n_embd: d,
        n_expert: hp.n_expert,
        n_ff_exp: hp.n_ff_exp,
        n_ff_shexp: hp.n_ff_exp * hp.n_expert_shared,
        bias_optional: false,
        latent: None,
    };
    let routing = Routing {
        n_expert_used: hp.n_expert_used,
        gating: GatingFunction::SqrtSoftplus,
        weight_norm: hp.weight_norm,
        scale: hp.expert_weights_scale,
        groups: (1, 1),
    };
    for il in 0..hp.n_layer {
        let r = Reader::block(file, il);
        let selection = if il < hp.n_hash_layers {
            Selection::ByToken(load_token_table(file, il, &hp)?)
        } else {
            Selection::Scored
        };
        let acts = (clamps.routed(il), clamps.dense(il));
        layers.push(Deepseek4Layer {
            hc_attn: r.hc_site("attn", d)?,
            attn_norm: r.vec("attn_norm", &[d])?.into(),
            attn: load_attention(&r, &hp, il)?,
            hc_ffn: r.hc_site("ffn", d)?,
            ffn_norm: r.vec("ffn_norm", &[d])?.into(),
            moe: load_moe(&r, il, &shape, selection, routing, acts, &mut routed)?,
        });
    }
    let mut moes: Vec<Option<&mut MoeWeights>> =
        layers.iter_mut().map(|l| Some(&mut l.moe.routed)).collect();
    // A sequence on the device reads the store's slots in place, so they are
    // the device's memory; `deepseek41` has none there.
    let host = match arch {
        DEEPSEEK4_ARCH => {
            drop(host);
            None
        }
        _ => Some(host),
    };
    routed.attach(file, &mut moes, GateAhead::Never("the DeepSeek-V4 engine"))?;
    let host = host.unwrap_or_else(HostScope::new);
    let weights = Deepseek4Weights {
        tok_embd: top.mat("token_embd", &[d, hp.n_vocab])?,
        layers,
        hc_head: if hp.lagged_gates {
            None
        } else {
            Some(HcHead {
                fun: top.mat("output_hc_fn", &[HC_MULT * d, HC_MULT])?,
                base: top.vec("output_hc_base", &[HC_MULT])?.into(),
                scale: top.vec("output_hc_scale", &[1])?[0],
            })
        },
        engram: engram
            .map(|e| load_engram(file, e, (HC_MULT, d), hp.rms_eps))
            .transpose()?,
        output_norm: top.vec("output_norm", &[d])?.into(),
        output: top.mat("output", &[d, hp.n_vocab])?,
    };
    crate::loader::assert_every_tensor_consumed(file)?;
    let engine = Deepseek4Engine {
        hp,
        weights,
        kv_dtype: KvDtype::F16,
        flash_attn: Default::default(),
        n_batch: super::graph::N_BATCH,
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

#[cfg(test)]
pub(in crate::models) mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;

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
        let t = trunk(&counted, DEEPSEEK4_ARCH).unwrap();
        assert_eq!((t.n_layers, t.n_mtp_blocks), (t.block_count, 0));
        let t = trunk(&open("deepseek4_mtp_tiny.gguf"), DEEPSEEK4_ARCH).unwrap();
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
            let edited = Edited {
                file: &file,
                edits: edits
                    .iter()
                    .map(|(k, v)| (format!("deepseek4.{k}"), v.clone()))
                    .collect(),
            };
            read_hparams(&edited, DEEPSEEK4_ARCH).map(|h| h.hp)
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
