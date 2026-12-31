//! `load_arch_hparams` and `load_arch_tensors` of `nemochonk.cpp`
//! (`:5-204`). Every header upstream throws on is refused here by name,
//! before a size in the file sizes an allocation.

use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::{HostScope, WeightMatrix};
use frink_gguf::{GgmlType, ShardedGguf, TensorSource};
use frink_moe::SelectionRule;

use super::attend::{Attention, Indexer, LayerNorm};
use super::gdp::{channels, Gdp, D_CONV, D_KEY, D_VALUE, UPDATES};
use super::moe::{LatentMoe, UpDown};
use super::streams::{Read, Site, Stored, Weights, N_STREAM};
use super::{
    Ffn, FfnBody, FfnKind, LayerKind, Mixer, NemochonkEngine, NemochonkHparams, NemochonkLayer,
    NemochonkWeights, NEMOCHONK_ARCH,
};
use crate::decoder::MoeWeights;
use crate::layer_shapes::read_u64_per_layer;
use crate::loader::required::{check_shape, refuse, req_f32, req_u64};
use crate::loader::routed_experts::{GateAhead, RoutedExperts};
use crate::loader::{load_f32_vec, load_weight_matrix, LoadError};
use crate::mtp_blocks::{note_mtp_blocks_skipped, trunk_layers, TrunkLayers};
use crate::norm::NormOp;
use crate::routed_batch::Latent;
use crate::routing_counts::RoutingCounts;

/// `LLAMA_EXPERT_GATING_FUNC_TYPE_SIGMOID`.
const GATING_SIGMOID: u64 = 2;
/// `ssm.group_count`'s bound (`:40`).
const MAX_GROUPS: usize = 256;
/// `INT64_MAX / sizeof(float)` (`:50`).
const MAX_ELEMENTS: u64 = i64::MAX as u64 / 4;

fn no(why: impl Into<String>) -> LoadError {
    refuse(NEMOCHONK_ARCH, why)
}

fn key(suffix: &str) -> String {
    format!("{NEMOCHONK_ARCH}.{suffix}")
}

/// `hparams.n_layer()`, refusing what `:63-65` and `:93-95` do.
fn trunk(file: &impl TensorSource) -> Result<TrunkLayers, LoadError> {
    let n_all = req_u64(file, &key("block_count"))? as usize;
    let trunk = trunk_layers(file, NEMOCHONK_ARCH, n_all)?;
    if trunk.n_mtp_blocks > 1 {
        return Err(no(format!(
            "`nextn_predict_layers` = {}: at most one MTP block is defined (nemochonk.cpp:63)",
            trunk.n_mtp_blocks
        )));
    }
    if trunk.n_mtp_blocks > 0 && file.find_tensor("blk.0.attn_norm.weight").is_none() {
        return Err(no(
            "the file holds the MTP head alone, which llama.cpp loads as a draft model \
             (nemochonk.cpp:94); drafting with it is not served",
        ));
    }
    Ok(trunk)
}

/// The fixed numbers of `:36-47`: the key, what the graph needs, and
/// what the file has.
fn fixed(file: &impl TensorSource, groups: usize) -> Result<(), LoadError> {
    for (name, want) in [
        ("ssm.state_size", D_KEY as u64),
        ("ssm.time_step_rank", groups as u64),
        ("ssm.inner_size", (D_VALUE * groups) as u64),
        ("ssm.conv_kernel", D_CONV as u64),
        ("hyper_connection.count", N_STREAM as u64),
        ("expert_gating_func", GATING_SIGMOID),
        ("expert_shared_count", 1),
    ] {
        let got = req_u64(file, &key(name))?;
        if got != want {
            return Err(no(format!(
                "`{name}` = {got}; the graph is defined for {want} (nemochonk.cpp:36-42)"
            )));
        }
    }
    Ok(())
}

/// `load_arch_hparams` after the common loader's reads of the keys this
/// graph uses.
pub(super) fn read_hparams(
    file: &impl TensorSource,
) -> Result<(NemochonkHparams, TrunkLayers), LoadError> {
    let count = |s: &str| req_u64(file, &key(s)).map(|v| v as usize);
    let per_layer =
        |s: &str, n: usize| read_u64_per_layer(file, &key(s), n).map(Option::unwrap_or_default);
    let trunk = trunk(file)?;
    let n_all = trunk.block_count;

    let selection = match file.metadata_str(&key("router_bias_space")) {
        Some("score") => SelectionRule::BiasAfterGating,
        Some("logit") => SelectionRule::BiasBeforeGating,
        Some(other) => {
            return Err(no(format!(
                "`router_bias_space` = \"{other}\"; only \"score\" and \"logit\" are defined \
                 (nemochonk.cpp:31)"
            )))
        }
        None => return Err(LoadError::MissingHparam(key("router_bias_space"))),
    };
    let groups = count("ssm.group_count")?;
    if groups == 0 || groups > MAX_GROUPS {
        return Err(no(format!(
            "`ssm.group_count` = {groups}, outside 1..={MAX_GROUPS} (nemochonk.cpp:37)"
        )));
    }
    fixed(file, groups)?;

    let n_embd = count("embedding_length")?;
    if n_embd == 0 || n_embd > i32::MAX as usize {
        return Err(no(format!("`embedding_length` = {n_embd} is not a width")));
    }
    let max_width = (i32::MAX as u64).min(MAX_ELEMENTS / n_embd as u64) as usize;
    // `heads` of `width` each, whose product is a tensor's width.
    let heads_fit = |what: &str, heads: usize, width: usize| {
        if heads == 0 || width == 0 || heads > max_width / width {
            return Err(no(format!(
                "{what}: {heads} heads of {width} are not usable dimensions \
                 (nemochonk.cpp:52-61)"
            )));
        }
        Ok(())
    };
    let index_heads = count("attention.indexer.head_count")?;
    let index_head_dim = count("attention.indexer.key_length")?;
    heads_fit("`attention.indexer`", index_heads, index_head_dim)?;
    let index_top_k = count("attention.indexer.top_k")?;
    if index_top_k == 0 {
        return Err(no("`attention.indexer.top_k` = 0 (nemochonk.cpp:42)"));
    }

    let heads = per_layer("attention.head_count", n_all)?;
    let n_head = *heads
        .first()
        .ok_or_else(|| LoadError::MissingHparam(key("attention.head_count")))?
        as usize;
    let width_of = |s: &str| {
        file.metadata_u64(&key(s))
            .map_or(n_embd / n_head.max(1), |v| v as usize)
    };
    let head_dim = width_of("attention.key_length");
    heads_fit("`attention.head_count`", n_head, head_dim)?;
    let value_length = width_of("attention.value_length");
    if value_length != head_dim {
        return Err(no(format!(
            "`attention.key_length` {head_dim} and `value_length` {value_length} differ \
             (nemochonk.cpp:59)"
        )));
    }
    // An absent `head_count_kv` is `head_count` in every layer.
    let kv_heads = match per_layer("attention.head_count_kv", n_all)? {
        kv if kv.is_empty() => heads.clone(),
        kv => kv,
    };
    let zeros = |v: Vec<u64>| if v.is_empty() { vec![0; n_all] } else { v };
    let n_ff = zeros(per_layer("feed_forward_length", n_all)?);
    let n_ff_exp = per_layer("expert_feed_forward_length", n_all)?;
    if n_ff_exp.is_empty() {
        return Err(LoadError::MissingHparam(key("expert_feed_forward_length")));
    }
    let experts = crate::expert_counts::read_expert_counts(file, NEMOCHONK_ARCH, n_all)?;
    if experts.n_expert_groups > 1 {
        return Err(no("grouped expert routing is not served"));
    }
    let n_expert = experts.n_expert as usize;
    let latent = count("moe_latent_size")?;

    let mut layers = Vec::with_capacity(n_all);
    for il in 0..n_all {
        let recurrent = kv_heads[il] == 0;
        let (ff, ff_exp) = (n_ff[il] as usize, n_ff_exp[il] as usize);
        if il >= trunk.n_layers && (recurrent || ff_exp == 0 || ff != 0) {
            return Err(no(format!(
                "block {il} is the MTP block and must be attention with experts \
                 (nemochonk.cpp:68)"
            )));
        }
        if !recurrent && (kv_heads[il] != 1 || heads[il] as usize != n_head) {
            return Err(no(format!(
                "layer {il} has {} heads over {} KV heads: attention is {n_head} heads over one \
                 (nemochonk.cpp:71)",
                heads[il], kv_heads[il]
            )));
        }
        if ff > max_width {
            return Err(no(format!("`feed_forward_length` {ff} of layer {il}")));
        }
        let ffn = if ff_exp > 0 {
            let used = experts.used_per_layer[il] as usize;
            if used == 0 || used > n_expert {
                return Err(no(format!(
                    "`expert_used_count` {used} of {n_expert} in layer {il} (nemochonk.cpp:77)"
                )));
            }
            if latent == 0
                || latent > max_width
                || ff_exp > max_width
                || ff_exp as u64 > MAX_ELEMENTS / latent as u64 / n_expert as u64
            {
                return Err(no(format!(
                    "experts of `expert_feed_forward_length` {ff_exp} over `moe_latent_size` \
                     {latent} in layer {il} (nemochonk.cpp:80)"
                )));
            }
            FfnKind::Experts {
                width: ff_exp,
                used,
            }
        } else if ff > 0 {
            FfnKind::Dense { width: ff }
        } else {
            FfnKind::None
        };
        layers.push(LayerKind { recurrent, ffn });
    }
    layers.truncate(trunk.n_layers);

    let hp = NemochonkHparams {
        n_layer: trunk.n_layers,
        n_embd,
        n_vocab: file
            .find_tensor("token_embd.weight")
            .and_then(|t| t.shape.get(1).copied())
            .unwrap_or(0) as usize,
        rms_eps: req_f32(file, &key("attention.layer_norm_rms_epsilon"))?,
        norm_eps: req_f32(file, &key("attention.layer_norm_epsilon"))?,
        n_head,
        head_dim,
        index_heads,
        index_head_dim,
        index_top_k,
        groups,
        decay_min: file.metadata_f32(&key("ssm.decay_min")).unwrap_or(0.0),
        latent,
        n_expert,
        selection,
        expert_weights_norm: file
            .metadata_bool(&key("expert_weights_norm"))
            .ok_or_else(|| LoadError::MissingHparam(key("expert_weights_norm")))?,
        expert_weights_scale: req_f32(file, &key("expert_weights_scale"))?,
        layers,
    };
    Ok((hp, trunk))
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

    /// The values of `name`, its suffix included, and their stored type,
    /// one of `types`. Another is refused: ggml's answer depends on it.
    fn typed(
        &self,
        name: &str,
        dims: &[usize],
        types: &[GgmlType],
    ) -> Result<(Vec<f32>, GgmlType), LoadError> {
        let name = format!("{}{name}", self.prefix);
        check_shape(self.file, &name, dims)?;
        match self.file.find_tensor(&name).map(|t| t.dtype) {
            Some(t) if !types.contains(&t) => Err(LoadError::UnsupportedDtype(name, t)),
            t => Ok((load_f32_vec(self.file, &name)?, t.unwrap_or(GgmlType::F32))),
        }
    }

    /// A tensor the graph multiplies or adds element by element, or
    /// convolves with. The pin has no kernel for an F32 operand beside
    /// anything but F32 there (`binary_op`, `ggml_ssm_conv`).
    fn vec(&self, name: &str, dims: &[usize]) -> Result<Vec<f32>, LoadError> {
        Ok(self.typed(name, dims, &[GgmlType::F32])?.0)
    }

    /// A matrix over the streams, which `ggml_mul_mat` takes in the type
    /// the file stores.
    fn over_streams<const R: usize>(
        &self,
        name: &str,
        dims: &[usize],
    ) -> Result<Weights<R>, LoadError> {
        let types = [GgmlType::F32, GgmlType::BF16];
        let (v, dtype) = self.typed(&format!("{name}.weight"), dims, &types)?;
        Ok(Weights {
            rows: std::array::from_fn(|r| std::array::from_fn(|s| v[r * N_STREAM + s])),
            stored: if dtype == GgmlType::BF16 {
                Stored::Bf16
            } else {
                Stored::F32
            },
        })
    }

    /// `weights` and the RMS norm after the read.
    fn read(&self, weights: &str, norm: &str, n_embd: usize) -> Result<Read, LoadError> {
        Ok(Read {
            weights: self.over_streams(weights, &[N_STREAM])?,
            norm: self.vec(&format!("{norm}.weight"), &[n_embd])?,
        })
    }

    /// `hc_{site}_{read,write,mix}` and `{site}_norm`.
    fn site(&self, site: &str, n_embd: usize) -> Result<Site, LoadError> {
        Ok(Site {
            read: self.read(&format!("hc_{site}_read"), &format!("{site}_norm"), n_embd)?,
            write: self.over_streams(&format!("hc_{site}_write"), &[N_STREAM])?,
            mix: self.over_streams(&format!("hc_{site}_mix"), &[N_STREAM, N_STREAM])?,
        })
    }

    fn layer_norm(&self, name: &str, width: usize) -> Result<LayerNorm, LoadError> {
        Ok(LayerNorm {
            weight: self.vec(&format!("{name}.weight"), &[width])?,
            bias: self.vec(&format!("{name}.bias"), &[width])?,
        })
    }

    fn up_down(&self, suffix: &str, d: usize, width: usize) -> Result<UpDown, LoadError> {
        Ok(UpDown {
            up: self.mat(&format!("ffn_up{suffix}"), &[d, width])?,
            down: self.mat(&format!("ffn_down{suffix}"), &[width, d])?,
        })
    }
}

fn load_gdp(r: &Reader<'_>, hp: &NemochonkHparams) -> Result<Gdp, LoadError> {
    let (d, h) = (hp.n_embd, hp.groups);
    let inner = h * D_VALUE;
    Ok(Gdp {
        wq: r.mat("attn_q", &[d, h * D_KEY])?,
        wk: r.mat("attn_k", &[d, UPDATES * h * D_KEY])?,
        wv: r.mat("attn_v", &[d, UPDATES * inner])?,
        wo: r.mat("attn_output", &[inner, d])?,
        gate: r.mat("attn_gate", &[d, inner])?,
        conv: r.vec("ssm_conv1d.weight", &[D_CONV, channels(h)])?,
        alpha: r.mat("ssm_alpha", &[d, h])?,
        beta: r.mat("ssm_beta", &[d, UPDATES * h])?,
        a: r.vec("ssm_a.weight", &[h])?,
        dt_bias: r.vec("ssm_dt.bias", &[h])?,
        norm: NormOp::RmsGrouped {
            weight: r.vec("ssm_norm.weight", &[inner])?.into(),
            groups: h,
        },
    })
}

fn load_attention(r: &Reader<'_>, hp: &NemochonkHparams) -> Result<Attention, LoadError> {
    let (d, hd) = (hp.n_embd, hp.head_dim);
    let (ih, id) = (hp.index_heads, hp.index_head_dim);
    Ok(Attention {
        wq: r.mat("attn_q", &[d, hd * hp.n_head])?,
        wk: r.mat("attn_k", &[d, hd])?,
        wv: r.mat("attn_v", &[d, hd])?,
        wo: r.mat("attn_output", &[hd * hp.n_head, d])?,
        indexer: Indexer {
            q_norm: r.layer_norm("indexer.q_norm", d)?,
            k_norm: r.layer_norm("indexer.k_norm", id)?,
            wq: r.mat("indexer.attn_q_b", &[d, id * ih])?,
            wk: r.mat("indexer.attn_k", &[d, id])?,
            proj: r.mat("indexer.proj", &[d, ih])?,
        },
    })
}

fn load_moe(
    r: &Reader<'_>,
    il: usize,
    hp: &NemochonkHparams,
    (width, used): (usize, usize),
    routed: &mut RoutedExperts,
) -> Result<LatentMoe, LoadError> {
    let (d, latent, ne) = (hp.n_embd, hp.latent, hp.n_expert);
    let [up, down] = ["up", "down"].map(|s| format!("blk.{il}.ffn_{s}_exps.weight"));
    check_shape(r.file, &up, &[latent, width, ne])?;
    check_shape(r.file, &down, &[width, latent, ne])?;
    Ok(LatentMoe {
        routed: MoeWeights {
            router: r.mat("ffn_gate_inp", &[d, ne])?,
            // Ungated: `up` stands in for the gate and is held once.
            experts: routed.load_layer(r.file, il, [&up, &up, &down], ne)?,
            // Everything around the routed experts is `LatentMoe`'s.
            shared_experts: Vec::new(),
            shared_expert_gate: None,
            norm_weight: NormOp::None,
            exp_probs_bias: Some(r.vec("exp_probs_b.bias", &[ne])?),
            ffn_sub_norm: None,
            dense_bias: None,
            exps_norm: None,
            latent: None,
            expert_norms: None,
            chunk: None,
            parallel_sum_scale: None,
            parallel: None,
            activation_counts: RoutingCounts::new(ne, used).into(),
            #[cfg(feature = "metal")]
            packed_q4: Default::default(),
        },
        used,
        latent: Latent {
            down: r.mat("ffn_latent_down", &[d, latent])?,
            norm: Some((
                r.vec("ffn_routed_norm.weight", &[latent])?.into(),
                hp.rms_eps,
            )),
            up: r.mat("ffn_latent_up", &[latent, d])?,
        },
        shared: r.up_down("_shexp", d, width)?,
    })
}

/// Reads a `nemochonk` file into its engine, its experts streamed
/// through a store of `expert_cache_bytes` when given.
pub fn load_nemochonk_engine(
    file: &ShardedGguf,
    expert_cache_bytes: Option<u64>,
) -> Result<NemochonkEngine, LoadError> {
    let arch = file.metadata_str("general.architecture").unwrap_or("");
    if arch != NEMOCHONK_ARCH {
        return Err(LoadError::UnsupportedArchitecture(arch.to_string()));
    }
    // The engine runs on the host in every build; held here too, so that
    // the expert store's slots are host memory.
    let _host = HostScope::new();
    let (hp, trunk) = read_hparams(file)?;
    note_mtp_blocks_skipped(file, &trunk);
    let d = hp.n_embd;
    let mut routed = RoutedExperts::new(expert_cache_bytes);
    let mut layers = Vec::with_capacity(hp.n_layer);
    for (il, kind) in hp.layers.iter().enumerate() {
        let r = Reader {
            file,
            prefix: format!("blk.{il}."),
        };
        let site = r.site("attn", d)?;
        let mixer = if kind.recurrent {
            Mixer::Gdp(load_gdp(&r, &hp)?)
        } else {
            Mixer::Attention(load_attention(&r, &hp)?)
        };
        let body = match kind.ffn {
            FfnKind::None => None,
            FfnKind::Dense { width } => Some(FfnBody::Dense(r.up_down("", d, width)?)),
            FfnKind::Experts { width, used } => Some(FfnBody::Experts {
                shortcut: r.read("hc_moe_read", "ffn_pre_exp_norm", d)?,
                moe: Box::new(load_moe(&r, il, &hp, (width, used), &mut routed)?),
            }),
        };
        let ffn = match body {
            Some(body) => Some(Ffn {
                site: r.site("ffn", d)?,
                body,
            }),
            None => None,
        };
        layers.push(NemochonkLayer { site, mixer, ffn });
    }
    let mut moes: Vec<Option<&mut MoeWeights>> = layers
        .iter_mut()
        .map(|l| match &mut l.ffn {
            Some(Ffn {
                body: FfnBody::Experts { moe, .. },
                ..
            }) => Some(&mut moe.routed),
            _ => None,
        })
        .collect();
    routed.attach(file, &mut moes, GateAhead::Never("the NemoChonk engine"))?;
    let top = Reader {
        file,
        prefix: String::new(),
    };
    let weights = NemochonkWeights {
        tok_embd: top.mat("token_embd", &[d, hp.n_vocab])?,
        layers,
        head: top.read("hc_head_read", "output_norm", d)?,
        output: top.mat("output", &[d, hp.n_vocab])?,
    };
    crate::loader::assert_every_tensor_consumed(file)?;
    let engine = NemochonkEngine {
        hp,
        weights,
        kv_dtype: KvDtype::F16,
        flash_attn: Default::default(),
    };
    engine.probe_kernels();
    frink_core::kernel_registry::seal_or_error()
        .map_err(|e| LoadError::StrictKernels(e.to_string()))?;
    Ok(engine)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loader::required::testing::Edited;
    use frink_gguf::GgufValue::{self, Array, String as Str, I32, U32};

    fn open(name: &str) -> ShardedGguf {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        ShardedGguf::open(format!("{dir}/{name}.gguf")).unwrap()
    }

    fn read(
        file: &ShardedGguf,
        edits: &[(&str, Option<GgufValue>)],
    ) -> Result<NemochonkHparams, LoadError> {
        let edits = edits
            .iter()
            .map(|(k, v)| (key(k), v.clone()))
            .collect::<Vec<_>>();
        read_hparams(&Edited { file, edits }).map(|(hp, _)| hp)
    }

    #[test]
    fn the_fixtures_header_reads_as_it_was_written() {
        let hp = read(&open("nemochonk_tiny"), &[]).unwrap();
        let kinds = |r, f| LayerKind {
            recurrent: r,
            ffn: f,
        };
        assert_eq!(
            hp.layers,
            [
                kinds(true, FfnKind::Dense { width: 96 }),
                kinds(false, FfnKind::Experts { width: 64, used: 2 }),
                kinds(true, FfnKind::None),
                kinds(true, FfnKind::Experts { width: 32, used: 3 }),
                kinds(false, FfnKind::Dense { width: 96 }),
            ]
        );
        assert_eq!(hp.selection, SelectionRule::BiasAfterGating);
        let logit = read(&open("nemochonk_logit_tiny"), &[]).unwrap();
        assert_eq!(logit.selection, SelectionRule::BiasBeforeGating);
        // Optional, and then it clamps nothing.
        let free = read(&open("nemochonk_tiny"), &[("ssm.decay_min", None)]).unwrap();
        assert_eq!(free.decay_min, 0.0);
        // A layer that states both widths routes (`:167`).
        let both = Some(Array([96, 64, 0, 64, 96].map(U32).to_vec()));
        let hp = read(&open("nemochonk_tiny"), &[("feed_forward_length", both)]).unwrap();
        assert_eq!(hp.layers[1].ffn, FfnKind::Experts { width: 64, used: 2 });
    }

    /// The fixture with `tensor` declared `dtype`. Only a type no wider
    /// than the stored one: the bytes stay where they are.
    fn retyped(tensor: &str, dtype: u32) -> Result<NemochonkEngine, LoadError> {
        let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
        let mut bytes = std::fs::read(format!("{dir}/nemochonk_tiny.gguf")).unwrap();
        let name = tensor.as_bytes();
        let entry = [&(name.len() as u64).to_le_bytes(), name].concat();
        let at = bytes
            .windows(entry.len())
            .position(|w| w == entry)
            .expect("the fixture has the tensor")
            + entry.len();
        let dims = u32::from_le_bytes(bytes[at..at + 4].try_into().unwrap()) as usize;
        let at = at + 4 + dims * 8;
        assert_eq!(bytes[at..at + 4], 0u32.to_le_bytes(), "stored as F32");
        bytes[at..at + 4].copy_from_slice(&dtype.to_le_bytes());
        let path = std::env::temp_dir().join(format!(
            "frink_nemochonk_{}_{tensor}_{dtype}.gguf",
            std::process::id()
        ));
        std::fs::write(&path, bytes).unwrap();
        let loaded = ShardedGguf::open(&path)
            .map_err(LoadError::from)
            .and_then(|file| load_nemochonk_engine(&file, None));
        std::fs::remove_file(&path).unwrap();
        loaded
    }

    /// ggml multiplies by a tensor in the type the file stores, so a type
    /// whose product is not reproduced is refused, not widened: a stream
    /// matrix is F32 or BF16, an elementwise operand F32.
    #[test]
    fn a_stored_type_the_graph_does_not_reproduce_is_refused_by_name() {
        const F16: u32 = 1;
        const BF16: u32 = 30;
        for (tensor, dtype) in [
            ("blk.0.hc_attn_mix.weight", F16),
            ("blk.0.hc_attn_write.weight", F16),
            ("hc_head_read.weight", F16),
            ("blk.0.attn_norm.weight", BF16),
            ("blk.0.ssm_conv1d.weight", BF16),
            ("blk.0.ssm_a.weight", BF16),
            ("blk.1.indexer.k_norm.bias", BF16),
            ("blk.1.exp_probs_b.bias", BF16),
        ] {
            let Err(LoadError::UnsupportedDtype(name, _)) = retyped(tensor, dtype) else {
                panic!("{tensor} as type {dtype} is not refused by its type");
            };
            assert_eq!(name, tensor);
        }
        for tensor in ["blk.0.hc_attn_mix.weight", "blk.1.hc_moe_read.weight"] {
            assert!(retyped(tensor, BF16).is_ok(), "{tensor} as BF16 loads");
        }
    }

    /// Every throw of `load_arch_hparams`, by the name of what is wrong.
    #[test]
    fn a_header_llama_cpp_throws_on_is_refused_by_name() {
        let file = open("nemochonk_tiny");
        let list = |v: [u32; 5]| Some(Array(v.map(U32).to_vec()));
        let n = |v: u32| Some(U32(v));
        let huge = n(u32::MAX);
        for (name, value, says) in [
            (
                "router_bias_space",
                Some(Str("rank".into())),
                "router_bias_space",
            ),
            ("router_bias_space", None, "router_bias_space"),
            ("ssm.state_size", n(64), "ssm.state_size"),
            ("ssm.time_step_rank", n(3), "ssm.time_step_rank"),
            ("ssm.group_count", n(0), "ssm.group_count"),
            ("ssm.group_count", n(257), "ssm.group_count"),
            ("ssm.inner_size", n(64), "ssm.inner_size"),
            ("ssm.conv_kernel", n(3), "ssm.conv_kernel"),
            ("hyper_connection.count", n(4), "hyper_connection.count"),
            ("expert_gating_func", n(1), "expert_gating_func"),
            ("expert_shared_count", n(2), "expert_shared_count"),
            ("attention.indexer.top_k", n(0), "indexer.top_k"),
            ("embedding_length", n(0), "embedding_length"),
            ("embedding_length", huge.clone(), "embedding_length"),
            ("attention.indexer.head_count", n(0), "attention.indexer"),
            (
                "attention.indexer.key_length",
                huge.clone(),
                "attention.indexer",
            ),
            ("attention.head_count", n(0), "attention.head_count"),
            ("attention.key_length", huge.clone(), "attention.head_count"),
            ("attention.value_length", n(16), "value_length"),
            (
                "attention.head_count",
                list([2, 4, 2, 2, 2]),
                "layer 1 has 4 heads",
            ),
            (
                "attention.head_count_kv",
                list([0, 2, 0, 0, 1]),
                "over 2 KV heads",
            ),
            ("attention.head_count_kv", None, "over 2 KV heads"),
            (
                "feed_forward_length",
                list([u32::MAX, 0, 0, 0, 96]),
                "feed_forward_length",
            ),
            (
                "expert_used_count",
                list([0, 0, 0, 3, 0]),
                "expert_used_count",
            ),
            (
                "expert_used_count",
                list([0, 7, 0, 3, 0]),
                "expert_used_count",
            ),
            ("moe_latent_size", n(0), "moe_latent_size"),
            ("moe_latent_size", huge.clone(), "moe_latent_size"),
            (
                "expert_feed_forward_length",
                list([0, u32::MAX, 0, 32, 0]),
                "expert_feed_forward_length",
            ),
            (
                "expert_feed_forward_length",
                None,
                "expert_feed_forward_length",
            ),
            (
                "expert_feed_forward_length",
                Some(Array(vec![I32(64); 3])),
                "array of 3",
            ),
            ("expert_group_count", n(2), "expert_group"),
            ("block_count", huge, "block_count"),
            ("nextn_predict_layers", n(2), "nextn_predict_layers"),
            ("nextn_predict_layers", n(5), "nextn_predict_layers"),
            // Dense where the MTP block must route.
            ("nextn_predict_layers", n(1), "MTP block"),
        ] {
            let Err(err) = read(&file, &[(name, value.clone())]) else {
                panic!("{name} = {value:?} must be refused");
            };
            let err = err.to_string();
            assert!(err.contains(says), "{name} = {value:?}: {err}");
        }
    }

    /// A file of the MTP block alone is a draft model upstream.
    #[test]
    fn an_mtp_head_on_its_own_is_refused() {
        struct Headless<'a>(&'a ShardedGguf);
        impl TensorSource for Headless<'_> {
            fn metadata(&self, key: &str) -> Option<&GgufValue> {
                TensorSource::metadata(self.0, key)
            }
            fn find_tensor(&self, name: &str) -> Option<&frink_gguf::TensorInfo> {
                let trunk = (0..5).any(|i| name.starts_with(&format!("blk.{i}.")));
                (!trunk).then(|| TensorSource::find_tensor(self.0, name))?
            }
            fn tensor_bytes(&self, name: &str) -> Result<&[u8], frink_gguf::GgufError> {
                TensorSource::tensor_bytes(self.0, name)
            }
            fn tensor_mapped_range(
                &self,
                name: &str,
            ) -> Result<
                (
                    std::sync::Arc<frink_gguf::MmapHandle>,
                    std::ops::Range<usize>,
                ),
                frink_gguf::GgufError,
            > {
                TensorSource::tensor_mapped_range(self.0, name)
            }
        }
        let file = open("nemochonk_mtp_tiny");
        assert_eq!(read_hparams(&file).unwrap().1.n_mtp_blocks, 1);
        let err = read_hparams(&Headless(&file)).err().unwrap().to_string();
        assert!(err.contains("draft model"), "{err}");
    }

    /// The store reads an ungated expert's `up` once: a slot is the two
    /// tensors' bytes.
    #[test]
    fn a_stored_ungated_expert_is_held_once() {
        let file = open("nemochonk_mxfp4_tiny");
        let engine = load_nemochonk_engine(&file, Some(1 << 20)).unwrap();
        let Some(Ffn {
            body: FfnBody::Experts { moe, .. },
            ..
        }) = &engine.weights.layers[1].ffn
        else {
            panic!("layer 1 routes")
        };
        // 64 x 64 up and down, 17 bytes for 32 weights.
        assert_eq!(moe.routed.expert_bytes(0), 2 * 64 * 64 / 32 * 17);
    }
}
