//! `load_arch_hparams` and `load_arch_tensors` of `metis16.cpp` (`:5-166`),
//! and the refusals: every throw of that file, and the forms this engine does
//! not have, each by name.

use std::sync::Arc;

use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::HostScope;
use frink_gguf::{ShardedGguf, TensorSource};

use super::memory::{Affine, Continuation, DepthMemory, Joined};
use super::mixer::{Attention, Mixer};
use super::moe::FeatureMoe;
use super::{LayerKind, Metis16Engine, Metis16Hparams, Metis16Layer, Metis16Weights, METIS16_ARCH};
use crate::decoder::MoeWeights;
use crate::host_attention::Heads;
use crate::layer_shapes::read_u64_per_layer;
use crate::learned_streams::{Read, Site, Stored, Weights};
use crate::loader::required::{check_shape, refuse, req_f32, req_u64};
use crate::loader::routed_experts::{GateAhead, RoutedExperts};
use crate::loader::LoadError;
use crate::mamba2::Mamba2;
use crate::models::deepseek4::load::Reader;
use crate::norm::NormOp;
use crate::routed_batch::Latent;
use crate::routing_counts::RoutingCounts;

fn no(why: impl Into<String>) -> LoadError {
    refuse(METIS16_ARCH, why)
}

fn key(name: &str) -> String {
    format!("{METIS16_ARCH}.{name}")
}

/// A required count that must not be 0.
fn count(file: &impl TensorSource, name: &str) -> Result<usize, LoadError> {
    match req_u64(file, &key(name))? {
        0 => Err(no(format!("`{name}` is 0"))),
        v => Ok(v as usize),
    }
}

/// `load_arch_hparams` after the common loader's reads of the keys this
/// graph uses. No rotation: the architecture has none
/// (`llama_model_rope_type`), so the rope keys are dead.
pub(super) fn read_hparams(file: &impl TensorSource) -> Result<Metis16Hparams, LoadError> {
    // `LLAMA_MAX_LAYERS`.
    const MAX_LAYERS: usize = 512;
    let n_slot = count(file, "block_count")?;
    if n_slot > MAX_LAYERS {
        return Err(no(format!(
            "`block_count` = {n_slot}: llama.cpp has room for {MAX_LAYERS} layers, those of \
             every pass counted"
        )));
    }
    if file.metadata("prism.hadamard.version").is_some() {
        return Err(no("folded weights (`prism.hadamard`) are not served"));
    }
    let n_pass = req_u64(file, &key("metis.pass_count"))? as usize;
    if n_pass < 1 || !n_slot.is_multiple_of(n_pass) {
        return Err(no(format!(
            "`block_count` = {n_slot} does not split into `metis.pass_count` = {n_pass} passes \
             (metis16.cpp:32-34)"
        )));
    }
    let n_layer = n_slot / n_pass;
    let n_embd = count(file, "embedding_length")?;
    let per_layer = |name: &str| read_u64_per_layer(file, &key(name), n_slot);

    let name = "attention.head_count";
    let heads = per_layer(name)?.ok_or_else(|| LoadError::MissingHparam(key(name)))?;
    let n_head = heads[0] as usize;
    if n_head == 0 || heads.iter().any(|&h| h != heads[0]) {
        return Err(no(format!(
            "`{name}` must be one count above 0 for every layer, and is {heads:?}"
        )));
    }
    // Absent, `head_count_kv` is `head_count`.
    let kv = per_layer("attention.head_count_kv")?.unwrap_or(heads);
    for (il, n) in kv.iter().enumerate() {
        if *n != kv[il % n_layer] {
            return Err(no(format!(
                "`attention.head_count_kv`: layer {il} does not repeat the layout of layer {} \
                 (metis16.cpp:39-41)",
                il % n_layer
            )));
        }
        if *n > 0 && !(n_head as u64).is_multiple_of(*n) {
            return Err(no(format!(
                "`attention.head_count` = {n_head} does not share layer {il}'s {n} K/V heads \
                 evenly"
            )));
        }
    }
    if kv.iter().all(|&n| n == 0) {
        return Err(no(
            "`attention.head_count_kv` is 0 throughout: at least one attention layer is \
             required (metis16.cpp:45-47)",
        ));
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
             width: the fused projection is cut by the first (metis16.cpp:137)"
        )));
    }

    let experts = crate::expert_counts::read_expert_counts(file, METIS16_ARCH, n_slot)?;
    if experts.n_expert == 0 {
        return Err(no("`expert_count` is 0: every layer routes"));
    }
    let name = "expert_feed_forward_length";
    let n_ff_exp = per_layer(name)?.ok_or_else(|| LoadError::MissingHparam(key(name)))?;
    if n_ff_exp[..n_layer].contains(&0) {
        return Err(no(format!("`{name}` is 0")));
    }
    let layers = kv.iter().zip(&n_ff_exp).take(n_layer);
    let rms_eps = req_f32(file, &key("attention.layer_norm_rms_epsilon"))?;
    // `build_mamba2_layer` falls back to the common epsilon.
    let ssm_eps = match req_f32(file, &key("ssm.norm_epsilon"))? {
        e if e > 0.0 => e,
        _ => rms_eps,
    };
    let cont_limit = req_f32(file, &key("metis.continuation_logit_limit"))?;
    if cont_limit.is_nan() || cont_limit < 0.0 {
        return Err(no(format!(
            "`metis.continuation_logit_limit` = {cont_limit}: a value is held within it on \
             either side of 0"
        )));
    }
    Ok(Metis16Hparams {
        layers: layers
            .map(|(&n_kv, &n_ff_exp)| LayerKind {
                n_kv: n_kv as usize,
                n_ff_exp: n_ff_exp as usize,
            })
            .collect(),
        n_pass,
        n_stream: count(file, "hyper_connection.count")?,
        n_embd,
        n_vocab: file
            .find_tensor("token_embd.weight")
            .and_then(|t| t.shape.get(1).copied())
            .unwrap_or(0) as usize,
        n_head,
        head_dim,
        rms_eps,
        ssm_eps,
        n_expert: experts.n_expert as usize,
        n_used: experts.uniform_used(METIS16_ARCH)? as usize,
        n_ff_shexp: count(file, "expert_shared_feed_forward_length")?,
        n_latent: count(file, "moe_latent_size")?,
        n_mem: count(file, "metis.memory_length")?,
        n_route: count(file, "metis.route_length")?,
        lora_rank: count(file, "attention.pass_lora_rank")?,
        cont_limit,
    })
}

/// `hc_{site}_{read,write,mix}`, a table a pass, and `{site}_norm`. The
/// converter and `llama-quantize` both keep the tables F32.
fn load_sites(r: &Reader<'_>, hp: &Metis16Hparams, site: &str) -> Result<Vec<Site>, LoadError> {
    let (s, p) = (hp.n_stream, hp.n_pass);
    let norm: Arc<[f32]> = r.f32s(&format!("{site}_norm"), &[hp.n_embd])?.into();
    let read = r.f32s(&format!("hc_{site}_read"), &[s, p])?;
    let write = r.f32s(&format!("hc_{site}_write"), &[s, p])?;
    let mix = r.f32s(&format!("hc_{site}_mix"), &[s, s, p])?;
    let of = |rows: &[f32]| Weights::new(rows.to_vec(), s, Stored::F32);
    let passes = read
        .chunks_exact(s)
        .zip(write.chunks_exact(s))
        .zip(mix.chunks_exact(s * s));
    Ok(passes
        .map(|((read, write), mix)| Site {
            read: Read {
                weights: of(read),
                norm: norm.clone(),
            },
            write: of(write),
            mix: of(mix),
        })
        .collect())
}

fn load_attention(r: &Reader<'_>, hp: &Metis16Hparams, n_kv: usize) -> Result<Mixer, LoadError> {
    let (d, hd) = (hp.n_embd, hp.head_dim);
    let n_qkv = hd * (hp.n_head + 2 * n_kv);
    Ok(Mixer::Attention(Box::new(Attention {
        heads: Heads {
            n_head: hp.n_head,
            n_kv,
            head_dim: hd,
        },
        qkv: r.mat("attn_qkv", &[d, n_qkv])?,
        lora_down: r.mat("attn_pass_lora_down", &[d, hp.lora_rank])?,
        lora_up: r.mat("attn_pass_lora_up", &[hp.lora_rank, n_qkv])?,
        gates: r.f32s("attn_pass_gate", &[hp.n_pass])?,
        out: r.mat("attn_output", &[hd * hp.n_head, d])?,
    })))
}

fn load_moe(
    r: &Reader<'_>,
    file: &ShardedGguf,
    il: usize,
    hp: &Metis16Hparams,
    routed: &mut RoutedExperts,
) -> Result<FeatureMoe, LoadError> {
    let (d, z, ne, ff) = (hp.n_embd, hp.n_latent, hp.n_expert, hp.layers[il].n_ff_exp);
    let gate_up = format!("blk.{il}.ffn_gate_up_exps.weight");
    let down = format!("blk.{il}.ffn_down_exps.weight");
    check_shape(file, &gate_up, &[z, 2 * ff, ne])?;
    check_shape(file, &down, &[ff, z, ne])?;
    Ok(FeatureMoe {
        router_b: r.named("ffn_gate_inp.bias", &[ne])?.into(),
        used: hp.n_used,
        latent: Latent {
            down: r.mat("ffn_latent_down", &[d, z])?,
            norm: None,
            up: r.mat("ffn_latent_up", &[z, d])?,
        },
        shared: [
            r.mat("ffn_gate_shexp", &[z, hp.n_ff_shexp])?,
            r.mat("ffn_up_shexp", &[z, hp.n_ff_shexp])?,
            r.mat("ffn_down_shexp", &[hp.n_ff_shexp, z])?,
        ],
        identity: r.vec("ffn_exp_embd", &[hp.n_route, ne])?.into(),
        routed: MoeWeights {
            router: r.mat("ffn_gate_inp", &[z + hp.n_route, ne])?,
            experts: routed.load_fused_layer(file, il, [&gate_up, &down], ne)?,
            shared_experts: Vec::new(),
            shared_expert_gate: None,
            // `ffn_norm` runs with the read of the streams.
            norm_weight: NormOp::None,
            exp_probs_bias: Some(r.named("exp_probs_b.bias", &[ne])?),
            ffn_sub_norm: None,
            dense_bias: None,
            exps_norm: None,
            latent: None,
            expert_norms: None,
            chunk: None,
            parallel_sum_scale: None,
            parallel: None,
            activation_counts: RoutingCounts::new(ne, hp.n_used).into(),
            #[cfg(feature = "metal")]
            packed_q4: Default::default(),
        },
    })
}

/// `{name}.weight` and `{name}.bias`.
fn affine(top: &Reader<'_>, name: &str, cols: usize, rows: usize) -> Result<Affine, LoadError> {
    Ok(Affine {
        w: top.mat(name, &[cols, rows])?,
        b: top.named(&format!("{name}.bias"), &[rows])?.into(),
    })
}

/// `{base}_{state,retr,diff,<last>}.weight` and `{base}.bias`.
fn joined(
    top: &Reader<'_>,
    base: &str,
    last: &str,
    hp: &Metis16Hparams,
) -> Result<Joined, LoadError> {
    let part = |name: &str, cols: usize| top.mat(&format!("{base}_{name}"), &[cols, hp.n_route]);
    Ok(Joined {
        parts: [
            part("state", hp.n_embd)?,
            part("retr", hp.n_embd)?,
            part("diff", hp.n_embd)?,
            part(last, hp.n_route)?,
        ],
        b: top.named(&format!("{base}.bias"), &[hp.n_route])?.into(),
    })
}

fn load_memory(top: &Reader<'_>, hp: &Metis16Hparams) -> Result<DepthMemory, LoadError> {
    let (d, m, s) = (hp.n_embd, hp.n_mem, hp.n_stream);
    let n_attn = hp.layers.iter().filter(|l| l.n_kv > 0).count();
    Ok(DepthMemory {
        state_write: top.mat("depth_mem_state_write", &[d, m])?,
        meta_write: top.mat("depth_mem_meta_write", &[hp.n_route + 3, m])?,
        entry_bias: top
            .f32s("depth_mem_entry_bias", &[m, hp.n_pass * (n_attn + 1)])?
            .into(),
        query: affine(top, "depth_mem_query", d, m)?,
        key: affine(top, "depth_mem_key", m, m)?,
        value: affine(top, "depth_mem_value", m, m)?,
        out: affine(top, "depth_mem_out", m, d)?,
        gate: top.f32s("depth_mem_stream_gate", &[d, s])?.into(),
        gate_b: top.named("depth_mem_stream_gate.bias", &[s])?.into(),
        route: joined(top, "depth_mem_route", "hist", hp)?,
    })
}

/// `stream_embd` by stream. The file keeps the streams innermost.
fn stream_rows(top: &Reader<'_>, hp: &Metis16Hparams) -> Result<Vec<f32>, LoadError> {
    let (d, s) = (hp.n_embd, hp.n_stream);
    let stored = top.f32s("stream_embd", &[s, d])?;
    Ok((0..s)
        .flat_map(|k| (0..d).map(move |c| (c, k)))
        .map(|(c, k)| stored[c * s + k])
        .collect())
}

/// Reads a `metis16` file into its engine, its routed experts streamed
/// through a store of `expert_cache_bytes` when given.
pub fn load_metis16_engine(
    file: &ShardedGguf,
    expert_cache_bytes: Option<u64>,
) -> Result<Metis16Engine, LoadError> {
    let arch = file.metadata_str("general.architecture").unwrap_or("");
    if arch != METIS16_ARCH {
        return Err(LoadError::UnsupportedArchitecture(arch.to_string()));
    }
    // Held here too, so that the expert store's slots are host memory: a
    // sequence on the device streams no expert.
    let host = HostScope::new();
    let hp = read_hparams(file)?;
    let mut routed = RoutedExperts::new(expert_cache_bytes);
    let mut layers = Vec::with_capacity(hp.layers.len());
    for (il, kind) in hp.layers.iter().enumerate() {
        let r = Reader::block(file, il);
        let mixer = match kind.n_kv {
            0 => {
                let mamba = Mamba2::load(file, METIS16_ARCH, il, hp.n_embd)?;
                if mamba.norm.is_none() {
                    return Err(no(format!("`blk.{il}.ssm_norm.weight` is missing")));
                }
                Mixer::Mamba2(Box::new(mamba), hp.ssm_eps)
            }
            n_kv => load_attention(&r, &hp, n_kv)?,
        };
        layers.push(Metis16Layer {
            mixer,
            mixer_sites: load_sites(&r, &hp, "attn")?,
            moe: load_moe(&r, file, il, &hp, &mut routed)?,
            ffn_sites: load_sites(&r, &hp, "ffn")?,
        });
    }
    let mut moes: Vec<Option<&mut MoeWeights>> =
        layers.iter_mut().map(|l| Some(&mut l.moe.routed)).collect();
    routed.attach(file, &mut moes, GateAhead::Never("the metis16 engine"))?;
    let top = Reader::top(file);
    let output = match top.has("output") {
        true => Some(top.mat("output", &[hp.n_embd, hp.n_vocab])?),
        false => None,
    };
    let weights = Metis16Weights {
        tok_embd: top.mat("token_embd", &[hp.n_embd, hp.n_vocab])?,
        stream_embd: stream_rows(&top, &hp)?.into(),
        layers,
        memory: load_memory(&top, &hp)?,
        continuation: Continuation {
            hidden: joined(&top, "cont_hidden", "route", &hp)?,
            output: affine(&top, "cont_output", hp.n_route, 1)?,
        },
        output_norm: top.vec("output_norm", &[hp.n_embd])?.into(),
        output,
    };
    crate::loader::assert_every_tensor_consumed(file)?;
    let engine = Metis16Engine {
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
    frink_core::kernel_registry::seal_or_error()
        .map_err(|e| LoadError::StrictKernels(e.to_string()))?;
    Ok(engine)
}
