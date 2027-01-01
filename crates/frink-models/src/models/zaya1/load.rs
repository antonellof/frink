//! `load_arch_hparams` and `load_arch_tensors` of `zaya1.cpp` (`:4-98`), and
//! the refusals: every throw of that file, and the forms this engine does
//! not have, each by name.

use frink_core::kv_store::KvDtype;
use frink_core::weight_matrix::HostScope;
use frink_gguf::{ShardedGguf, TensorSource};

use super::cca::Cca;
use super::router::{Affine, RoutedMoe};
use super::{ResidualScale, Zaya1Engine, Zaya1Hparams, Zaya1Layer, Zaya1Weights, N_KV, ZAYA1_ARCH};
use crate::decoder::MoeWeights;
use crate::layer_shapes::read_u64_per_layer;
use crate::loader::required::{check_shape, refuse, req_f32, req_u64};
use crate::loader::rope_scaling::{declared_factor, scaling_type};
use crate::loader::routed_experts::{GateAhead, RoutedExperts};
use crate::loader::LoadError;
use crate::models::deepseek4::load::Reader;
use crate::norm::NormOp;
use crate::qkv_fused::{split_fused_weight, FusedQkvRows};
use crate::routing_counts::RoutingCounts;

fn no(why: impl Into<String>) -> LoadError {
    refuse(ZAYA1_ARCH, why)
}

fn key(name: &str) -> String {
    format!("{ZAYA1_ARCH}.{name}")
}

/// A required count that must not be 0.
fn count(file: &impl TensorSource, name: &str) -> Result<usize, LoadError> {
    match req_u64(file, &key(name))? {
        0 => Err(no(format!("`{name}` is 0"))),
        v => Ok(v as usize),
    }
}

/// `load_arch_hparams` after the common loader's reads of the keys this
/// graph uses.
pub(super) fn read_hparams(file: &impl TensorSource) -> Result<Zaya1Hparams, LoadError> {
    let n_layer = count(file, "block_count")?;
    if file.metadata("prism.hadamard.version").is_some() {
        return Err(no("folded weights (`prism.hadamard`) are not served"));
    }
    let taps = count(file, "ssm.conv_kernel")?;
    if taps != 2 {
        return Err(no(format!(
            "`ssm.conv_kernel` = {taps}: llama.cpp throws on any but 2 (zaya1.cpp:10-12)"
        )));
    }
    let n_embd = count(file, "embedding_length")?;
    let n_head = count(file, "attention.head_count")?;
    let per_layer = |name: &str| read_u64_per_layer(file, &key(name), n_layer);
    // Absent, `head_count_kv` is `head_count`.
    let kv = per_layer("attention.head_count_kv")?.unwrap_or_else(|| vec![n_head as u64; n_layer]);
    if let Some(n) = kv.iter().find(|&&n| n != N_KV as u64) {
        return Err(no(format!(
            "`attention.head_count_kv` holds {n}: the two K/V heads are the token's value and \
             the one before, and llama.cpp throws on any other count (zaya1.cpp:14-18)"
        )));
    }
    if !n_head.is_multiple_of(N_KV) {
        return Err(no(format!(
            "`attention.head_count` = {n_head} does not share {N_KV} K/V heads evenly"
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
             width (zaya1.cpp:15)"
        )));
    }
    let experts = crate::expert_counts::read_expert_counts(file, ZAYA1_ARCH, n_layer)?;
    let used = experts.uniform_used(ZAYA1_ARCH)?;
    if used != 1 {
        return Err(no(format!(
            "`expert_used_count` = {used}: the router picks one, and llama.cpp throws on any \
             other count (zaya1.cpp:15-17)"
        )));
    }
    let n_rot = file
        .metadata_u64(&key("rope.dimension_count"))
        .map_or(head_dim, |v| v as usize);
    if n_rot == 0 || !n_rot.is_multiple_of(2) || n_rot > head_dim {
        return Err(no(format!(
            "`rope.dimension_count` = {n_rot} must be even and fit a head of {head_dim}"
        )));
    }
    // Absent, the type reads as linear, whose factor alone scales.
    let kind = scaling_type(file, ZAYA1_ARCH);
    let factor = declared_factor(file, ZAYA1_ARCH).unwrap_or(1.0);
    let is = |k: &str| kind.eq_ignore_ascii_case(k);
    if !is("none") && (!is("linear") || factor != 1.0) {
        return Err(no(format!(
            "`rope.scaling.type` = \"{kind}\" with `rope.scaling.factor` {factor}: no scaled \
             rotation is served"
        )));
    }
    let magnitude = "rope.scaling.attn_factor";
    if file.metadata_f32(&key(magnitude)).is_some_and(|m| m != 1.0) {
        return Err(no(format!("`{magnitude}` other than 1 is not served")));
    }
    // One width or one a layer; every layer's tensors have layer 0's
    // (`n_ff_exp()`, `:40`).
    let name = "expert_feed_forward_length";
    let n_ff_exp = per_layer(name)?.ok_or_else(|| LoadError::MissingHparam(key(name)))?[0];
    if n_ff_exp == 0 {
        return Err(no(format!("`{name}` is 0")));
    }
    Ok(Zaya1Hparams {
        n_layer,
        n_embd,
        n_vocab: file
            .find_tensor("token_embd.weight")
            .and_then(|t| t.shape.get(1).copied())
            .unwrap_or(0) as usize,
        n_head,
        head_dim,
        n_rot,
        rope_theta: file
            .metadata_f32(&key("rope.freq_base"))
            .unwrap_or(10_000.0),
        rms_eps: req_f32(file, &key("attention.layer_norm_rms_epsilon"))?,
        n_expert: experts.n_expert as usize,
        n_ff_exp: n_ff_exp as usize,
        n_router: count(file, "router_hidden_size")?,
    })
}

fn load_attention(r: &Reader<'_>, hp: &Zaya1Hparams) -> Result<Cca, LoadError> {
    let (d, hd, n_qk) = (hp.n_embd, hp.head_dim, hp.n_qk());
    let (q, kv) = (hp.n_head * hd, N_KV * hd);
    // `create_tensor_qkv`: the fused tensor wins where the file has one. A
    // bias on any of the three is left unread, and so refused by name.
    let (wq, wk, wv) = if r.has("attn_qkv") {
        let fused = r.mat("attn_qkv", &[d, q + 2 * kv])?;
        split_fused_weight(&fused, FusedQkvRows::from_widths(q, kv))?
    } else {
        (
            r.mat("attn_q", &[d, q])?,
            r.mat("attn_k", &[d, kv])?,
            r.mat("attn_v", &[d, kv])?,
        )
    };
    Ok(Cca {
        wq,
        wk,
        wv,
        wo: r.mat("attn_output", &[q, d])?,
        depthwise: r.f32s("ssm_conv1d", &[2, n_qk])?.into(),
        depthwise_b: r.named("ssm_conv1d.bias", &[n_qk])?.into(),
        grouped: r
            .f32s("cca_conv_grp", &[hd, hd, hp.n_head + N_KV, 2])?
            .into(),
        grouped_b: r.named("cca_conv_grp.bias", &[n_qk])?.into(),
        temperature: r.vec("cca_temp", &[N_KV])?.into(),
    })
}

fn load_moe(
    r: &Reader<'_>,
    file: &ShardedGguf,
    il: usize,
    hp: &Zaya1Hparams,
    routed: &mut RoutedExperts,
) -> Result<RoutedMoe, LoadError> {
    let (d, h, ne, ff) = (hp.n_embd, hp.n_router, hp.n_expert, hp.n_ff_exp);
    let affine = |name: &str, cols: usize| -> Result<Affine, LoadError> {
        Ok(Affine {
            w: r.mat(name, &[cols, h])?,
            b: r.named(&format!("{name}.bias"), &[h])?.into(),
        })
    };
    let gate_up = format!("blk.{il}.ffn_gate_up_exps.weight");
    let down = format!("blk.{il}.ffn_down_exps.weight");
    check_shape(file, &gate_up, &[d, 2 * ff, ne])?;
    check_shape(file, &down, &[ff, d, ne])?;
    // Layer 0 may store the weight of a state it is not handed (`:73`).
    let eda = match (il, r.has("ffn_router_eda")) {
        (0, false) => None,
        _ => Some(r.vec("ffn_router_eda", &[h])?.into()),
    };
    Ok(RoutedMoe {
        down: affine("ffn_gate_inp", d)?,
        eda: eda.filter(|_| il > 0),
        norm: r.vec("ffn_router_norm", &[h])?.into(),
        fc1: affine("ffn_router_fc1", h)?,
        fc2: affine("ffn_router_fc2", h)?,
        routed: MoeWeights {
            router: r.mat("ffn_router_out", &[h, ne + 1])?,
            experts: routed.load_fused_layer(file, il, [&gate_up, &down], ne)?,
            shared_experts: Vec::new(),
            shared_expert_gate: None,
            // `ffn_norm` runs outside, before the router too.
            norm_weight: NormOp::None,
            exp_probs_bias: Some(r.named("exp_probs_b.bias", &[ne + 1])?),
            ffn_sub_norm: None,
            dense_bias: None,
            exps_norm: None,
            latent: None,
            expert_norms: None,
            chunk: None,
            parallel_sum_scale: None,
            parallel: None,
            activation_counts: RoutingCounts::new(ne, 1).into(),
            #[cfg(feature = "metal")]
            packed_q4: Default::default(),
        },
    })
}

/// Reads a `zaya1` file into its engine, its routed experts streamed through
/// a store of `expert_cache_bytes` when given.
pub fn load_zaya1_engine(
    file: &ShardedGguf,
    expert_cache_bytes: Option<u64>,
) -> Result<Zaya1Engine, LoadError> {
    let arch = file.metadata_str("general.architecture").unwrap_or("");
    if arch != ZAYA1_ARCH {
        return Err(LoadError::UnsupportedArchitecture(arch.to_string()));
    }
    // Held here too, so that the expert store's slots are host memory: a
    // sequence on the device streams no expert.
    let host = HostScope::new();
    let hp = read_hparams(file)?;
    let d = hp.n_embd;
    let mut routed = RoutedExperts::new(expert_cache_bytes);
    let mut layers = Vec::with_capacity(hp.n_layer);
    for il in 0..hp.n_layer {
        let r = Reader::block(file, il);
        let residual = |site: &str| -> Result<ResidualScale, LoadError> {
            Ok(ResidualScale {
                hs: r.vec(&format!("{site}_res_scale_hs"), &[d])?.into(),
                res: r.vec(&format!("{site}_resid_scale"), &[d])?.into(),
                bias: r.named(&format!("{site}_resid_scale.bias"), &[d])?.into(),
            })
        };
        layers.push(Zaya1Layer {
            attn_norm: r.vec("attn_norm", &[d])?.into(),
            attn: load_attention(&r, &hp)?,
            attn_residual: residual("attn")?,
            ffn_norm: r.vec("ffn_norm", &[d])?.into(),
            moe: load_moe(&r, file, il, &hp, &mut routed)?,
            ffn_residual: residual("ffn")?,
        });
    }
    let mut moes: Vec<Option<&mut MoeWeights>> =
        layers.iter_mut().map(|l| Some(&mut l.moe.routed)).collect();
    routed.attach(file, &mut moes, GateAhead::Never("the ZAYA1 engine"))?;
    let top = Reader::top(file);
    let output = match top.has("output") {
        true => Some(top.mat("output", &[d, hp.n_vocab])?),
        false => None,
    };
    let weights = Zaya1Weights {
        tok_embd: top.mat("token_embd", &[d, hp.n_vocab])?,
        in_scale: top.vec("res_scale_in", &[d])?,
        in_bias: top.named("res_scale_in.bias", &[d])?,
        layers,
        output_norm: top.vec("output_norm", &[d])?.into(),
        output,
    };
    crate::loader::assert_every_tensor_consumed(file)?;
    let engine = Zaya1Engine {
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
