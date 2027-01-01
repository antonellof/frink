//! Gemma-4 GGUF → [`crate::gemma4_engine::Gemma4Engine`].
//!
//! Reads `{arch}.*` hparams (SWA pattern array, shared KV, split head
//! dims, per-layer emb) and loads tensors named as in llama.cpp
//! `gemma4.cpp` / `LLM_TENSOR_NAMES`.

use frink_gguf::{GgufValue, TensorSource};

use crate::gemma4_engine::{
    Gemma4AttnWeights, Gemma4Engine, Gemma4Hparams, Gemma4LayerWeights, Gemma4Weights,
    GEMMA4_ARCHES,
};
use crate::loader::LoadError;
use crate::loader::{load_f32_vec, load_weight_matrix};
use crate::models::gemma3n::{self, LayerStreams, Streams, GEMMA3N_ARCH};
use frink_core::weight_matrix::WeightMatrix;

fn meta_u64(file: &impl TensorSource, key: &str) -> Result<u64, LoadError> {
    file.metadata_u64(key)
        .ok_or_else(|| LoadError::MissingHparam(key.to_string()))
}

fn meta_f32(file: &impl TensorSource, key: &str, default: f32) -> f32 {
    file.metadata_f32(key).unwrap_or(default)
}

fn meta_usize_array(file: &impl TensorSource, key: &str) -> Option<Vec<usize>> {
    match file.metadata(key)? {
        GgufValue::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for v in items {
                out.push(v.as_u64()? as usize);
            }
            Some(out)
        }
        v => Some(vec![v.as_u64()? as usize]),
    }
}

fn meta_bool_array(file: &impl TensorSource, key: &str, n: usize) -> Result<Vec<bool>, LoadError> {
    match file.metadata(key) {
        Some(GgufValue::Array(items)) if items.len() == n => {
            let mut out = Vec::with_capacity(n);
            for v in items {
                match v {
                    GgufValue::Bool(b) => out.push(*b),
                    GgufValue::U8(u) => out.push(*u != 0),
                    GgufValue::U32(u) => out.push(*u != 0),
                    GgufValue::U64(u) => out.push(*u != 0),
                    GgufValue::I32(i) => out.push(*i != 0),
                    other => {
                        return Err(LoadError::MissingHparam(format!(
                            "{key}: expected bool array element, got {other:?}"
                        )))
                    }
                }
            }
            Ok(out)
        }
        Some(_) => Err(LoadError::MissingHparam(format!(
            "{key}: expected bool array of length {n}"
        ))),
        None => Err(LoadError::MissingHparam(key.to_string())),
    }
}

/// Parse Gemma-4 hparams; fail-closed on wrong arch or missing required keys.
pub fn read_gemma4_hparams(file: &impl TensorSource) -> Result<Gemma4Hparams, LoadError> {
    let arch = file
        .metadata_str("general.architecture")
        .ok_or_else(|| LoadError::MissingHparam("general.architecture".into()))?
        .to_string();
    if !GEMMA4_ARCHES.contains(&arch.as_str()) {
        return Err(LoadError::UnsupportedArchitecture(arch));
    }
    let block_count = meta_u64(file, &format!("{arch}.block_count"))? as usize;
    // The trunk: `block_count` minus the NextN/MTP blocks llama.cpp
    // never runs, decided once for every loader in `crate::mtp_blocks`.
    let n_layer = crate::mtp_blocks::trunk_layers(file, &arch, block_count)?.n_layers;
    let gemma3n = arch == GEMMA3N_ARCH;
    let mut hp = read_layer_hparams(file, arch, n_layer, block_count)?;
    if gemma3n {
        gemma3n::fix_hparams(&mut hp);
    }
    check_shared_kv(&hp)?;
    Ok(hp)
}

/// A layer without K and V of its own reads the last one of its kind, a
/// sliding one or a full one, that has them: the last two that do are one of
/// each, or `llama_kv_cache` aborts (`llama-kv-cache.cpp:298`).
fn check_shared_kv(hp: &Gemma4Hparams) -> Result<(), LoadError> {
    for il in hp.n_layer_kv_from_start..hp.n_layer {
        let read = (hp.n_layer_kv_from_start >= 2).then(|| hp.kv_reuse_layer(il));
        if read.is_none_or(|from| hp.is_swa_layer(from) != hp.is_swa_layer(il)) {
            return Err(LoadError::UnsupportedFeature(
                hp.arch.clone(),
                format!(
                    "layer {il} has no K and V of its own, and the layer it would read them from \
                     is not of its kind: the last two of the {} layers that have them must be a \
                     sliding one and a full one",
                    hp.n_layer_kv_from_start
                ),
            ));
        }
    }
    Ok(())
}

/// The keys the drafter's file has too, for `n_layer` of its
/// `block_count` blocks.
pub(crate) fn read_layer_hparams(
    file: &impl TensorSource,
    arch: String,
    n_layer: usize,
    block_count: usize,
) -> Result<Gemma4Hparams, LoadError> {
    let p = |suffix: &str| format!("{arch}.{suffix}");
    // The common loader's expert asserts (`crate::expert_counts`, #655);
    // a MoE file that passes them is refused per layer below.
    crate::expert_counts::read_expert_counts(file, &arch, block_count)?;
    let hidden_dim = meta_u64(file, &p("embedding_length"))? as usize;
    let ffn_dims = meta_usize_array(file, &p("feed_forward_length"))
        .ok_or_else(|| LoadError::MissingHparam(p("feed_forward_length")))?;
    if ffn_dims.len() != 1 && ffn_dims.len() != n_layer {
        return Err(LoadError::MissingHparam(format!(
            "{}: expected 1 or {n_layer} feed_forward_length entries, got {}",
            p("feed_forward_length"),
            ffn_dims.len()
        )));
    }
    let ffn_dims = if ffn_dims.len() == 1 {
        vec![ffn_dims[0]; n_layer]
    } else {
        ffn_dims
    };
    let n_heads = meta_u64(file, &p("attention.head_count"))? as usize;
    // One number, or one for each block (`get_key_or_arr`).
    let kv_heads_key = p("attention.head_count_kv");
    let n_kv_heads = match meta_usize_array(file, &kv_heads_key) {
        None if file.metadata(&kv_heads_key).is_none() => vec![n_heads; n_layer],
        Some(one) if one.len() == 1 => vec![one[0]; n_layer],
        Some(each) if each.len() == block_count => each[..n_layer].to_vec(),
        _ => {
            return Err(LoadError::MissingHparam(format!(
                "{kv_heads_key}: expected one number or one for each of {block_count} blocks"
            )))
        }
    };
    let head_dim_full = meta_u64(file, &p("attention.key_length"))? as usize;
    let head_dim_swa = file
        .metadata_u64(&p("attention.key_length_swa"))
        .unwrap_or(head_dim_full as u64) as usize;
    let sliding_window = meta_u64(file, &p("attention.sliding_window"))? as usize;
    let pattern_key = p("attention.sliding_window_pattern");
    let is_swa = match crate::swa_layers::pattern_key_read(&arch) {
        crate::swa_layers::PatternKeyRead::ArrayThenScalar => {
            let trunk = crate::mtp_blocks::trunk_layers(file, &arch, block_count)?;
            let seeded = crate::capability::default_swa_layout(&arch);
            let layers =
                crate::swa_layers::read_swa_layers(file, &arch, &pattern_key, &trunk, seeded)?;
            (0..n_layer).map(|il| layers.slides(il)).collect()
        }
        _ => meta_bool_array(file, &pattern_key, n_layer)?,
    };
    let shared_kv = file
        .metadata_u64(&p("attention.shared_kv_layers"))
        .unwrap_or(0) as usize;
    let n_layer_kv_from_start = if shared_kv > 0 && shared_kv < n_layer {
        n_layer - shared_kv
    } else {
        n_layer
    };
    let embd_per_layer = file
        .metadata_u64(&p("embedding_length_per_layer_input"))
        .unwrap_or(0) as usize;
    let final_logit_softcap = file
        .metadata_f32(&p("final_logit_softcapping"))
        .filter(|&v| v > 0.0);
    let eps_key = p("attention.layer_norm_rms_epsilon");
    let rms_norm_eps = file
        .metadata_f32(&eps_key)
        .ok_or(LoadError::MissingHparam(eps_key))?;
    let (rot_dim_full, rot_dim_swa) =
        read_rot_dims(file, &arch, &is_swa, head_dim_full, head_dim_swa)?;
    // `gemma4.cpp:306,339` rotate through `build_rope`, which applies
    // every `rope.scaling.*` key the common loader reads; this engine
    // applies none of them (#712).
    if let Some(why) =
        crate::loader::rope_scaling::unscaled_engine_refusal(file, &arch, "the Gemma-4 engine")
    {
        return Err(LoadError::UnsupportedFeature(arch, why));
    }
    let rope_theta = meta_f32(file, &p("rope.freq_base"), 10_000.0);
    let rope_theta_swa = meta_f32(file, &p("rope.freq_base_swa"), 10_000.0);
    Ok(Gemma4Hparams {
        arch,
        n_layer,
        hidden_dim,
        ffn_dims,
        n_heads,
        n_kv_heads,
        head_dim_full,
        head_dim_swa,
        rot_dim_full,
        rot_dim_swa,
        sliding_window,
        is_swa,
        n_layer_kv_from_start,
        embd_per_layer,
        rms_norm_eps,
        rope_theta,
        rope_theta_swa,
        final_logit_softcap,
        attention_scale: 1.0,
    })
}

/// The RoPE widths as `llama_model::load_hparams` reads them:
/// `rope.dimension_count` defaults to the full head (`n_embd_head_k`),
/// and `rope.dimension_count_swa` defaults to THAT width, not to the
/// sliding head. Each layer then rotates `n_rot(il)` channels
/// (`gemma4.cpp`, `n_rot_l`) and passes the rest through.
///
/// A width ggml cannot take is refused here by key: wider than the head
/// it rotates, or odd, aborts in `ggml_compute_forward_rope_flt`
/// (`n_dims <= ne0`, `n_dims % 2 == 0`). Zero rotates nothing in ggml;
/// the Metal kernels read zero as "whole head", so it is refused rather
/// than given a meaning one backend would not keep (ADR 0002). Only a
/// layer kind the file has is checked, as ggml only ever sees those.
fn read_rot_dims(
    file: &impl TensorSource,
    arch: &str,
    is_swa: &[bool],
    head_dim_full: usize,
    head_dim_swa: usize,
) -> Result<(usize, usize), LoadError> {
    let key_full = format!("{arch}.rope.dimension_count");
    let key_swa = format!("{arch}.rope.dimension_count_swa");
    let full = file
        .metadata_u64(&key_full)
        .map_or(head_dim_full, |v| v as usize);
    let swa = file.metadata_u64(&key_swa).map_or(full, |v| v as usize);
    let check = |rot: usize, head: usize, kind: &str, key: &str| {
        if rot == 0 || !rot.is_multiple_of(2) || rot > head {
            Err(LoadError::ImplausibleHparam(
                key.to_string(),
                rot as u64,
                format!(
                    "a {kind} layer rotates an even, non-zero width no wider than its \
                     {head}-wide head"
                ),
            ))
        } else {
            Ok(())
        }
    };
    if is_swa.iter().any(|&s| !s) {
        check(full, head_dim_full, "full-attention", &key_full)?;
    }
    if is_swa.iter().any(|&s| s) {
        // Without `_swa` the sliding width is the full one, and the
        // error names the key that set it.
        let key = if file.metadata_u64(&key_swa).is_some() {
            &key_swa
        } else {
            &key_full
        };
        check(swa, head_dim_swa, "sliding", key)?;
    }
    Ok((full, swa))
}

pub(crate) fn load_layer(
    file: &impl TensorSource,
    hp: &Gemma4Hparams,
    il: usize,
) -> Result<Gemma4LayerWeights, LoadError> {
    // First, before a single tensor is read. A MoE Gemma-4 layer has no
    // `ffn_gate.weight` at all -- its feed-forward is `ffn_gate_exps`
    // and friends -- so leaving this until the dense loads would report
    // whichever tensor happened to be missing first, which reads like a
    // corrupt file rather than an unsupported architecture.
    refuse_moe_layer(file, hp, il)?;
    let head_dim = hp.head_dim(il);
    let has_kv = hp.has_kv(il);
    let k_name = format!("blk.{il}.attn_k.weight");
    let kn_name = format!("blk.{il}.attn_k_norm.weight");
    let (k_proj, k_norm) = if has_kv || file.find_tensor(&k_name).is_some() {
        (
            Some(load_weight_matrix(file, &k_name)?),
            Some(load_f32_vec(file, &kn_name)?),
        )
    } else {
        (None, None)
    };
    let v_name = format!("blk.{il}.attn_v.weight");
    let v_proj = if file.find_tensor(&v_name).is_some() {
        Some(load_weight_matrix(file, &v_name)?)
    } else {
        None
    };
    let out_scale = if file
        .find_tensor(&format!("blk.{il}.layer_output_scale.weight"))
        .is_some()
    {
        let v = load_f32_vec(file, &format!("blk.{il}.layer_output_scale.weight"))?;
        Some(v.first().copied().unwrap_or(1.0))
    } else {
        None
    };
    let (per_layer_inp_gate, per_layer_proj, per_layer_post_norm) = if hp.embd_per_layer > 0 {
        (
            Some(load_weight_matrix(
                file,
                &format!("blk.{il}.inp_gate.weight"),
            )?),
            Some(load_weight_matrix(file, &format!("blk.{il}.proj.weight"))?),
            Some(load_f32_vec(file, &format!("blk.{il}.post_norm.weight"))?),
        )
    } else {
        (None, None, None)
    };
    let _ = head_dim;
    Ok(Gemma4LayerWeights {
        attn_norm: load_f32_vec(file, &format!("blk.{il}.attn_norm.weight"))?.into(),
        attn: Gemma4AttnWeights {
            q_proj: load_weight_matrix(file, &format!("blk.{il}.attn_q.weight"))?,
            k_proj,
            v_proj,
            o_proj: load_weight_matrix(file, &format!("blk.{il}.attn_output.weight"))?,
            q_norm: load_f32_vec(file, &format!("blk.{il}.attn_q_norm.weight"))?.into(),
            k_norm: k_norm.map(Into::into),
            post_attn_norm: load_f32_vec(file, &format!("blk.{il}.post_attention_norm.weight"))?
                .into(),
        },
        ffn_norm: load_f32_vec(file, &format!("blk.{il}.ffn_norm.weight"))?.into(),
        ffn_gate: load_weight_matrix(file, &format!("blk.{il}.ffn_gate.weight"))?,
        ffn_up: load_weight_matrix(file, &format!("blk.{il}.ffn_up.weight"))?,
        ffn_down: load_weight_matrix(file, &format!("blk.{il}.ffn_down.weight"))?,
        ffn_post_norm: load_f32_vec(file, &format!("blk.{il}.post_ffw_norm.weight"))?.into(),
        per_layer_inp_gate,
        per_layer_proj,
        per_layer_post_norm: per_layer_post_norm.map(Into::into),
        out_scale,
        streams: (hp.arch == GEMMA3N_ARCH)
            .then(|| LayerStreams::load(file, il))
            .transpose()?,
    })
}

/// `attention.value_length` and its `_swa` twin, where the file has them,
/// are the key lengths: `lines` throw otherwise.
pub(crate) fn equal_head_widths(
    file: &impl TensorSource,
    hp: &Gemma4Hparams,
    lines: &str,
) -> Result<(), LoadError> {
    for (value, head) in [
        ("attention.value_length", hp.head_dim_full),
        ("attention.value_length_swa", hp.head_dim_swa),
    ] {
        let width = file.metadata_u64(&format!("{}.{value}", hp.arch));
        if width.is_some_and(|v| v as usize != head) {
            return Err(LoadError::UnsupportedFeature(
                hp.arch.clone(),
                format!("{value} is not the key length {head}, which {lines} require"),
            ));
        }
    }
    Ok(())
}

pub(crate) fn fits(
    arch: &str,
    name: &str,
    m: &WeightMatrix,
    rows: usize,
    cols: usize,
) -> Result<(), LoadError> {
    if (m.rows(), m.cols()) == (rows, cols) {
        return Ok(());
    }
    Err(LoadError::UnsupportedFeature(
        arch.into(),
        format!(
            "{name} is {} by {}, and the file's keys make it {rows} by {cols}",
            m.rows(),
            m.cols()
        ),
    ))
}

/// What the graphs beside Gemma 4's own create REQUIRED in every layer and
/// [`load_layer`] does not ask for: the output scale, K and V where the
/// layer has its `own_kv` (and none where it has not), and the shapes.
pub(crate) fn check_layer(
    hp: &Gemma4Hparams,
    il: usize,
    layer: &Gemma4LayerWeights,
    own_kv: bool,
) -> Result<(), LoadError> {
    let refused = |why: String| LoadError::UnsupportedFeature(hp.arch.clone(), why);
    let name = |part: &str| format!("blk.{il}.{part}.weight");
    if layer.out_scale.is_none() {
        return Err(refused(format!("{} is absent", name("layer_output_scale"))));
    }
    let (n, heads, ffn) = (hp.hidden_dim, hp.n_heads * hp.head_dim(il), hp.ffn_dim(il));
    match (&layer.attn.k_proj, &layer.attn.v_proj) {
        (Some(k), Some(v)) if own_kv => {
            let width = hp.kv_heads(il) * hp.head_dim(il);
            fits(&hp.arch, &name("attn_k"), k, width, n)?;
            fits(&hp.arch, &name("attn_v"), v, width, n)?;
        }
        (None, None) if !own_kv => {}
        _ if own_kv => return Err(refused(format!("{} is absent", name("attn_v")))),
        _ => {
            return Err(refused(format!(
                "blk.{il} has a K or V of its own, which llama.cpp never reads"
            )))
        }
    }
    for (part, m, rows, cols) in [
        ("attn_q", &layer.attn.q_proj, heads, n),
        ("attn_output", &layer.attn.o_proj, n, heads),
        ("ffn_gate", &layer.ffn_gate, ffn, n),
        ("ffn_up", &layer.ffn_up, ffn, n),
        ("ffn_down", &layer.ffn_down, n, ffn),
    ] {
        fits(&hp.arch, &name(part), m, rows, cols)?;
    }
    Ok(())
}

/// Stops a MoE Gemma-4 checkpoint with an error that says what it is.
///
/// # Why this refuses instead of falling back to the dense path
///
/// Gemma-4's MoE layer is not a router bolted onto the dense FFN. Three
/// of its differences change the numbers without changing any shape, so
/// a stack that ignored them would load, run at full speed, and return
/// fluent text computed the wrong way, with nothing in the output to say
/// so:
///
/// - the router normalizes with a **weightless** RMSNorm, then scales by
///   a learned vector **and** by `hidden^-0.5`;
/// - selection is by raw logit with the softmax over only the selected
///   `k`, which sums to one, unlike a slice of a full softmax;
/// - each routing weight is then multiplied by
///   `per_expert_scale[expert_id]`, after which the weights deliberately
///   no longer sum to one.
///
/// The routing arithmetic itself is ported and tested --
/// [`frink_moe::route_gemma4_moe`] and
/// [`frink_moe::gemma4_router_logits`]. What is missing is the tensor
/// names those two scale vectors and the layer's three feed-forward
/// norms carry in a real GGUF, which cannot be guessed: the feed-forward
/// runs two branches from two different pre-norms, post-norms each with
/// its own weight, RMS-norms their sum with a third, adds the residual,
/// and scales the layer output by a scalar.
///
/// So the error names what was found and what is still needed, which is
/// also how those names get settled the first time someone points a real
/// checkpoint at it.
fn refuse_moe_layer(
    file: &impl TensorSource,
    hp: &Gemma4Hparams,
    il: usize,
) -> Result<(), LoadError> {
    let expert_tensor = format!("blk.{il}.ffn_gate_exps.weight");
    let declared = file
        .metadata_u64(&format!("{}.expert_count", hp.arch))
        .unwrap_or(0);
    if declared == 0 && file.find_tensor(&expert_tensor).is_none() {
        return Ok(());
    }
    let active = file
        .metadata_u64(&format!("{}.expert_used_count", hp.arch))
        .unwrap_or(0);
    let found = file.find_tensor(&expert_tensor).is_some();
    Err(LoadError::UnsupportedFeature(
        hp.arch.clone(),
        format!(
            "this is a MoE Gemma-4 checkpoint ({declared} experts, {active} active per token, \
             blk.{il}.ffn_gate_exps.weight {}), and frink loads only the dense Gemma-4 \
             feed-forward. The routing arithmetic is implemented \
             (frink_moe::route_gemma4_moe) but the loader cannot place it: Gemma-4's router \
             needs a learned input scale and a per-expert output scale, and its feed-forward \
             needs three separate norms, none of whose GGUF tensor names are known here. \
             Loading it as dense would drop the per-expert scale and collapse the norms, which \
             produces fluent, wrong output rather than an error. Report the tensor names in \
             this file to have them wired up",
            if found { "present" } else { "absent" }
        ),
    ))
}

/// The llama.cpp lines that create `rope_freqs.weight` REQUIRED on the
/// first full-attention layer of `arch` (one of [`GEMMA4_ARCHES`] or their
/// drafter).
fn rope_freqs_lines(arch: &str) -> &'static str {
    match arch {
        "gemma4-assistant" => "gemma4-assistant.cpp:45,67-69",
        _ => "gemma4.cpp:73,101-104",
    }
}

/// `rope_freqs.weight`, what the full layers' RoPE divides by.
pub(crate) fn load_rope_freqs(
    file: &impl TensorSource,
    hp: &Gemma4Hparams,
) -> Result<Option<Vec<f32>>, LoadError> {
    // `gemma4.cpp:73,101-104` and `gemma4-assistant.cpp:45,67-69`
    // create it with flag `0` on the first full-attention layer, so a
    // file with one and no `rope_freqs.weight` is refused (#729).
    let lines = rope_freqs_lines(&hp.arch);
    let first_full = hp.is_swa.iter().position(|&s| !s);
    if let Some(why) =
        crate::required_tensors::missing_first_full_rope_freqs(file, first_full, lines)
    {
        return Err(LoadError::UnsupportedFeature(hp.arch.clone(), why));
    }
    if file.find_tensor("rope_freqs.weight").is_some() {
        let f = load_f32_vec(file, "rope_freqs.weight")?;
        // `load_arch_tensors` creates it `{n_embd_head/2}` on the full
        // layers; ggml reads its first `n_rot/2` bands.
        if hp.is_swa.iter().any(|&s| !s) && f.len() != hp.head_dim_full / 2 {
            return Err(LoadError::UnsupportedFeature(
                hp.arch.clone(),
                format!(
                    "rope_freqs.weight has {} entries, llama.cpp requires head_dim_full/2 = {}",
                    f.len(),
                    hp.head_dim_full / 2
                ),
            ));
        }
        Ok(Some(f))
    } else {
        Ok(None)
    }
}

/// Load a Gemma-4 GGUF into [`Gemma4Engine`].
pub fn load_gemma4_engine(file: &impl TensorSource) -> Result<Gemma4Engine, LoadError> {
    let hp = read_gemma4_hparams(file)?;
    let gemma3n = hp.arch == GEMMA3N_ARCH;
    let streams = gemma3n.then(|| Streams::load(file, &hp)).transpose()?;
    let token_embd = load_weight_matrix(file, "token_embd.weight")?;
    // `gemma4.cpp:50-54` tie when the file has no head;
    // `gemma4-assistant.cpp:35` never creates one, and a file carrying
    // one is refused (`crate::required_tensors`, #670).
    let output_head = crate::required_tensors::load_output_head(
        file,
        &hp.arch,
        crate::required_tensors::output_head(&hp.arch),
    )?;
    let (per_layer_token_embd, per_layer_model_proj, per_layer_proj_norm) = if hp.embd_per_layer > 0
    {
        (
            Some(load_weight_matrix(file, "per_layer_token_embd.weight")?),
            Some(load_weight_matrix(file, "per_layer_model_proj.weight")?),
            Some(load_f32_vec(file, "per_layer_proj_norm.weight")?),
        )
    } else {
        (None, None, None)
    };
    // `gemma3n.cpp` creates no `rope_freqs`.
    let rope_freqs = match gemma3n {
        true => None,
        false => load_rope_freqs(file, &hp)?,
    };
    let mut layers = Vec::with_capacity(hp.n_layer);
    for il in 0..hp.n_layer {
        layers.push(load_layer(file, &hp, il)?);
    }
    let engine = Gemma4Engine {
        weights: Gemma4Weights {
            token_embd,
            per_layer_token_embd,
            per_layer_model_proj,
            per_layer_proj_norm: per_layer_proj_norm.map(Into::into),
            layers,
            output_norm: load_f32_vec(file, "output_norm.weight")?.into(),
            output_head,
            rope_freqs,
            streams,
        },
        hp,
        // llama.cpp's default; callers set the run's `--ctk` over it.
        kv_dtype: frink_core::kv_store::KvDtype::F16,
        flash_attn: Default::default(),
        #[cfg(feature = "metal")]
        device_aux: Default::default(),
    };
    // Same contract as the generic loader: resolve every kernel now,
    // then seal. This engine has no batched prefill, which the probe
    // records explicitly -- see `Gemma4Engine::probe_kernels`.
    engine.probe_kernels();
    frink_core::kernel_registry::seal_or_error()
        .map_err(|e| LoadError::StrictKernels(e.to_string()))?;
    Ok(engine)
}

#[cfg(test)]
#[path = "gemma4_gguf_loader_tests.rs"]
mod tests;
