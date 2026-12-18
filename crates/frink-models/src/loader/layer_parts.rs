//! Per-layer parts with a loader of their own: gpt-oss's side table,
//! attention sinks, and a dense FFN as one expert.

use frink_core::tensor::Tensor;
use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::TensorSource;
use frink_moe::ExpertWeights;

use crate::config::ModelConfig;

use super::tensors::{
    load_f32_vec, load_f32_vec_optional, load_weight_matrix, slice_quantized_rows,
};
use super::LoadError;

/// Like `load_f32_vec`, but for tensors that only exist on some
/// checkpoints (e.g. `attn_q_norm`/`attn_k_norm` -- OLMoE-style
/// per-projection QK-RMSNorm applied to the full q_proj/k_proj output
/// before RoPE, confirmed against `OlmoeAttention.forward` in
/// `transformers/models/olmoe/modeling_olmoe.py`: `q_norm(q_proj(x))`,
/// `k_norm(k_proj(x))`, both plain RMSNorm over the whole projected
/// width, not per-head). Absent for every other preset/fixture this
/// loader already handles -- `None` there is correct, not a missing
/// feature.
/// Loads the four gpt-oss-only side-table tensors for one layer, and
/// checks that the fifth, the attention sinks, was loaded onto the
/// layer's [`AttnWeights`] by the generic tensor-presence read.
///
/// Every one of them is **required**: a gpt-oss checkpoint that is
/// missing any of these is not a gpt-oss checkpoint frink can run, and
/// quietly substituting zeros would reintroduce exactly the
/// silently-wrong-graph failure this path exists to remove. The lengths
/// are asserted against the config for the same reason -- a bias of the
/// wrong width would otherwise be applied to a `zip`-truncated prefix
/// and produce a plausible, wrong answer.
///
/// Shapes follow `src/models/openai-moe.cpp::load_arch_tensors`:
/// `attn_sinks {n_head}` (`:44`, flags `0`, so REQUIRED there too),
/// `attn_output.bias {n_embd}`, `ffn_gate_inp.bias {n_expert}`,
/// `ffn_{gate,up}_exps.bias {n_ff_exp, n_expert}`,
/// `ffn_down_exps.bias {n_embd, n_expert}`. GGUF stores the fastest
/// dimension first, so the 2-D bias tensors arrive expert-major and
/// split by simple chunking.
pub(super) fn load_gpt_oss_layer(
    file: &impl TensorSource,
    l: usize,
    config: &ModelConfig,
    sinks_loaded: bool,
) -> Result<crate::decoder::GptOssLayer, LoadError> {
    let n_experts = config.moe.n_experts;
    let ff = config.moe.expert_ffn_dim;

    let want = |name: &str, got: usize, expect: usize| -> Result<(), LoadError> {
        if got == expect {
            Ok(())
        } else {
            Err(LoadError::UnsupportedFeature(
                config.name.to_string(),
                format!("{name} has {got} elements, expected {expect}"),
            ))
        }
    };

    if !sinks_loaded {
        return Err(LoadError::UnsupportedFeature(
            config.name.to_string(),
            format!(
                "blk.{l}.attn_sinks.weight is missing; gpt-oss requires it \
                 (src/models/openai-moe.cpp:44) and llama.cpp refuses the file without it"
            ),
        ));
    }
    // `attn_output.bias` is `AttnWeights::o_bias` now, read by
    // `crate::proj_bias` (gpt-oss is a REQUIRED row of its table).
    let router_bias = load_f32_vec(file, &format!("blk.{l}.ffn_gate_inp.bias"))?;
    want(
        &format!("blk.{l}.ffn_gate_inp.bias"),
        router_bias.len(),
        n_experts,
    )?;

    let gate_b = load_f32_vec(file, &format!("blk.{l}.ffn_gate_exps.bias"))?;
    want(
        &format!("blk.{l}.ffn_gate_exps.bias"),
        gate_b.len(),
        n_experts * ff,
    )?;
    let up_b = load_f32_vec(file, &format!("blk.{l}.ffn_up_exps.bias"))?;
    want(
        &format!("blk.{l}.ffn_up_exps.bias"),
        up_b.len(),
        n_experts * ff,
    )?;
    let down_b = load_f32_vec(file, &format!("blk.{l}.ffn_down_exps.bias"))?;
    want(
        &format!("blk.{l}.ffn_down_exps.bias"),
        down_b.len(),
        n_experts * config.hidden_dim,
    )?;

    // The three lengths were each checked above.
    let expert_bias =
        frink_moe::ExpertBiasPlanes::new(gate_b, up_b, down_b, n_experts, ff, config.hidden_dim)
            .expect("bias plane lengths checked above");

    Ok(crate::decoder::GptOssLayer {
        router_bias: router_bias.into(),
        expert_bias,
    })
}

/// `blk.N.attn_sinks.weight` when the file carries it, checked to be
/// one logit per query head of THIS layer (`{n_head}` in every graph
/// that creates it: `openai-moe.cpp:44`, `mimo2.cpp:58`).
///
/// Optional here because that is what the tensor's consumers make it:
/// `build_attn_mha` takes a nullable `sinks` and `mimo2.cpp:58` creates
/// it `TENSOR_NOT_REQUIRED`. gpt-oss, which requires it, checks the
/// result where its side table loads.
pub(super) fn load_attn_sinks(
    file: &impl TensorSource,
    l: usize,
    n_heads: usize,
) -> Result<Option<std::sync::Arc<[f32]>>, LoadError> {
    let name = format!("blk.{l}.attn_sinks.weight");
    let Some(sinks) = load_f32_vec_optional(file, &name)? else {
        return Ok(None);
    };
    if sinks.len() != n_heads {
        return Err(LoadError::UnsupportedFeature(
            name,
            format!(
                "attention sinks are one logit per query head; this layer has {n_heads} heads \
                 and the tensor {} entries",
                sinks.len()
            ),
        ));
    }
    Ok(Some(sinks.into()))
}

/// Layer `layer`'s `{arch}.feed_forward_length`, a scalar or one entry
/// of a per-layer array (`get_key_or_arr`).
fn dense_lead_width(file: &impl TensorSource, layer: usize) -> Option<usize> {
    let arch = file.metadata_str("general.architecture")?;
    let v = match file.metadata(&format!("{arch}.feed_forward_length"))? {
        frink_gguf::GgufValue::Array(items) => items.get(layer)?.as_u64(),
        v => v.as_u64(),
    };
    v.map(|v| v as usize)
}

/// Dense-layer FFN tensors: standard gate/up/down, Phi-3 fused
/// `ffn_up` with `2 * ffn_dim` rows and no separate gate, the UNGATED
/// two-matrix FFN (`FfnActivation::ReluSqr`), or nothing at all for an
/// FFN-free layer (`ffn_dim == 0`).
///
/// `ffn_dim` is THIS layer's width (`ModelConfig::layer_shape`), which
/// is the model's for every architecture but the per-layer ones.
pub(super) fn load_dense_expert(
    file: &impl TensorSource,
    layer: usize,
    config: &ModelConfig,
    ffn_dim: usize,
) -> Result<ExpertWeights, LoadError> {
    if ffn_dim == 0 {
        return Ok(crate::layer_shapes::absent_ffn(config.hidden_dim));
    }
    let gate_name = format!("blk.{layer}.ffn_gate.weight");
    let up_name = format!("blk.{layer}.ffn_up.weight");
    let down_name = format!("blk.{layer}.ffn_down.weight");
    if config.ffn_is_ungated() {
        // `arcee.cpp:39-40` and `apertus.cpp:45-46` create `ffn_up` and
        // `ffn_down` and no gate; a file carrying one describes a graph
        // this architecture does not compute, and would otherwise be
        // left as an unread tensor with a less specific message.
        if file.find_tensor(&gate_name).is_some() {
            return Err(LoadError::UnsupportedFeature(
                config.name.to_string(),
                format!(
                    "{gate_name} is present but this architecture's FFN is ungated \
                     ({:?}: LLM_FFN_RELU_SQR under LLM_FFN_SEQ with a null gate, \
                     arcee.cpp:123-128, or ggml_xielu over ffn_up alone, apertus.cpp:129-142)",
                    config.ffn_activation
                ),
            ));
        }
        let up = load_weight_matrix(file, &up_name)?;
        // A routed model's dense lead layer is `feed_forward_length`
        // wide (`ergo.cpp:58-59`), where a `LayerShapes::Uniform` shape
        // answers the experts' width for every layer.
        let ffn_dim = if config.moe.n_experts > 1 {
            dense_lead_width(file, layer).unwrap_or(ffn_dim)
        } else {
            ffn_dim
        };
        if up.rows() != ffn_dim {
            return Err(LoadError::UnsupportedFeature(
                config.name.to_string(),
                format!(
                    "{up_name} has {} rows; the ungated FFN expects feed_forward_length = \
                     {ffn_dim}",
                    up.rows()
                ),
            ));
        }
        // The alias: the same tensor read again. A zero-copy view of the
        // same bytes for a quantized mmapped file; an owned widening for
        // an F32/F16 one. See `FfnActivation::ReluSqr` for why the pair
        // is aliased rather than the struct given an `Option`.
        return Ok(ExpertWeights {
            gate: load_weight_matrix(file, &up_name)?,
            up,
            down: load_weight_matrix(file, &down_name)?,
        });
    }
    if file.find_tensor(&gate_name).is_some() {
        return Ok(ExpertWeights {
            gate: load_weight_matrix(file, &gate_name)?,
            up: load_weight_matrix(file, &up_name)?,
            down: load_weight_matrix(file, &down_name)?,
        });
    }
    // Phi-3 fused SwiGLU: up is [hidden, 2*ff], first half gate, second up.
    let fused = load_weight_matrix(file, &up_name)?;
    let ff = ffn_dim;
    if fused.rows() != 2 * ff {
        return Err(LoadError::UnsupportedFeature(
            config.name.to_string(),
            format!(
                "{up_name} has {} rows without a companion ffn_gate; \
                 expected fused SwiGLU with 2*ffn_dim = {} rows",
                fused.rows(),
                2 * ff
            ),
        ));
    }
    let cols = fused.cols();
    // Quantized fused gate+up: split by rows, no dequant (Metal-capable).
    if let (Some(gate), Some(up)) = (
        slice_quantized_rows(&fused, 0, ff),
        slice_quantized_rows(&fused, ff, ff),
    ) {
        return Ok(ExpertWeights {
            gate,
            up,
            down: load_weight_matrix(file, &down_name)?,
        });
    }
    let mut full = Vec::with_capacity(fused.rows() * cols);
    for r in 0..fused.rows() {
        full.extend_from_slice(&fused.dequant_row(r));
    }
    let gate = WeightMatrix::F32(Tensor::new(full[..ff * cols].to_vec(), vec![ff, cols]));
    let up = WeightMatrix::F32(Tensor::new(full[ff * cols..].to_vec(), vec![ff, cols]));
    Ok(ExpertWeights {
        gate,
        up,
        down: load_weight_matrix(file, &down_name)?,
    })
}

/// `k2-horizon.cpp:74`: K's distinct per-head norm rows at `{head_dim,
/// n_head_kv}`, checked as the loader checks Q's, since the row body
/// splits the weight per KV head (`QkNormStyle::PerHeadDistinct`).
pub(super) fn check_distinct_k_norm(
    config: &ModelConfig,
    l: usize,
    k_norm: Option<&[f32]>,
    n_kv_heads: usize,
) -> Result<(), LoadError> {
    let head_dim = config.layer_head_dims(l).k;
    match k_norm {
        Some(w) if w.len() != n_kv_heads * head_dim => Err(LoadError::UnsupportedFeature(
            config.name.to_string(),
            format!(
                "blk.{l}.attn_k_norm.weight length {} is not one row per KV head \
                     (n_kv_heads={n_kv_heads} x head_dim={head_dim}; the graph creates it \
                     {{head_dim, n_head_kv}})",
                w.len(),
            ),
        )),
        _ => Ok(()),
    }
}

/// A weighted K norm sized for this layer: one `head_dim`-long row
/// applied per head, or one weight over the whole `n_kv_heads *
/// head_dim` projection, `head_dim` the layer's own
/// (`crate::swa_head_dims`). llama.cpp's `create_tensor` refuses any
/// other length; here the row body would norm the wrong span.
pub(super) fn check_k_norm_width(
    config: &ModelConfig,
    l: usize,
    w: &[f32],
    head_dim: usize,
    n_kv_heads: usize,
) -> Result<(), LoadError> {
    if w.len() == head_dim || w.len() == n_kv_heads * head_dim {
        return Ok(());
    }
    Err(LoadError::UnsupportedFeature(
        config.name.to_string(),
        format!(
            "blk.{l}.attn_k_norm.weight length {} matches neither this layer's head_dim={head_dim} \
             nor n_kv_heads*head_dim={}",
            w.len(),
            n_kv_heads * head_dim
        ),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A sliding layer's K norm is `{8}` and a full layer's `{16}` on
    /// `domynedge`; a weight sized for the other kind of layer is
    /// refused naming the layer and both lengths it could have been.
    #[test]
    fn a_k_norm_sized_for_the_other_kind_of_layer_is_refused() {
        let c = crate::config::test_dense_fixture();
        assert!(check_k_norm_width(&c, 0, &[1.0; 8], 8, 2).is_ok());
        assert!(
            check_k_norm_width(&c, 0, &[1.0; 16], 8, 2).is_ok(),
            "the whole projection"
        );
        let err = check_k_norm_width(&c, 3, &[1.0; 12], 8, 1)
            .expect_err("refused")
            .to_string();
        assert!(err.contains("blk.3.attn_k_norm.weight length 12"), "{err}");
        assert!(err.contains("head_dim=8"), "{err}");
    }
}
