//! Loads `frink-models::glm52_decoder` weights from a GLM-5.2 GGUF
//! checkpoint, via `frink_gguf::TensorSource` -- the same trait
//! `frink-models::loader`'s generic GQA path and
//! `kimi_gguf_loader`'s Kimi K3 path both use. Follows
//! `kimi_gguf_loader.rs`'s dedicated-loader pattern (a hand-written
//! loader for an architecture whose MLA+DSA structure doesn't fit the
//! generic GQA loader), not `loader.rs`'s generic path.
//!
//! Every tensor name/shape here is confirmed against real, inspectable
//! upstream source, not guessed: `ggerganov/llama.cpp` PR #23346
//! (DeepSeek-V3.2's DSA graph builder, `src/models/deepseek32.cpp`,
//! which GLM-5.2's own model file is a fork of) and PR #25407
//! (GLM-5.2's `indexer_types` diff on top,
//! `src/models/glm-dsa.cpp::load_arch_tensors`'s real
//! `create_tensor(tn(LLM_TENSOR_...))` calls) -- fetched live via
//! `gh api -H "Accept: application/vnd.github.raw"
//! repos/ggerganov/llama.cpp/contents/src/models/glm-dsa.cpp` (rather
//! than `gh pr diff`, since PR #25407 doesn't touch most of these
//! `create_tensor` calls -- they predate it, inherited unchanged from
//! the DeepSeek-V3.2 fork point) and cross-checked against
//! `src/llama-arch.cpp`'s real `LLM_TENSOR_NAMES` table for the exact
//! on-disk name strings. This loader has NOT been run against a real
//! GLM-5.2 GGUF file (~744B params, no feasible download/quant exists
//! at a size this environment could hold) -- it is real, inspectable
//! code built from real upstream evidence, tested here against a small
//! synthetic on-disk fixture, the same rigor `kimi_gguf_loader.rs`
//! documents for its own untested-against-a-real-file status.
//!
//! One real, non-obvious fact this loader has to account for:
//! **the real on-disk `attn_k_b`/`attn_v_b` tensors are separate
//! per-head 3D tensors, not a combined 2D `kv_b_proj` the way Kimi K3's
//! real checkpoint stores it.** `attn_k_b`'s real ggml `ne[]` is
//! `[qk_nope_head_dim, kv_lora_rank, n_head]` -- llama.cpp applies it in
//! the "absorbed" direction (`ggml_mul_mat(wk_b, q_nope)`, projecting
//! the *query* into compressed space, a compute optimization) rather
//! than decompressing K directly. This loader instead TRANSPOSES each
//! head's slice at load time into `[qk_nope_head_dim, kv_lora_rank]`
//! (the direct decompression direction), so `glm_dsa`'s attention
//! forward pass can reuse the same un-absorbed math
//! `frink_models::mla` already has via `causal_mla_attention_sparse`,
//! instead of implementing a second, absorbed-computation attention
//! primitive purely for compute-efficiency parity with llama.cpp (which
//! this CPU reference implementation doesn't need). `attn_v_b`'s real
//! `ne[]` is `[kv_lora_rank, v_head_dim, n_head]`, which is *already*
//! in the needed decompression direction per head (`[v_head_dim,
//! kv_lora_rank]`) -- no transpose needed there. The transpose is only
//! implemented for F32/BF16 (this loader dequantizes to f32 first, then
//! transposes elementwise) -- a real, disclosed gap for quantized
//! `attn_k_b` tensors specifically, not silently wrong: `load_wk_b_head`
//! returns a clear `LoadError::UnsupportedDtype` for any other quant
//! kind rather than guessing.

use frink_core::tensor::Tensor;
use frink_core::weight_matrix::quant_kind_for;
use frink_core::weight_matrix::{WeightBytes, WeightMatrix};
use frink_gguf::{GgmlType, TensorSource};

use crate::glm_dsa::{Glm52AttnWeights, Glm52MlaConfig, IndexerConfig, IndexerWeights};
use crate::loader::LoadError;
use crate::loader::{find_info, load_f32_vec, load_weight_matrix, split_expert_tensor};

pub(crate) mod hparams;
pub use hparams::{read_glm52_hparams, Glm52FileMeta, Glm52GgufHparams};

/// Splits `blk.N.attn_k_b.weight` (real on-disk ggml `ne[]` =
/// `[qk_nope_head_dim, kv_lora_rank, n_head]`, i.e. per head, physically
/// `kv_lora_rank` rows of `qk_nope_head_dim` floats each) into per-head
/// `WeightMatrix`es, TRANSPOSED into `[qk_nope_head_dim, kv_lora_rank]`
/// -- see module doc comment for why. F32/BF16 only (a real, disclosed
/// gap for quantized `attn_k_b`, not a silent wrong-shape read).
fn load_wk_b_transposed(
    file: &impl TensorSource,
    name: &str,
    n_head: usize,
    qk_nope_head_dim: usize,
    kv_lora_rank: usize,
) -> Result<Vec<WeightMatrix>, LoadError> {
    let info = find_info(file, name)?;
    if info.shape.len() != 3
        || info.shape[0] as usize != qk_nope_head_dim
        || info.shape[1] as usize != kv_lora_rank
        || info.shape[2] as usize != n_head
    {
        return Err(LoadError::UnsupportedDtype(
            format!(
                "{name} (expected ne=[{qk_nope_head_dim}, {kv_lora_rank}, {n_head}], got {:?})",
                info.shape
            ),
            info.dtype,
        ));
    }
    if !matches!(info.dtype, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16) {
        return Err(LoadError::UnsupportedDtype(name.to_string(), info.dtype));
    }
    let all = load_f32_vec(file, name)?;
    let per_head = kv_lora_rank * qk_nope_head_dim;
    Ok((0..n_head)
        .map(|h| {
            let head_raw = &all[h * per_head..(h + 1) * per_head]; // [kv_lora_rank, qk_nope_head_dim] row-major
            let mut transposed = vec![0f32; per_head]; // [qk_nope_head_dim, kv_lora_rank] row-major
            for row in 0..kv_lora_rank {
                for col in 0..qk_nope_head_dim {
                    transposed[col * kv_lora_rank + row] = head_raw[row * qk_nope_head_dim + col];
                }
            }
            crate::loader::plain_float_matrix(
                info.dtype,
                Tensor::new(transposed, vec![qk_nope_head_dim, kv_lora_rank]),
            )
        })
        .collect())
}

/// Splits `blk.N.attn_v_b.weight` (real on-disk ggml `ne[]` =
/// `[kv_lora_rank, v_head_dim, n_head]`) into per-head `WeightMatrix`es
/// -- already in the needed decompression direction (`[v_head_dim,
/// kv_lora_rank]` per head), no transpose required, unlike `attn_k_b`.
fn load_wv_b(
    file: &impl TensorSource,
    name: &str,
    n_head: usize,
    kv_lora_rank: usize,
    v_head_dim: usize,
) -> Result<Vec<WeightMatrix>, LoadError> {
    let info = find_info(file, name)?;
    if info.shape.len() != 3
        || info.shape[0] as usize != kv_lora_rank
        || info.shape[1] as usize != v_head_dim
        || info.shape[2] as usize != n_head
    {
        return Err(LoadError::UnsupportedDtype(
            format!(
                "{name} (expected ne=[{kv_lora_rank}, {v_head_dim}, {n_head}], got {:?})",
                info.shape
            ),
            info.dtype,
        ));
    }
    match info.dtype {
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {
            let all = load_f32_vec(file, name)?;
            let per_head = kv_lora_rank * v_head_dim;
            Ok((0..n_head)
                .map(|h| {
                    crate::loader::plain_float_matrix(
                        info.dtype,
                        Tensor::new(
                            all[h * per_head..(h + 1) * per_head].to_vec(),
                            vec![v_head_dim, kv_lora_rank],
                        ),
                    )
                })
                .collect())
        }
        other => match quant_kind_for(other) {
            Some(kind) => {
                let (mmap, full_range) = file.tensor_mapped_range(name)?;
                crate::loader::register_resident(&mmap, &full_range);
                let bytes_per_head = (full_range.end - full_range.start) / n_head;
                Ok((0..n_head)
                    .map(|h| WeightMatrix::Quantized {
                        data: WeightBytes::Mapped {
                            mmap: std::sync::Arc::clone(&mmap),
                            range: (full_range.start + h * bytes_per_head)
                                ..(full_range.start + (h + 1) * bytes_per_head),
                        },
                        rows: v_head_dim,
                        cols: kv_lora_rank,
                        kind,
                    })
                    .collect())
            }
            None => Err(LoadError::UnsupportedDtype(name.to_string(), other)),
        },
    }
}

/// Loads one GLM-5.2 attention layer's weights. `is_full_indexer_layer`
/// controls whether the real (`TENSOR_NOT_REQUIRED`-flagged, but always
/// present for a "full" layer in a real checkpoint) indexer tensors are
/// read at all -- "shared" layers carry no indexer weights of their own
/// (see `glm_dsa`'s module doc comment point 1).
pub fn load_glm52_attn(
    file: &impl TensorSource,
    hp: &Glm52GgufHparams,
    layer_idx: usize,
    is_full_indexer_layer: bool,
) -> Result<Glm52AttnWeights, LoadError> {
    let l = layer_idx;
    let q_head_dim = hp.qk_nope_head_dim + hp.qk_rope_head_dim;

    let q_a_proj = load_weight_matrix(file, &format!("blk.{l}.attn_q_a.weight"))?;
    assert_eq!(
        q_a_proj.rows(),
        hp.q_lora_rank,
        "blk.{l}.attn_q_a.weight row count"
    );
    assert_eq!(
        q_a_proj.cols(),
        hp.hidden_dim,
        "blk.{l}.attn_q_a.weight col count"
    );

    let q_b_proj = load_weight_matrix(file, &format!("blk.{l}.attn_q_b.weight"))?;
    assert_eq!(
        q_b_proj.rows(),
        hp.num_heads * q_head_dim,
        "blk.{l}.attn_q_b.weight row count"
    );

    let kv_a_proj_with_mqa = load_weight_matrix(file, &format!("blk.{l}.attn_kv_a_mqa.weight"))?;
    assert_eq!(
        kv_a_proj_with_mqa.rows(),
        hp.kv_lora_rank + hp.qk_rope_head_dim,
        "blk.{l}.attn_kv_a_mqa.weight row count"
    );

    let wk_b = load_wk_b_transposed(
        file,
        &format!("blk.{l}.attn_k_b.weight"),
        hp.num_heads,
        hp.qk_nope_head_dim,
        hp.kv_lora_rank,
    )?;
    let wv_b = load_wv_b(
        file,
        &format!("blk.{l}.attn_v_b.weight"),
        hp.num_heads,
        hp.kv_lora_rank,
        hp.v_head_dim,
    )?;

    let o_proj = load_weight_matrix(file, &format!("blk.{l}.attn_output.weight"))?;
    assert_eq!(
        o_proj.rows(),
        hp.hidden_dim,
        "blk.{l}.attn_output.weight row count"
    );
    assert_eq!(
        o_proj.cols(),
        hp.num_heads * hp.v_head_dim,
        "blk.{l}.attn_output.weight col count"
    );

    let indexer = if is_full_indexer_layer {
        let k_norm_weight = load_f32_vec(file, &format!("blk.{l}.indexer.k_norm.weight"))?;
        let k_norm_bias = load_f32_vec(file, &format!("blk.{l}.indexer.k_norm.bias"))?;
        let proj = load_weight_matrix(file, &format!("blk.{l}.indexer.proj.weight"))?;
        assert_eq!(
            proj.rows(),
            hp.indexer_n_heads,
            "blk.{l}.indexer.proj.weight row count"
        );
        let attn_k = load_weight_matrix(file, &format!("blk.{l}.indexer.attn_k.weight"))?;
        assert_eq!(
            attn_k.rows(),
            hp.indexer_head_dim,
            "blk.{l}.indexer.attn_k.weight row count"
        );
        let attn_q_b = load_weight_matrix(file, &format!("blk.{l}.indexer.attn_q_b.weight"))?;
        assert_eq!(
            attn_q_b.rows(),
            hp.indexer_n_heads * hp.indexer_head_dim,
            "blk.{l}.indexer.attn_q_b.weight row count"
        );
        Some(IndexerWeights {
            k_norm_weight,
            k_norm_bias,
            proj,
            attn_k,
            attn_q_b,
        })
    } else {
        None
    };

    Ok(Glm52AttnWeights {
        q_a_proj,
        q_a_layernorm: load_f32_vec(file, &format!("blk.{l}.attn_q_a_norm.weight"))?,
        q_b_proj,
        kv_a_proj_with_mqa,
        kv_a_layernorm: load_f32_vec(file, &format!("blk.{l}.attn_kv_a_norm.weight"))?,
        wk_b,
        wv_b,
        o_proj,
        indexer,
    })
}

pub fn glm52_mla_config(hp: &Glm52GgufHparams) -> Glm52MlaConfig {
    Glm52MlaConfig {
        num_heads: hp.num_heads,
        q_lora_rank: hp.q_lora_rank,
        kv_lora_rank: hp.kv_lora_rank,
        qk_nope_head_dim: hp.qk_nope_head_dim,
        qk_rope_head_dim: hp.qk_rope_head_dim,
        v_head_dim: hp.v_head_dim,
        rope: crate::config::MlaRopeConfig {
            theta: hp.rope_theta,
        },
    }
}

pub fn glm52_indexer_config(hp: &Glm52GgufHparams) -> IndexerConfig {
    IndexerConfig {
        n_heads: hp.indexer_n_heads,
        head_dim: hp.indexer_head_dim,
        rope_dim: hp.indexer_rope_dim,
        top_k: hp.indexer_top_k,
        rope_theta: hp.rope_theta,
        // `build_norm(.., LLM_NORM, ..)` takes `hparams.f_norm_eps`
        // (`llama-graph.cpp:1779`), which the glm-dsa loader never reads
        // (`attention.layer_norm_epsilon` is not one of its keys), so it
        // stays at the zero `llama_hparams hparams = {}` gives it
        // (`llama-model.h:722`).
        k_norm_eps: 0.0,
    }
}

/// Loads one dense leading layer's feed-forward block (real tensor
/// names `blk.{bid}.ffn_{gate,down,up}` -- same convention every other
/// architecture's dense FFN uses in this codebase).
pub struct Glm52DenseFfnWeights {
    pub gate_proj: WeightMatrix,
    pub up_proj: WeightMatrix,
    pub down_proj: WeightMatrix,
}

pub fn load_glm52_dense_ffn(
    file: &impl TensorSource,
    layer_idx: usize,
) -> Result<Glm52DenseFfnWeights, LoadError> {
    let l = layer_idx;
    Ok(Glm52DenseFfnWeights {
        gate_proj: load_weight_matrix(file, &format!("blk.{l}.ffn_gate.weight"))?,
        up_proj: load_weight_matrix(file, &format!("blk.{l}.ffn_up.weight"))?,
        down_proj: load_weight_matrix(file, &format!("blk.{l}.ffn_down.weight"))?,
    })
}

/// One routed expert's gate/up/down weights (SwiGLU FFN) --
/// `frink_moe::ExpertWeights`'s field names/order.
pub struct Glm52MoeFfnWeights {
    pub router_weight: WeightMatrix,
    /// `exp_probs_b`, `TENSOR_NOT_REQUIRED` (`glm-dsa.cpp:141`).
    pub e_score_correction_bias: Option<Vec<f32>>,
    pub experts: Vec<frink_moe::ExpertWeights>,
    pub shared_expert: frink_moe::ExpertWeights,
}

pub fn load_glm52_moe_ffn(
    file: &impl TensorSource,
    hp: &Glm52GgufHparams,
    layer_idx: usize,
) -> Result<Glm52MoeFfnWeights, LoadError> {
    let l = layer_idx;
    let gate_exps =
        split_expert_tensor(file, &format!("blk.{l}.ffn_gate_exps.weight"), hp.n_experts)?;
    let down_exps =
        split_expert_tensor(file, &format!("blk.{l}.ffn_down_exps.weight"), hp.n_experts)?;
    let up_exps = split_expert_tensor(file, &format!("blk.{l}.ffn_up_exps.weight"), hp.n_experts)?;
    let experts = gate_exps
        .into_iter()
        .zip(down_exps)
        .zip(up_exps)
        .map(|((gate, down), up)| frink_moe::ExpertWeights { gate, up, down })
        .collect();

    let shared_expert = frink_moe::ExpertWeights {
        gate: load_weight_matrix(file, &format!("blk.{l}.ffn_gate_shexp.weight"))?,
        up: load_weight_matrix(file, &format!("blk.{l}.ffn_up_shexp.weight"))?,
        down: load_weight_matrix(file, &format!("blk.{l}.ffn_down_shexp.weight"))?,
    };

    Ok(Glm52MoeFfnWeights {
        router_weight: load_weight_matrix(file, &format!("blk.{l}.ffn_gate_inp.weight"))?,
        // `LLM_TENSOR_FFN_EXP_PROBS_B` is spelled `blk.%d.exp_probs_b`
        // on disk -- no `ffn_` prefix (llama-arch.cpp:416,
        // gguf-py/gguf/constants.py:1240). This asked for a name no real
        // checkpoint carries, and the synthetic fixture below wrote the
        // same wrong name, so the tests agreed with the bug. Optional, as
        // `glm-dsa.cpp:141` creates it `TENSOR_NOT_REQUIRED`.
        e_score_correction_bias: {
            let name = format!("blk.{l}.exp_probs_b.bias");
            match file.find_tensor(&name) {
                Some(_) => Some(load_f32_vec(file, &name)?),
                None => None,
            }
        },
        experts,
        shared_expert,
    })
}

fn load_embedding_tensor(
    file: &impl TensorSource,
    hidden_dim: usize,
) -> Result<frink_core::tensor::Tensor, LoadError> {
    let wm = load_weight_matrix(file, "token_embd.weight")?;
    let vocab = wm.rows();
    assert_eq!(wm.cols(), hidden_dim, "token_embd.weight col count");
    let mut data = vec![0f32; vocab * hidden_dim];
    for row in 0..vocab {
        let r = wm.dequant_row(row);
        data[row * hidden_dim..(row + 1) * hidden_dim].copy_from_slice(&r);
    }
    Ok(frink_core::tensor::Tensor::new(
        data,
        vec![vocab, hidden_dim],
    ))
}

/// Load a GLM-5.2 / GLM4-family GGUF into [`crate::engine::Glm52Engine`].
pub fn load_glm52_engine(
    file: &impl TensorSource,
) -> Result<crate::engine::Glm52Engine, LoadError> {
    use crate::glm52_decoder::{
        Glm52DecoderConfig, Glm52DecoderLayerWeights, Glm52DecoderWeights,
        Glm52DenseFfnWeights as DecDenseFfn, Glm52LayerFfn, Glm52MoeFfnWeights as DecMoeFfn,
    };

    let (hp, meta) = read_glm52_hparams(file)?;
    let embedding = load_embedding_tensor(file, hp.hidden_dim)?;
    let final_norm_weight = load_f32_vec(file, "output_norm.weight")?;
    // `glm-dsa.cpp:104-107`: tied when the file has no head
    // (`crate::required_tensors`).
    let output_head = crate::required_tensors::load_output_head(
        file,
        "glm-dsa",
        crate::required_tensors::output_head("glm-dsa"),
    )?;

    let mut layers = Vec::with_capacity(meta.n_layer);
    for layer_idx in 0..meta.n_layer {
        // Full or shared from the keys (`hparams::read_indexer_types`),
        // never from which tensors are present: a full layer missing its
        // indexer tensors is refused by name in `load_glm52_attn`.
        let is_full = meta.indexer_full[layer_idx];
        let attn = load_glm52_attn(file, &hp, layer_idx, is_full)?;
        // `glm-dsa.cpp:139`: dense below `leading_dense_block_count`, MoE
        // from there on, whatever tensors the file carries.
        let ffn = if layer_idx < meta.leading_dense {
            let d = load_glm52_dense_ffn(file, layer_idx)?;
            Glm52LayerFfn::Dense(Box::new(DecDenseFfn {
                gate_proj: d.gate_proj,
                up_proj: d.up_proj,
                down_proj: d.down_proj,
            }))
        } else {
            let m = load_glm52_moe_ffn(file, &hp, layer_idx)?;
            Glm52LayerFfn::Moe(Box::new(DecMoeFfn {
                router_weight: m.router_weight,
                e_score_correction_bias: m.e_score_correction_bias,
                experts: m.experts,
                shared_expert: m.shared_expert,
            }))
        };
        layers.push(Glm52DecoderLayerWeights {
            attn_norm_weight: load_f32_vec(file, &format!("blk.{layer_idx}.attn_norm.weight"))?,
            attn,
            ffn_norm_weight: load_f32_vec(file, &format!("blk.{layer_idx}.ffn_norm.weight"))?,
            ffn,
            is_full_indexer_layer: is_full,
        });
    }

    let weights = Glm52DecoderWeights {
        embedding,
        layers,
        final_norm_weight,
        output_head,
    };
    let cfg = Glm52DecoderConfig {
        rms_norm_eps: meta.rms_norm_eps,
        mla: glm52_mla_config(&hp),
        indexer: glm52_indexer_config(&hp),
        n_experts_active: meta.n_experts_active,
        gating: meta.gating,
        expert_weights_norm: meta.expert_weights_norm,
        expert_weights_scale: meta.expert_weights_scale,
        n_expert_groups: meta.n_expert_groups,
        n_group_used: meta.n_group_used,
    };
    Ok(crate::engine::Glm52Engine { weights, cfg })
}

#[cfg(test)]
mod tests;
