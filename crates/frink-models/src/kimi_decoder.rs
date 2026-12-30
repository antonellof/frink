//! A dedicated decoder for Kimi K3's real hybrid architecture, separate
//! from `frink-models::decoder::Decoder` (which every GQA-only preset
//! -- GLM-5.2, DeepSeek V4 Pro, the test fixtures -- uses and which
//! `frink-cli`, `frink-server`, `prefix_cache`, and `speculative` all
//! depend on): this module composes the already-independently-tested
//! `kda`, `mla`, `latent_moe`, `block_residual`, and
//! `frink_core::situ_and_mul` pieces into a real forward pass, without
//! touching any of that existing, production-quality GQA code path (a
//! shared, polymorphic `Decoder` was judged too risky to attempt
//! without a way to verify it end to end).
//!
//! Real per-layer flow, transcribed from `KimiDecoderLayer.forward`'s
//! `_forward_attn_residual` path (the one Kimi K3 actually runs, since
//! `attn_res_block_size`=12 is set in its real config) in
//! `modeling_kimi_linear.py`:
//!
//! ```text
//! prefix_sum = hidden
//! blended = block_residual.is_empty() ? prefix_sum : apply_attn_res(prefix_sum, block_residual, self_attn_res_*)
//! if layer_idx % attn_res_block_size == 0 { block_residual.push(prefix_sum); prefix_sum = None }
//! attn_out = kda_or_mla(rms_norm(blended, input_layernorm))
//! prefix_sum = (prefix_sum is None) ? attn_out : prefix_sum + attn_out
//! blended2 = apply_attn_res(prefix_sum, block_residual, mlp_res_*)   // block_residual may have just grown above
//! ffn_out = dense_or_moe(rms_norm(blended2, post_attention_layernorm))
//! hidden = prefix_sum + ffn_out
//! ```
//!
//! One real, non-obvious fact confirmed by reading
//! `KimiLinearModel.forward` (not just the per-layer code): `block_residual`
//! is freshly re-initialized to *empty* inside `forward()`, i.e. once
//! per forward call -- for single-token incremental decode (what this
//! module implements), that means every decode step starts with an
//! empty `block_residual`, not a value carried over from the previous
//! token. `KimiDecodeState` therefore only needs to carry each layer's
//! own attention state (`kda::KdaState` or MLA's growable K/V buffers),
//! not any block-residual bookkeeping across positions.

use frink_core::expert_store::StoreWatch;
use frink_core::matmul::{rms_norm, situ_and_mul};
use frink_core::tensor::Tensor;
use frink_core::weight_matrix::WeightMatrix;

use crate::block_residual::apply_attn_res;
use crate::kda::{self, KdaAttnWeights, KdaState};
use crate::latent_moe::{self, KimiLatentMoeWeights, KimiMoeConfig};
use crate::mla::{self, MlaAttnWeights};

pub enum KimiLayerAttention {
    Kda(Box<KdaAttnWeights>),
    Mla(Box<MlaAttnWeights>),
}

/// `KimiMLP` used directly on the full hidden dimension -- the sole
/// dense leading layer's feed-forward block (`n_dense_leading_layers`=1
/// for Kimi K3).
pub struct DenseMlpWeights {
    pub gate_proj: WeightMatrix,
    pub up_proj: WeightMatrix,
    pub down_proj: WeightMatrix,
}

impl DenseMlpWeights {
    pub(crate) fn forward(&self, x: &[f32], situ_beta: f32, situ_linear_beta: f32) -> Vec<f32> {
        let gate = self.gate_proj.apply(x);
        let up = self.up_proj.apply(x);
        let combined = situ_and_mul(&gate, &up, situ_beta, situ_linear_beta);
        self.down_proj.apply(&combined)
    }
}

pub enum KimiLayerFfn {
    Dense(Box<DenseMlpWeights>),
    Moe(Box<KimiLatentMoeWeights>),
}

pub struct KimiDecoderLayerWeights {
    pub input_layernorm_weight: Vec<f32>,
    pub attn: KimiLayerAttention,
    pub post_attention_layernorm_weight: Vec<f32>,
    pub ffn: KimiLayerFfn,
    /// Block-residual weights -- present on every real layer (confirmed
    /// against a real shard header), used twice per layer (once before
    /// attention, once before the FFN).
    pub self_attention_res_norm_weight: Vec<f32>,
    pub self_attention_res_proj_weight: Vec<f32>,
    pub mlp_res_norm_weight: Vec<f32>,
    pub mlp_res_proj_weight: Vec<f32>,
}

pub struct KimiDecoderWeights {
    pub embedding: Tensor, // [vocab_size, hidden_dim]
    pub layers: Vec<KimiDecoderLayerWeights>,
    pub output_attn_res_norm_weight: Vec<f32>,
    pub output_attn_res_proj_weight: Vec<f32>,
    pub final_norm_weight: Vec<f32>,
    pub output_head: WeightMatrix, // [vocab_size, hidden_dim]
}

impl KimiDecoderWeights {
    /// The layers that route and the one store they share when they stream
    /// ([`crate::Engine::expert_map`]).
    pub(crate) fn expert_map(&self, moe: &KimiMoeConfig) -> crate::ExpertMap {
        use crate::latent_moe::KimiExpertBacking;
        let mut map = crate::ExpertMap::none(crate::engine::Placement::products());
        for (block, l) in self.layers.iter().enumerate() {
            let KimiLayerFfn::Moe(m) = &l.ffn else {
                continue;
            };
            map.layers.push(crate::engine::RoutedLayer {
                block,
                used: moe.n_experts_active,
                counts: std::sync::Arc::clone(&m.routed),
            });
            if let KimiExpertBacking::Stored { store, .. } = &m.experts {
                map.store.get_or_insert_with(|| {
                    std::sync::Arc::clone(store) as std::sync::Arc<dyn StoreWatch>
                });
            }
        }
        map
    }
}

pub struct KimiDecoderConfig {
    pub attn_res_block_size: usize,
    pub rms_norm_eps: f32,
    pub situ_beta: f32,
    pub situ_linear_beta: f32,
    pub moe: KimiMoeConfig,
}

pub enum KimiLayerState {
    Kda(KdaState),
    Mla {
        k_cache: Vec<f32>,
        v_cache: Vec<f32>,
    },
}

pub struct KimiDecodeState {
    layer_states: Vec<KimiLayerState>,
}

impl KimiDecodeState {
    /// Builds fresh (all-zero/empty) per-layer state matching each
    /// layer's real attention kind, as declared by `weights.layers`.
    pub fn new(weights: &KimiDecoderWeights, kda_cfg: &crate::config::KdaConfig) -> Self {
        let layer_states = weights
            .layers
            .iter()
            .map(|l| match &l.attn {
                KimiLayerAttention::Kda(_) => KimiLayerState::Kda(KdaState::new(kda_cfg)),
                KimiLayerAttention::Mla(_) => KimiLayerState::Mla {
                    k_cache: Vec::new(),
                    v_cache: Vec::new(),
                },
            })
            .collect();
        KimiDecodeState { layer_states }
    }
}

/// One decode step across every layer.
pub fn kimi_forward_token(
    weights: &KimiDecoderWeights,
    cfg: &KimiDecoderConfig,
    mla_cfg: &crate::config::MlaConfig,
    kda_cfg: &crate::config::KdaConfig,
    token_id: usize,
    state: &mut KimiDecodeState,
) -> Vec<f32> {
    let hidden_dim = weights.embedding.cols();
    let mut hidden = weights.embedding.row(token_id).to_vec();
    // Fresh every call -- see module doc comment for why this is real,
    // not a simplification: `KimiLinearModel.forward` re-initializes
    // `block_residual` to empty on every forward call.
    let mut block_residual: Vec<f32> = Vec::new();

    for (layer_idx, layer) in weights.layers.iter().enumerate() {
        let prefix_sum_pre_blend = hidden.clone();

        let blended = if block_residual.is_empty() {
            prefix_sum_pre_blend.clone()
        } else {
            apply_attn_res(
                &prefix_sum_pre_blend,
                &block_residual,
                &layer.self_attention_res_norm_weight,
                &layer.self_attention_res_proj_weight,
                cfg.rms_norm_eps,
            )
        };

        let mut prefix_sum: Option<Vec<f32>> = Some(prefix_sum_pre_blend.clone());
        if layer_idx % cfg.attn_res_block_size == 0 {
            block_residual.extend_from_slice(&prefix_sum_pre_blend);
            prefix_sum = None;
        }

        let normed = rms_norm(&blended, &layer.input_layernorm_weight, cfg.rms_norm_eps);
        let attn_out = match (&layer.attn, &mut state.layer_states[layer_idx]) {
            (KimiLayerAttention::Kda(w), KimiLayerState::Kda(s)) => {
                kda::kda_forward_token(w, kda_cfg, &normed, cfg.rms_norm_eps, s)
            }
            (KimiLayerAttention::Mla(w), KimiLayerState::Mla { k_cache, v_cache }) => {
                mla::mla_forward_token(
                    w,
                    mla_cfg,
                    None,
                    &normed,
                    cfg.rms_norm_eps,
                    k_cache,
                    v_cache,
                )
            }
            _ => unreachable!("layer attention kind and decode state kind must always match"),
        };

        let mut prefix_sum = match prefix_sum {
            Some(mut ps) => {
                for (p, a) in ps.iter_mut().zip(attn_out.iter()) {
                    *p += a;
                }
                ps
            }
            None => attn_out,
        };

        let blended2 = apply_attn_res(
            &prefix_sum,
            &block_residual,
            &layer.mlp_res_norm_weight,
            &layer.mlp_res_proj_weight,
            cfg.rms_norm_eps,
        );
        let normed2 = rms_norm(
            &blended2,
            &layer.post_attention_layernorm_weight,
            cfg.rms_norm_eps,
        );
        let ffn_out = match &layer.ffn {
            KimiLayerFfn::Dense(w) => w.forward(&normed2, cfg.situ_beta, cfg.situ_linear_beta),
            KimiLayerFfn::Moe(w) => latent_moe::kimi_latent_moe_forward(w, &cfg.moe, &normed2),
        };

        for (p, f) in prefix_sum.iter_mut().zip(ffn_out.iter()) {
            *p += f;
        }
        hidden = prefix_sum;
    }

    if !block_residual.is_empty() {
        hidden = apply_attn_res(
            &hidden,
            &block_residual,
            &weights.output_attn_res_norm_weight,
            &weights.output_attn_res_proj_weight,
            cfg.rms_norm_eps,
        );
    }

    let final_normed = rms_norm(&hidden, &weights.final_norm_weight, cfg.rms_norm_eps);
    assert_eq!(final_normed.len(), hidden_dim);
    weights.output_head.apply(&final_normed)
}

#[cfg(test)]
mod tests;
