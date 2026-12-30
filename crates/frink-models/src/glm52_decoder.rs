//! A dedicated decoder for GLM-5.2's real architecture, separate from
//! `frink-models::decoder::Decoder` (the generic GQA path every other
//! preset uses) -- analogous to `kimi_decoder.rs`'s role for Kimi K3:
//! composes the already-independently-tested `glm_dsa` attention
//! module with a standard SwiGLU dense/MoE FFN into a real forward
//! pass, without touching the existing GQA decoder.
//!
//! Real per-layer flow, transcribed from `llama_model_glm_dsa::graph`'s
//! real per-layer loop in `src/models/glm-dsa.cpp` (confirmed against
//! both PR #23346's DeepSeek-V3.2 fork point and PR #25407's GLM-5.2
//! diff on top) -- notably **simpler** than Kimi K3's real per-layer
//! flow (`kimi_decoder.rs`'s module doc comment): no block-residual
//! scaffolding at all, an ordinary pre-norm transformer block:
//!
//! ```text
//! attn_in = rms_norm(hidden, attn_norm)
//! attn_out = glm52_attn_forward_token(attn_in)   // glm_dsa module
//! ffn_in = hidden + attn_out
//! ffn_out = rms_norm(ffn_in, ffn_norm) |> dense_or_moe_ffn
//! hidden = ffn_in + ffn_out
//! ```
//!
//! FFN: dense leading layers use ordinary SiLU-gated SwiGLU
//! (`ffn_gate`/`ffn_up`/`ffn_down`, `ggml`'s `LLM_FFN_SILU`/
//! `LLM_FFN_PAR` -- the same convention every other architecture's
//! dense FFN uses in this codebase, `frink_core::matmul::swiglu`). MoE
//! layers gate by the file's `expert_gating_func` (sigmoid when absent,
//! `glm-dsa.cpp:54-57`; GLM-5.2's `config.json` says `"scoring_func":
//! "sigmoid"`) with an optional aux-loss-free per-expert bias
//! (`exp_probs_b`, `noaux_tc`) plus a shared expert, reusing
//! `frink_moe::route_top_k_grouped_biased`/`run_expert`/
//! `combine_expert_outputs` directly rather than re-deriving that math
//! here: the router is the one the MLA engine and the generic decoder
//! call, `expert_group_count` filter included (#658).
//!
//! Not yet run against a real GLM-5.2 checkpoint (~744B params, no
//! feasible download in this environment) -- tested here against
//! synthetic weights only, cross-validated for the attention math via
//! `glm_dsa`'s own independent Python cross-check;
//! this module's own test additionally confirms the full decoder
//! (attention + both dense and MoE FFN branches, across a full/shared
//! indexer-layer pair) composes into a finite, real forward pass end
//! to end, the same rigor `kimi_decoder.rs`'s own test applies for
//! Kimi K3.

use frink_core::matmul::{rms_norm, swiglu};
use frink_core::tensor::Tensor;
use frink_core::weight_matrix::WeightMatrix;
use frink_moe::{
    combine_expert_outputs, route_top_k_grouped_biased, run_expert, ExpertWeights, GatingFunction,
    GluAct, SelectionRule,
};

use crate::glm_dsa::{Glm52AttnState, Glm52AttnWeights, Glm52MlaConfig, IndexerConfig};

/// The dense leading layer's feed-forward block (real tensor names
/// `blk.{bid}.ffn_{gate,down,up}`).
pub struct Glm52DenseFfnWeights {
    pub gate_proj: WeightMatrix,
    pub up_proj: WeightMatrix,
    pub down_proj: WeightMatrix,
}

impl Glm52DenseFfnWeights {
    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let gate = self.gate_proj.apply(x);
        let up = self.up_proj.apply(x);
        let combined = swiglu(&gate, &up);
        self.down_proj.apply(&combined)
    }
}

/// One MoE layer's real weights: routed experts (sigmoid gating +
/// aux-loss-free bias) plus a shared expert, always active.
pub struct Glm52MoeFfnWeights {
    pub router_weight: WeightMatrix,
    /// `exp_probs_b`, optional (`glm-dsa.cpp:141`).
    pub e_score_correction_bias: Option<Vec<f32>>,
    pub experts: Vec<ExpertWeights>,
    pub shared_expert: ExpertWeights,
    /// What the router chose, while somebody watches.
    pub routed: std::sync::Arc<crate::routing_counts::RoutingCounts>,
}

pub enum Glm52LayerFfn {
    Dense(Box<Glm52DenseFfnWeights>),
    Moe(Box<Glm52MoeFfnWeights>),
}

pub struct Glm52DecoderLayerWeights {
    pub attn_norm_weight: Vec<f32>,
    pub attn: Glm52AttnWeights,
    pub ffn_norm_weight: Vec<f32>,
    pub ffn: Glm52LayerFfn,
    /// Whether this layer's indexer is "full" (computes its own top-k)
    /// or "shared" (reuses the nearest preceding "full" layer's top-k)
    /// -- real per-layer `indexer_types` array, see `glm_dsa`'s module
    /// doc comment point 1. The very first layer processed must always
    /// be `true` (the real architecture guarantees this).
    pub is_full_indexer_layer: bool,
}

pub struct Glm52DecoderWeights {
    pub embedding: Tensor, // [vocab_size, hidden_dim]
    pub layers: Vec<Glm52DecoderLayerWeights>,
    pub final_norm_weight: Vec<f32>,
    pub output_head: WeightMatrix, // [vocab_size, hidden_dim]
}

pub struct Glm52DecoderConfig {
    pub rms_norm_eps: f32,
    pub mla: Glm52MlaConfig,
    pub indexer: IndexerConfig,
    pub n_experts_active: usize,
    /// `expert_gating_func` (sigmoid when absent, `glm-dsa.cpp:54-57`).
    pub gating: GatingFunction,
    /// `expert_weights_norm` / `expert_weights_scale` (`glm-dsa.cpp:37-38`;
    /// GLM-5.2's converter writes `norm_topk_prob` and
    /// `routed_scaling_factor = 2.5` there). A scale of 0 or 1 leaves the
    /// weights alone (`llama-graph.cpp:2367`).
    pub expert_weights_norm: bool,
    pub expert_weights_scale: f32,
    /// `expert_group_count` / `expert_group_used_count`, 0 when absent
    /// (`crate::expert_counts`): above one group, the top-k only reaches
    /// the `n_group_used` best groups (`llama-graph.cpp:2294-2316`, #658).
    pub n_expert_groups: usize,
    pub n_group_used: usize,
}

pub struct Glm52DecodeState {
    layer_states: Vec<Glm52AttnState>,
}

impl Glm52DecodeState {
    pub fn new(weights: &Glm52DecoderWeights) -> Self {
        Glm52DecodeState {
            layer_states: weights
                .layers
                .iter()
                .map(|_| Glm52AttnState::new())
                .collect(),
        }
    }
}

fn moe_ffn_forward(weights: &Glm52MoeFfnWeights, cfg: &Glm52DecoderConfig, x: &[f32]) -> Vec<f32> {
    let router_logits = weights.router_weight.apply(x);
    // `build_moe_ffn` (`glm-dsa.cpp:458-467`): the router the MLA engine
    // and the generic decoder's grouped arm call, group filter included.
    let decision = route_top_k_grouped_biased(
        &router_logits,
        weights.e_score_correction_bias.as_deref(),
        SelectionRule::BiasAfterGating,
        cfg.n_expert_groups,
        cfg.n_group_used,
        cfg.n_experts_active,
        cfg.gating,
        cfg.expert_weights_norm,
        cfg.expert_weights_scale,
    );
    weights.routed.observe_if_watched(&decision.expert_ids);
    let routed_outputs: Vec<(Vec<f32>, f32)> = decision
        .expert_ids
        .iter()
        .zip(decision.weights.iter())
        .map(|(&e, &w)| (run_expert(x, &weights.experts[e], GluAct::Swiglu), w))
        .collect();
    let shared_out = run_expert(x, &weights.shared_expert, GluAct::Swiglu);
    combine_expert_outputs(&routed_outputs, &[shared_out], x.len())
}

/// One decode step across every layer. `prev_top_k` is reset to `None`
/// at the start of this function (per-token-forward-pass scope, see
/// `glm_dsa::glm52_attn_forward_token`'s doc comment) -- it must not be
/// threaded in from a previous token.
pub fn glm52_forward_token(
    weights: &Glm52DecoderWeights,
    cfg: &Glm52DecoderConfig,
    token_id: usize,
    state: &mut Glm52DecodeState,
) -> Vec<f32> {
    let hidden_dim = weights.embedding.cols();
    let mut hidden = weights.embedding.row(token_id).to_vec();
    let mut prev_top_k: Option<Vec<usize>> = None;

    for (layer_idx, layer) in weights.layers.iter().enumerate() {
        let attn_in = rms_norm(&hidden, &layer.attn_norm_weight, cfg.rms_norm_eps);
        let attn_out = crate::glm_dsa::glm52_attn_forward_token(
            &layer.attn,
            &cfg.mla,
            &cfg.indexer,
            &attn_in,
            cfg.rms_norm_eps,
            layer.is_full_indexer_layer,
            &mut state.layer_states[layer_idx],
            &mut prev_top_k,
        );

        let mut ffn_in = hidden;
        for (f, a) in ffn_in.iter_mut().zip(attn_out.iter()) {
            *f += a;
        }

        let ffn_normed = rms_norm(&ffn_in, &layer.ffn_norm_weight, cfg.rms_norm_eps);
        let ffn_out = match &layer.ffn {
            Glm52LayerFfn::Dense(w) => w.forward(&ffn_normed),
            Glm52LayerFfn::Moe(w) => moe_ffn_forward(w, cfg, &ffn_normed),
        };

        let mut next_hidden = ffn_in;
        for (h, f) in next_hidden.iter_mut().zip(ffn_out.iter()) {
            *h += f;
        }
        hidden = next_hidden;
    }

    let final_normed = rms_norm(&hidden, &weights.final_norm_weight, cfg.rms_norm_eps);
    assert_eq!(final_normed.len(), hidden_dim);
    weights.output_head.apply(&final_normed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::MlaRopeConfig;
    use crate::glm_dsa::IndexerWeights;

    const HIDDEN_DIM: usize = 8;
    const EPS: f32 = 1e-5;
    const NUM_HEADS: usize = 2;
    const QK_NOPE: usize = 4;
    const QK_ROPE: usize = 4;
    const KV_LORA: usize = 4;
    const Q_LORA: usize = 6;
    const V_HEAD_DIM: usize = 3;
    const IDX_N_HEADS: usize = 2;
    const IDX_HEAD_DIM: usize = 4;
    const IDX_ROPE_DIM: usize = 2;
    const TOP_K: usize = 2;
    const MOE_HIDDEN_DIM: usize = 8;
    const MOE_FFN_DIM: usize = 3;
    const N_EXPERTS: usize = 4;
    const N_EXPERTS_ACTIVE: usize = 2;
    const OUTPUT_VOCAB: usize = 5;
    const DENSE_FFN_DIM: usize = 5;

    fn wm(data: Vec<f32>, rows: usize, cols: usize) -> WeightMatrix {
        assert_eq!(data.len(), rows * cols);
        WeightMatrix::F32(Tensor::new(data, vec![rows, cols]))
    }

    // Small deterministic pseudo-random generator (no external RNG
    // dependency needed for a purely-structural synthetic test) --
    // same style used elsewhere in this codebase's synthetic fixtures.
    fn synth(seed: usize, n: usize) -> Vec<f32> {
        (0..n)
            .map(|i| (((seed * 131 + i * 17 + 7) % 23) as f32 * 0.05) - 0.55)
            .collect()
    }

    fn make_attn_weights(seed: usize, is_full: bool) -> Glm52AttnWeights {
        let q_head_dim = QK_NOPE + QK_ROPE;
        Glm52AttnWeights {
            q_a_proj: wm(synth(seed + 1, Q_LORA * HIDDEN_DIM), Q_LORA, HIDDEN_DIM),
            q_a_layernorm: vec![1.0; Q_LORA],
            q_b_proj: wm(
                synth(seed + 2, NUM_HEADS * q_head_dim * Q_LORA),
                NUM_HEADS * q_head_dim,
                Q_LORA,
            ),
            kv_a_proj_with_mqa: wm(
                synth(seed + 3, (KV_LORA + QK_ROPE) * HIDDEN_DIM),
                KV_LORA + QK_ROPE,
                HIDDEN_DIM,
            ),
            kv_a_layernorm: vec![1.0; KV_LORA],
            wk_b: (0..NUM_HEADS)
                .map(|h| wm(synth(seed + 4 + h, QK_NOPE * KV_LORA), QK_NOPE, KV_LORA))
                .collect(),
            wv_b: (0..NUM_HEADS)
                .map(|h| {
                    wm(
                        synth(seed + 6 + h, V_HEAD_DIM * KV_LORA),
                        V_HEAD_DIM,
                        KV_LORA,
                    )
                })
                .collect(),
            o_proj: wm(
                synth(seed + 8, HIDDEN_DIM * NUM_HEADS * V_HEAD_DIM),
                HIDDEN_DIM,
                NUM_HEADS * V_HEAD_DIM,
            ),
            indexer: if is_full {
                Some(IndexerWeights {
                    k_norm_weight: vec![1.0; IDX_HEAD_DIM],
                    k_norm_bias: vec![0.0; IDX_HEAD_DIM],
                    proj: wm(
                        synth(seed + 9, IDX_N_HEADS * HIDDEN_DIM),
                        IDX_N_HEADS,
                        HIDDEN_DIM,
                    ),
                    attn_k: wm(
                        synth(seed + 10, IDX_HEAD_DIM * HIDDEN_DIM),
                        IDX_HEAD_DIM,
                        HIDDEN_DIM,
                    ),
                    attn_q_b: wm(
                        synth(seed + 11, IDX_N_HEADS * IDX_HEAD_DIM * Q_LORA),
                        IDX_N_HEADS * IDX_HEAD_DIM,
                        Q_LORA,
                    ),
                })
            } else {
                None
            },
        }
    }

    fn make_weights() -> Glm52DecoderWeights {
        let layer0 = Glm52DecoderLayerWeights {
            attn_norm_weight: vec![1.0; HIDDEN_DIM],
            attn: make_attn_weights(100, true),
            ffn_norm_weight: vec![1.0; HIDDEN_DIM],
            ffn: Glm52LayerFfn::Dense(Box::new(Glm52DenseFfnWeights {
                gate_proj: wm(
                    synth(200, DENSE_FFN_DIM * HIDDEN_DIM),
                    DENSE_FFN_DIM,
                    HIDDEN_DIM,
                ),
                up_proj: wm(
                    synth(201, DENSE_FFN_DIM * HIDDEN_DIM),
                    DENSE_FFN_DIM,
                    HIDDEN_DIM,
                ),
                down_proj: wm(
                    synth(202, HIDDEN_DIM * DENSE_FFN_DIM),
                    HIDDEN_DIM,
                    DENSE_FFN_DIM,
                ),
            })),
            is_full_indexer_layer: true,
        };

        let expert = |seed: usize| ExpertWeights {
            gate: wm(
                synth(seed, MOE_FFN_DIM * MOE_HIDDEN_DIM),
                MOE_FFN_DIM,
                MOE_HIDDEN_DIM,
            ),
            up: wm(
                synth(seed + 1, MOE_FFN_DIM * MOE_HIDDEN_DIM),
                MOE_FFN_DIM,
                MOE_HIDDEN_DIM,
            ),
            down: wm(
                synth(seed + 2, MOE_HIDDEN_DIM * MOE_FFN_DIM),
                MOE_HIDDEN_DIM,
                MOE_FFN_DIM,
            ),
        };

        let layer1 = Glm52DecoderLayerWeights {
            attn_norm_weight: vec![1.0; HIDDEN_DIM],
            attn: make_attn_weights(300, false),
            ffn_norm_weight: vec![1.0; HIDDEN_DIM],
            ffn: Glm52LayerFfn::Moe(Box::new(Glm52MoeFfnWeights {
                routed: crate::routing_counts::RoutingCounts::for_onlookers(N_EXPERTS),
                router_weight: wm(synth(400, N_EXPERTS * HIDDEN_DIM), N_EXPERTS, HIDDEN_DIM),
                e_score_correction_bias: Some(vec![0.0; N_EXPERTS]),
                experts: (0..N_EXPERTS).map(|e| expert(500 + e * 10)).collect(),
                shared_expert: expert(900),
            })),
            is_full_indexer_layer: false,
        };

        Glm52DecoderWeights {
            embedding: Tensor::new(
                synth(1000, OUTPUT_VOCAB * HIDDEN_DIM),
                vec![OUTPUT_VOCAB, HIDDEN_DIM],
            ),
            layers: vec![layer0, layer1],
            final_norm_weight: vec![1.0; HIDDEN_DIM],
            output_head: wm(
                synth(1100, OUTPUT_VOCAB * HIDDEN_DIM),
                OUTPUT_VOCAB,
                HIDDEN_DIM,
            ),
        }
    }

    fn decoder_cfg() -> Glm52DecoderConfig {
        Glm52DecoderConfig {
            rms_norm_eps: EPS,
            mla: Glm52MlaConfig {
                num_heads: NUM_HEADS,
                q_lora_rank: Q_LORA,
                kv_lora_rank: KV_LORA,
                qk_nope_head_dim: QK_NOPE,
                qk_rope_head_dim: QK_ROPE,
                v_head_dim: V_HEAD_DIM,
                rope: MlaRopeConfig {
                    theta: 8_000_000.0,
                    layout: crate::config::RopeLayout::Norm,
                },
            },
            indexer: IndexerConfig {
                n_heads: IDX_N_HEADS,
                head_dim: IDX_HEAD_DIM,
                rope_dim: IDX_ROPE_DIM,
                top_k: TOP_K,
                rope_theta: 8_000_000.0,
                k_norm_eps: EPS,
            },
            n_experts_active: N_EXPERTS_ACTIVE,
            gating: GatingFunction::Sigmoid,
            expert_weights_norm: true,
            expert_weights_scale: 2.5,
            n_expert_groups: 0,
            n_group_used: 0,
        }
    }

    /// One GLM-5.2 decode step enters the CPU worker pool once.
    ///
    /// GLM-5.2 has no checkpoint this machine can load -- the `glm_5_2`
    /// preset is a sketch, not proof of real-checkpoint support -- so
    /// the instance is the same synthetic two-layer stack the tests
    /// above use. The count does not depend on the weights: it is how
    /// many times the driving thread crossed rayon's cold submission
    /// path, which before `engine/entry.rs` was once per parallel
    /// region and is now once per step.
    ///
    /// Sabotage: drop the `par::on_workers` from
    /// `Engine::forward_token` and this goes red with the region count.
    #[test]
    fn one_glm52_decode_step_enters_the_pool_once() {
        crate::engine::assert_one_pool_entry_per_step(
            &crate::Glm52Engine {
                weights: make_weights(),
                cfg: decoder_cfg(),
            },
            0,
        );
    }

    /// `expert_group_count` binds on this engine as `build_moe_ffn`
    /// applies it (`llama-graph.cpp:2294-2316`): two groups of two, one
    /// kept, so the routed pair comes from one group. The router reads
    /// `x[0]` alone, giving logits `[3, -3, 2, 1.5]`: the ungrouped
    /// top two are experts 0 and 2, but group {2, 3} wins on its top-two
    /// sum (sigmoid 0.88 + 0.82 against 0.95 + 0.05), so the grouped
    /// pair is 2 and 3. The engine ignored both keys until #658.
    #[test]
    fn expert_groups_confine_the_routed_experts_to_the_kept_group() {
        let mut weights = make_weights();
        let Glm52LayerFfn::Moe(moe) = weights.layers.pop().expect("two layers").ffn else {
            panic!("layer 1 is the MoE layer");
        };
        let mut moe = *moe;
        let logits = [3.0f32, -3.0, 2.0, 1.5];
        let mut router = vec![0.0; N_EXPERTS * HIDDEN_DIM];
        for (e, &l) in logits.iter().enumerate() {
            router[e * HIDDEN_DIM] = l;
        }
        moe.router_weight = wm(router, N_EXPERTS, HIDDEN_DIM);
        moe.e_score_correction_bias = Some(vec![0.0; N_EXPERTS]);
        let mut x = vec![0.0; HIDDEN_DIM];
        x[0] = 1.0;
        let expected = |ids: [usize; 2]| {
            let sig = |l: f32| 1.0 / (1.0 + (-l).exp());
            let sum: f32 = ids.iter().map(|&e| sig(logits[e])).sum();
            let routed: Vec<(Vec<f32>, f32)> = ids
                .iter()
                .map(|&e| {
                    (
                        run_expert(&x, &moe.experts[e], GluAct::Swiglu),
                        sig(logits[e]) / sum * 2.5,
                    )
                })
                .collect();
            let shared = run_expert(&x, &moe.shared_expert, GluAct::Swiglu);
            combine_expert_outputs(&routed, &[shared], x.len())
        };
        let close = |a: &[f32], b: &[f32]| a.iter().zip(b).all(|(p, q)| (p - q).abs() < 1e-6);

        let mut cfg = decoder_cfg();
        let flat = moe_ffn_forward(&moe, &cfg, &x);
        assert!(close(&flat, &expected([0, 2])), "ungrouped: experts 0, 2");
        cfg.n_expert_groups = 2;
        cfg.n_group_used = 1;
        let grouped = moe_ffn_forward(&moe, &cfg, &x);
        assert!(close(&grouped, &expected([2, 3])), "grouped: experts 2, 3");
        assert!(!close(&grouped, &flat), "the filter binds");
    }

    /// The loader carries the two keys to the router config the test
    /// above exercises.
    #[test]
    fn the_glm52_loader_reads_the_group_keys() {
        use frink_gguf::GgufValue::U32;
        let file = crate::glm52_gguf_loader::hparams::converter_keys(&[
            ("expert_group_count", Some(U32(2))),
            ("expert_group_used_count", Some(U32(1))),
        ]);
        let (_, meta) = crate::glm52_gguf_loader::read_glm52_hparams(&file).expect("reads");
        assert_eq!((meta.n_expert_groups, meta.n_group_used), (2, 1));
    }

    #[test]
    fn two_mixed_layers_run_end_to_end_across_three_tokens() {
        let weights = make_weights();
        let cfg = decoder_cfg();
        let mut state = Glm52DecodeState::new(&weights);

        for token_id in 0..3 {
            let logits = glm52_forward_token(&weights, &cfg, token_id % OUTPUT_VOCAB, &mut state);
            assert_eq!(logits.len(), OUTPUT_VOCAB);
            assert!(
                logits.iter().all(|v| v.is_finite()),
                "token {token_id}: logits must be finite, got {logits:?}"
            );
        }
    }

    #[test]
    fn shared_layer_without_a_prior_full_layer_in_the_same_token_panics() {
        // Build a decoder whose only layer is "shared" -- violates the
        // real architecture's invariant that the first layer processed
        // is always "full" (see `glm_dsa`'s module doc comment). Must
        // panic loudly, matching the real `GGML_ASSERT`, not silently
        // produce wrong output.
        let mut weights = make_weights();
        weights.layers.truncate(1);
        weights.layers[0].is_full_indexer_layer = false;
        weights.layers[0].attn.indexer = None;

        let cfg = decoder_cfg();
        let mut state = Glm52DecodeState::new(&weights);

        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            glm52_forward_token(&weights, &cfg, 0, &mut state)
        }));
        assert!(
            result.is_err(),
            "a lone \"shared\" layer with no preceding \"full\" layer must panic"
        );
    }
}
