//! Value experts (MoVA): a routed bank of V projections.
//!
//! `src/models/k2-horizon.cpp:136-207` at the pin, on every routed layer
//! of a file that declares `{arch}.attention.value_expert_count`
//! (`:25-33,66,76-81,237,248`):
//!
//! ```text
//! logits  = attn_v_gate · x                       // x = attn_norm(h), {n_embd, n_value_expert}
//! probs   = gating(logits)                        // softmax or sigmoid, `expert_gating_func`
//! chosen  = top_k(probs + attn_v_gate.bias, k)    // the bias selects only (:151-158)
//! w       = probs[chosen]                         // renormalised, scaled (:163-176)
//! V       = sum_k w_k * silu(attn_v_exps[chosen_k] · x)   // :184-203, {n_embd, n_embd_v_gqa, n_value_expert}
//! ```
//!
//! In place of `wv · x`, and on THOSE layers only: a dense layer, or a
//! model with no routed FFN, projects V through `attn_v` as usual
//! (`:76-81`). The routing is `build_moe_ffn`'s, keyed by the same
//! `expert_gating_func`, `expert_weights_norm` and `expert_weights_scale`
//! the FFN experts read, so it is [`frink_moe::route_top_k_biased`] over
//! `ModelConfig::moe`; the projection is one matrix per expert with a
//! SiLU after it, and the weighted rows are summed in the order the
//! top-k returns them, as `:192-203` adds the views.
//!
//! [`ValueExperts`] is the bank on one layer (`AttnWeights::value_experts`),
//! and [`project_v_rows`] is the one place a host body asks for V: the
//! row body (`Decoder::project_qkv`), the batched prefill and the
//! multi-sequence body all call it, so none can project a routed layer
//! through `attn_v`. Such a layer carries no `attn_v`, and its `v_proj`
//! is an empty `{0, n_embd}` matrix that nothing reads. No fused kernel
//! routes V: `Decoder::metal_can_serve_scaled_layers` refuses a model
//! whose `ModelConfig::value_experts` is set, and the fused attention
//! view refuses a layer that carries a bank, so `-ngl` keeps such a model
//! on the host bodies on every backend.

use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::TensorSource;
use frink_moe::{GatingFunction, MoeLayerConfig, SelectionRule};

use crate::loader::{load_f32_vec_optional, load_weight_matrix, LoadError};
use crate::slot_bank::SlotBank;
use crate::value_embd::ValueInputs;

/// `{arch}.attention.value_expert_count` and `value_expert_used_count`
/// (`k2-horizon.cpp:25-33`), on a model that declares a bank.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ValueExpertCounts {
    pub count: usize,
    pub used: usize,
}

impl ValueExpertCounts {
    /// The counts as `k2-horizon.cpp:25-33` admits them: none (both
    /// absent or zero), or a bank of at most `LLAMA_MAX_EXPERTS` with
    /// between one and all of it used. Anything else is an assert there
    /// and a refusal here.
    pub fn from_keys(count: Option<u64>, used: Option<u64>) -> Result<Option<Self>, String> {
        let (count, used) = (count.unwrap_or(0), used.unwrap_or(0));
        if count == 0 {
            if used != 0 {
                return Err(format!(
                    "attention.value_expert_used_count is {used} with no value experts; \
                     k2-horizon.cpp:32 asserts it 0"
                ));
            }
            return Ok(None);
        }
        // `LLAMA_MAX_EXPERTS` (`llama-hparams.h`).
        if count > 512 {
            return Err(format!(
                "attention.value_expert_count {count} exceeds LLAMA_MAX_EXPERTS (512); \
                 k2-horizon.cpp:28 asserts it"
            ));
        }
        if used == 0 || used > count {
            return Err(format!(
                "attention.value_expert_used_count {used} is not between 1 and \
                 value_expert_count {count}; k2-horizon.cpp:29-30 asserts it"
            ));
        }
        Ok(Some(Self {
            count: count as usize,
            used: used as usize,
        }))
    }
}

/// One routed layer's value experts.
pub struct ValueExperts {
    /// `blk.N.attn_v_gate.weight`, `{n_embd, n_value_expert}` on disk.
    pub router: WeightMatrix,
    /// `blk.N.attn_v_gate.bias`, `TENSOR_NOT_REQUIRED` (`:78`): added to
    /// the selection scores only (`:151-158`).
    pub router_bias: Option<Vec<f32>>,
    /// `blk.N.attn_v_exps.weight` split per expert, `n_embd_v_gqa` rows
    /// of `n_embd` each (`crate::slot_bank`, which the per-token LoRA of
    /// `crate::adapter_switch` indexes the same way).
    pub experts: SlotBank,
    /// How many experts each token takes.
    pub used: usize,
}

impl std::fmt::Debug for ValueExperts {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ValueExperts")
            .field("experts", &self.experts.len())
            .field("used", &self.used)
            .field("router_bias", &self.router_bias.is_some())
            .finish()
    }
}

impl ValueExperts {
    /// Layer `l`'s bank, its three tensors as `k2-horizon.cpp:77-79`
    /// creates them: the router and the experts REQUIRED, the bias
    /// optional, each at the width the counts and the V width give.
    pub fn load(
        file: &impl TensorSource,
        l: usize,
        counts: ValueExpertCounts,
        hidden_dim: usize,
        v_width: usize,
    ) -> Result<Self, LoadError> {
        let shape_error = |what: String| {
            LoadError::UnsupportedFeature(
                "value experts".into(),
                format!("{what}; k2-horizon.cpp:77-79 creates it so"),
            )
        };
        let router = load_weight_matrix(file, &format!("blk.{l}.attn_v_gate.weight"))?;
        if router.rows() != counts.count || router.cols() != hidden_dim {
            return Err(shape_error(format!(
                "blk.{l}.attn_v_gate.weight is {}x{}, not {{n_embd {hidden_dim}, \
                 value_expert_count {}}}",
                router.cols(),
                router.rows(),
                counts.count
            )));
        }
        let router_bias = load_f32_vec_optional(file, &format!("blk.{l}.attn_v_gate.bias"))?;
        if let Some(b) = &router_bias {
            if b.len() != counts.count {
                return Err(shape_error(format!(
                    "blk.{l}.attn_v_gate.bias has {} values, not value_expert_count {}",
                    b.len(),
                    counts.count
                )));
            }
        }
        let experts = SlotBank::load(
            file,
            &format!("blk.{l}.attn_v_exps.weight"),
            counts.count,
            v_width,
            hidden_dim,
            "k2-horizon.cpp:79 {n_embd, n_embd_v_gqa, n_value_expert}",
        )?;
        Ok(Self {
            router,
            router_bias,
            experts,
            used: counts.used,
        })
    }

    /// [`Self::load`] where layer `l` has a bank (`counts` is `Some`),
    /// else `None`.
    pub fn load_for(
        file: &impl TensorSource,
        l: usize,
        counts: Option<ValueExpertCounts>,
        hidden_dim: usize,
        v_width: usize,
    ) -> Result<Option<Self>, LoadError> {
        counts
            .map(|c| Self::load(file, l, c, hidden_dim, v_width))
            .transpose()
    }

    /// The V width every expert writes.
    pub fn width(&self) -> usize {
        self.experts.rows()
    }

    /// One token's V from its normed input `x`.
    ///
    /// `:145-149` abort on any gating but softmax and sigmoid; the
    /// loader refuses the others before a bank is built, so the
    /// `SqrtSoftplus` arm is not reachable from a file.
    pub fn project(&self, x: &[f32], moe: &MoeLayerConfig) -> Vec<f32> {
        debug_assert!(matches!(
            moe.gating,
            GatingFunction::Softmax | GatingFunction::Sigmoid
        ));
        let logits = self.router.apply(x);
        let routing = frink_moe::route_top_k_biased(
            &logits,
            self.router_bias.as_deref(),
            SelectionRule::ValueRouter,
            self.used,
            moe.gating,
            moe.norm_topk_prob,
            moe.expert_weights_scale,
            frink_moe::RankedOn::this_run(),
        );
        let mut out: Option<Vec<f32>> = None;
        for (&e, &w) in routing.expert_ids.iter().zip(routing.weights.iter()) {
            // `:184-186`: the expert's row, its SiLU, its weight; then
            // `:198-203` add the weighted rows in top-k order.
            let row: Vec<f32> = self
                .experts
                .apply(e, x)
                .into_iter()
                .map(|v| frink_core::matmul::silu(v) * w)
                .collect();
            match out.as_mut() {
                None => out = Some(row),
                Some(acc) => {
                    for (a, r) in acc.iter_mut().zip(row) {
                        *a += r;
                    }
                }
            }
        }
        out.unwrap_or_else(|| vec![0.0; self.width()])
    }
}

/// `rows` tokens' V for one layer, `normed` holding their inputs back
/// to back: the layer's value experts where it has a bank, else
/// `v_proj` over the batch. Every host body takes V from here.
///
/// `acts` is the activation-quant pass the batched bodies share across
/// Q, K and V; a bank projects each row on its own and does not use it.
///
/// `vin` is what V reads besides `normed` (`crate::value_embd`): `x0`, the
/// embedding rows the body captured before layer 0
/// (`Decoder::value_residual_rows`), `None` for a model without a value
/// residual, and the rows layer 0 leaves for the layers after it
/// (`crate::value_anchor`). A layer that carries a lambda projects V from the mix of
/// the two (`crate::value_residual`), quantized on its own: `acts` is
/// `normed`'s.
pub(crate) fn project_v_rows(
    attn: &crate::decoder::AttnWeights,
    moe: &MoeLayerConfig,
    normed: &[f32],
    rows: usize,
    acts: Option<&frink_core::weight_matrix::BatchActs>,
    vin: ValueInputs<'_>,
) -> Vec<f32> {
    let x = normed;
    let mixed;
    let (normed, acts) = match attn.value_residual {
        Some(lambda) => {
            let x0 = vin.x0.expect(
                "a value-residual layer's body passes the embedding rows it captured \
                 (`Decoder::value_residual_rows`)",
            );
            mixed = crate::value_residual::mix_rows(normed, x0, lambda);
            (&mixed[..], None)
        }
        None => (normed, acts),
    };
    let mut v = match &attn.value_experts {
        Some(bank) => {
            let hidden = normed.len() / rows.max(1);
            let mut out = Vec::with_capacity(rows * bank.width());
            for x in normed.chunks_exact(hidden) {
                out.extend(bank.project(x, moe));
            }
            out
        }
        None => attn.v_proj.apply_batch_with_acts(normed, rows, acts),
    };
    if let Some(anchor) = &attn.value_anchor {
        anchor.apply(x, &mut v, rows, vin.anchor);
    }
    v
}

#[cfg(test)]
mod tests {
    use super::*;
    use frink_core::tensor::Tensor;

    fn m(rows: usize, cols: usize, seed: f32) -> WeightMatrix {
        let data = (0..rows * cols)
            .map(|i| ((i as f32 * 0.37 + seed).sin()) * 0.8)
            .collect();
        WeightMatrix::F32(Tensor::new(data, vec![rows, cols]))
    }

    fn moe(gating: GatingFunction, norm: bool, scale: f32) -> MoeLayerConfig {
        MoeLayerConfig {
            n_experts: 1,
            n_experts_active: 1,
            n_shared_experts: 0,
            hidden_dim: 5,
            expert_ffn_dim: 1,
            gating,
            norm_topk_prob: norm,
            expert_group_count: None,
            expert_group_used_count: None,
            selection: SelectionRule::BiasAfterGating,
            expert_weights_scale: scale,
            routed_weight_before_ffn: false,
        }
    }

    /// The bank against a hand-written transcription of `:143-203`:
    /// sigmoid probabilities, the bias on the selection only, the
    /// weights renormalised and scaled, `silu(W_e x) * w_e` summed.
    #[test]
    fn the_bank_is_the_graphs_routed_value() {
        let (hidden, width, n) = (5, 4, 4);
        let bank = ValueExperts {
            router: m(n, hidden, 0.3),
            router_bias: Some(vec![0.0, 0.9, -0.4, 0.2]),
            experts: SlotBank {
                slices: (0..n).map(|e| m(width, hidden, 1.0 + e as f32)).collect(),
            },
            used: 2,
        };
        let x: Vec<f32> = (0..hidden).map(|i| 0.4 * i as f32 - 0.7).collect();
        let cfg = moe(GatingFunction::Sigmoid, true, 2.5);
        let got = bank.project(&x, &cfg);

        let logits = bank.router.apply(&x);
        let probs: Vec<f32> = logits.iter().map(|l| 1.0 / (1.0 + (-l).exp())).collect();
        let bias = bank.router_bias.as_ref().unwrap();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| (probs[b] + bias[b]).total_cmp(&(probs[a] + bias[a])));
        let chosen = &order[..2];
        let sum: f32 = chosen.iter().map(|&e| probs[e]).sum();
        let mut want = vec![0.0f32; width];
        for &e in chosen {
            let w = probs[e] / sum * 2.5;
            for (o, v) in want.iter_mut().zip(bank.experts.apply(e, &x)) {
                *o += v / (1.0 + (-v).exp()) * w;
            }
        }
        for (g, w) in got.iter().zip(want.iter()) {
            assert!((g - w).abs() < 1e-5, "got {got:?}, want {want:?}");
        }
        // The bias steers the choice: without it another pair wins here.
        let unbiased = ValueExperts {
            router_bias: None,
            router: m(n, hidden, 0.3),
            experts: SlotBank {
                slices: (0..n).map(|e| m(width, hidden, 1.0 + e as f32)).collect(),
            },
            used: 2,
        };
        let worst = got
            .iter()
            .zip(unbiased.project(&x, &cfg))
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(worst > 1e-2, "the selection bias moved V by only {worst}");
    }

    /// The counts admit what `:25-33` admits and refuse the asserts.
    #[test]
    fn the_counts_are_the_loaders_asserts() {
        assert_eq!(ValueExpertCounts::from_keys(None, None), Ok(None));
        assert_eq!(ValueExpertCounts::from_keys(Some(0), Some(0)), Ok(None));
        assert_eq!(
            ValueExpertCounts::from_keys(Some(8), Some(2)),
            Ok(Some(ValueExpertCounts { count: 8, used: 2 }))
        );
        for (count, used, line) in [
            (Some(0), Some(1), ":32"),
            (Some(8), None, ":29-30"),
            (Some(8), Some(9), ":29-30"),
            (Some(513), Some(1), ":28"),
        ] {
            let got = ValueExpertCounts::from_keys(count, used).expect_err("refused");
            assert!(got.contains(line), "{count:?}/{used:?}: {got}");
        }
    }
}
