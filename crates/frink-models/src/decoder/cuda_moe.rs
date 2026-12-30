//! A CUDA MoE layer whose experts run on the device outside the
//! resident stack: the stack's own launches, not a second kernel
//! family (#405).
//!
//! A routed layer that falls out of the stack -- a layer with shared
//! experts, a sandwich norm, a down scale, a dense bias, a routed
//! weight applied before the FFN, a router that reads anything but
//! the normed FFN input, or one whose experts were not packed
//! contiguously at load -- used to run each routed expert on the host
//! one at a time. This runs the experts on the device through the same
//! matvecs and grouped GEMMs the stack runs, so the layer keeps one
//! device round trip for its experts instead of `top_k` per token per
//! layer.
//!
//! What stays on the host is the routing, the shared experts and the
//! post-processing, exactly as the stack's host routing leaves them.

use frink_cuda::prefill::ExpertProjCuda;

use super::cuda_prefill::{cuda_glu, proj_view, warn_once};
use super::{Decoder, ExpertBacking, LayerWeights};

impl Decoder {
    /// Every routed slot of `batch_size` rows of `routed_input` through
    /// the layer's experts on the device. `ids[t * k + j]` is token
    /// `t`'s `j`-th chosen expert, with its routing weight in
    /// `weights`. Returns the summed, weighted experts per token,
    /// `[batch_size][hidden_dim]`, or `None` for the layer to keep on
    /// the host.
    pub(super) fn try_cuda_moe_routed(
        layer: &LayerWeights,
        routed_input: &[f32],
        batch_size: usize,
        ids: &[usize],
        weights: &[f32],
        act: frink_moe::GluAct,
    ) -> Option<Vec<f32>> {
        if !frink_core::weight_matrix::cuda_dense_enabled()
            || ids.is_empty()
            || ids.len() != weights.len()
            || !ids.len().is_multiple_of(batch_size)
        {
            return None;
        }
        let k = ids.len() / batch_size;
        let hidden_dim = routed_input.len() / batch_size;
        if hidden_dim * batch_size != routed_input.len() {
            return None;
        }
        // The grouped GEMM at a batch is the tensor-core one.
        if batch_size > 1 && !frink_cuda::prefill::routed_batch_supported() {
            return None;
        }
        let glu = cuda_glu(act.fused_kernel_gelu_flag())?;
        let ExpertBacking::Resident(experts) = &layer.moe.experts else {
            return None;
        };
        let mut picks = Vec::with_capacity(ids.len());
        for (i, &eid) in ids.iter().enumerate() {
            let ex = experts.get(eid)?;
            let gate = proj_view(&ex.gate, batch_size)?;
            let up = proj_view(&ex.up, batch_size)?;
            let down = proj_view(&ex.down, batch_size)?;
            picks.push((
                ExpertProjCuda {
                    gate,
                    up,
                    down,
                    bias: None,
                },
                weights[i],
            ));
        }
        let ffn_dim = experts.first()?.gate.rows();
        let out = match frink_cuda::prefill::launch_routed(
            &picks,
            glu,
            routed_input,
            batch_size,
            hidden_dim,
            ffn_dim,
            k,
        ) {
            Ok(out) => out,
            Err(e) => {
                warn_once(&format!(
                    "frink: CUDA routed experts declined, the host runs them: {e}"
                ));
                return None;
            }
        };
        Some(out)
    }
}

/// The wrapper's fences, pinned on the host through the same call the
/// FFN bodies make. No CUDA build here, so the first fence declines
/// before the layer is read; the remaining fences run on the layer
/// itself.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_empty_routing_and_mismatch_fences_decline_before_the_device() {
        frink_core::weight_matrix::pin_host_backend();
        let decoder = Decoder::new_random_small(tiny_config(), 1, 16);
        let layer = &decoder.layers[0];
        // The empty-routing fence.
        assert!(Decoder::try_cuda_moe_routed(
            layer,
            &[0f32; 16],
            1,
            &[],
            &[],
            frink_moe::GluAct::Swiglu
        )
        .is_none());
        // The batch/input mismatch fence: one id for two rows.
        assert!(Decoder::try_cuda_moe_routed(
            layer,
            &[0f32; 32],
            2,
            &[0],
            &[1.0],
            frink_moe::GluAct::Swiglu
        )
        .is_none());
    }

    fn tiny_config() -> crate::config::ModelConfig {
        let mut cfg = crate::config::glm_5_2();
        cfg.hidden_dim = 16;
        cfg.n_heads = 4;
        cfg.n_kv_heads = 2;
        cfg.head_dim = 4;
        cfg.moe.hidden_dim = 16;
        cfg.moe.n_experts = 6;
        cfg.moe.n_experts_active = 2;
        cfg.moe.n_shared_experts = 1;
        cfg.moe.expert_ffn_dim = 8;
        cfg
    }
}
