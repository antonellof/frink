//! The Metal MoE launches: the on-device top-k decode, the batched
//! prefill experts, and the host-routed decode's expert phase. Streamed
//! layers reach the packed ones through `super::metal_moe_slab`.

use frink_moe::{route_top_k, ExpertWeights};

use crate::config::ModelConfig;

use super::{Decoder, ExpertBacking, LayerWeights, MoeWeights};

impl Decoder {
    /// One Metal CB for all top-k routed experts (weighted sum). Returns
    /// `None` if any expert lacks a Metal launch (caller falls back).
    #[cfg(feature = "metal")]
    pub(super) fn try_metal_moe_topk(
        moe: &MoeWeights,
        normed2: &[f32],
        decision: &frink_moe::RoutingDecision,
    ) -> Option<Vec<f32>> {
        if decision.expert_ids.is_empty() {
            return Some(vec![0f32; normed2.len()]);
        }
        // A `MatvecLaunch` borrows the expert's bytes, so every expert
        // in the batch has to stay alive until the command buffer is
        // encoded and has completed (`launch_moe_topk_swiglu` waits).
        // Resident experts live in a `Vec` and are indexed. Streamed ones
        // are materialised by `MoeWeights::stored_experts`: one
        // `acquire_many` pins the whole top-k, and each owned view's
        // `WeightBytes::Shared` carries its pin, so the vector that
        // outlives the launches is what keeps the store from reusing a
        // slot the GPU is reading. With a Metal slot slab those views are
        // slices of one Shared `MTLBuffer` and bind it in place.
        //
        // A `?` on any expert without a launch drops the batch and falls
        // back. There used to be a validation pass here that lent each
        // expert once before this one lent them again: for a streamed
        // layer that was a second store acquire per expert, a read on a
        // miss, for nothing.
        let streamed: Vec<ExpertWeights>;
        let experts: Vec<&ExpertWeights> = match &moe.experts {
            ExpertBacking::Resident(experts) => decision
                .expert_ids
                .iter()
                .map(|&eid| &experts[eid])
                .collect(),
            ExpertBacking::Stored { .. } => {
                // A read failure is not fatal here: the host path reads
                // the same bytes and reports it.
                streamed = moe.stored_experts(&decision.expert_ids).ok()?;
                streamed.iter().collect()
            }
        };
        let launches = Self::expert_launches(experts.iter().copied(), &decision.weights)?;

        match frink_metal::gpu::launch_moe_topk_swiglu(normed2, &launches) {
            Ok(out) => Some(out),
            Err(e) => {
                eprintln!("frink: Metal MoE top-k fuse failed, falling back: {e}");
                None
            }
        }
    }

    /// One Metal matvec triple per routed expert, `weights[i]` on the
    /// i-th, or `None` when any expert has no launch. The one builder
    /// the per-expert launches take, whichever backing lent the experts.
    #[cfg(feature = "metal")]
    pub(super) fn expert_launches<'a>(
        experts: impl Iterator<Item = &'a ExpertWeights>,
        weights: &[f32],
    ) -> Option<Vec<frink_metal::gpu::MoeExpertLaunch<'a>>> {
        experts
            .zip(weights)
            .map(|(ex, &weight)| {
                Some(frink_metal::gpu::MoeExpertLaunch {
                    gate: Self::metal_matvec_launch(&ex.gate)?,
                    up: Self::metal_matvec_launch(&ex.up)?,
                    down: Self::metal_matvec_launch(&ex.down)?,
                    weight,
                })
            })
            .collect()
    }

    /// Prefill MoE FFN on Metal: host route over T, then the packed-id
    /// launch (`launch_moe_prefill_q4_0`) over the layer's planes, which
    /// for a streamed layer are its store's slot slab
    /// ([`Self::with_packed_plane`]). Shared experts (if any) run as dense
    /// batch FFN on the host/GPU path afterwards — not through the id kernels.
    /// Returns FFN outs `[T, H]` or `None`.
    #[cfg(feature = "metal")]
    pub(super) fn try_metal_moe_prefill_batch(
        layer_idx: usize,
        layer: &LayerWeights,
        normed2_batch: &[f32],
        router_logits_batch: &[f32],
        batch_size: usize,
        hidden_dim: usize,
        config: &ModelConfig,
    ) -> Option<Vec<f32>> {
        let acts = config.layer_ffn_acts(layer_idx);
        if batch_size == 0
            || !frink_core::metal_dense_enabled()
            || !acts.routed.is_swiglu()
            // The GPU router kernels take router weights and nothing
            // else: no `exp_probs_b` input, no `expert_weights_scale`
            // uniform, no groups. See `gpu_router_matches_host_routing`.
            || !Self::routing_is_plain_top_k(layer, config)
        {
            return None;
        }
        let top_k = config.moe.n_experts_active;
        // A resident layer without id planes declines before routing,
        // as it always has; a streamed layer's planes are the slab, whose
        // fence is asked per launch.
        let resident_rows = match &layer.moe.experts {
            ExpertBacking::Resident(_) => Some(Self::moe_packed_id(&layer.moe)?.hidden_rows),
            ExpertBacking::Stored { .. } => None,
        };
        if top_k == 0 || top_k > 8 || resident_rows.is_some_and(|h| h != hidden_dim) {
            return None;
        }
        // The second bank by the same launch, or the layer by neither.
        let chunk = layer.moe.chunk.as_deref();
        if chunk.is_some_and(|c| Self::moe_packed_id(&c.bank).is_none()) {
            return None;
        }
        let n_experts = layer.moe.n_experts().max(1);
        let mut ids = Vec::with_capacity(batch_size * top_k);
        let mut route = Vec::with_capacity(batch_size * top_k);
        for b in 0..batch_size {
            let logits = &router_logits_batch[b * n_experts..(b + 1) * n_experts];
            let decision = route_top_k(logits, top_k, config.moe.gating, config.moe.norm_topk_prob);
            layer.moe.record_activations(&decision.expert_ids);
            if decision.expert_ids.len() != top_k {
                return None;
            }
            for (&eid, &w) in decision.expert_ids.iter().zip(decision.weights.iter()) {
                ids.push(eid as i32);
                route.push(w);
            }
        }
        let mut out =
            Self::with_packed_plane(&layer.moe, normed2_batch, batch_size, &ids, &route, top_k)?;
        if let Some(c) = chunk {
            for id in ids.iter_mut() {
                *id = c.chunk_of(*id as usize) as i32;
            }
            let sums =
                Self::with_packed_plane(&c.bank, normed2_batch, batch_size, &ids, &route, top_k)?;
            c.add_to(&mut out, &sums);
        }
        Self::accumulate_shared_experts_batch(
            layer,
            normed2_batch,
            batch_size,
            hidden_dim,
            &mut out,
            // The shared experts are `build_ffn`'s site, not the routed
            // experts' the fence above checked; on the host either way.
            acts.dense,
        );
        Some(out)
    }

    /// Phase 2 of the host-routed MoE decode: the routed experts on the
    /// GPU's `x2`, added into its `h`. A streamed layer pins its top-k
    /// and reads the slot slab (`Self::try_metal_moe_experts_streamed`);
    /// a resident one runs one matvec launch per expert.
    #[cfg(feature = "metal")]
    pub(super) fn try_metal_moe_experts_resident(
        step: &mut frink_metal::attn::MoeDecodeStep,
        layer: &LayerWeights,
        decision: &frink_moe::RoutingDecision,
    ) -> Option<()> {
        if decision.expert_ids.is_empty() {
            return Some(());
        }
        let ExpertBacking::Resident(experts) = &layer.moe.experts else {
            return Self::try_metal_moe_experts_streamed(step, layer, decision);
        };
        let launches = Self::expert_launches(
            decision.expert_ids.iter().map(|&eid| &experts[eid]),
            &decision.weights,
        )?;
        match frink_metal::attn::launch_moe_decode_experts(step, &launches) {
            Ok(()) => Some(()),
            Err(e) => {
                eprintln!("frink: Metal MoE experts failed, falling back: {e}");
                None
            }
        }
    }
}
