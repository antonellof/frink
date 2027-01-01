//! The FFN bodies over a batch of rows and one row's combine: dense,
//! routed with shared experts, gpt-oss, and the dispatch between them.

use frink_core::matmul::rms_norm;
use frink_core::weight_matrix::WeightMatrix;
use frink_moe::{combine_expert_outputs, run_expert, ExpertPlacement, GluAct, PlacementPlan};

use crate::config::ModelConfig;

use super::ffn_block;
use super::{Decoder, GptOssLayer, LayerWeights, MoeWeights};

/// What every token of a batch chose, token after token.
#[derive(Default, Clone)]
struct RoutedBatch {
    ids: Vec<usize>,
    weights: Vec<f32>,
    /// How many of them are each token's.
    picked: Vec<usize>,
}

impl Decoder {
    /// Shared expert as dense batch FFN (llama qwen2moe: not through
    /// `mul_mat_id`). Optional sigmoid gate scales per token.
    pub(super) fn accumulate_shared_experts_batch(
        layer: &LayerWeights,
        normed2_batch: &[f32],
        batch_size: usize,
        hidden_dim: usize,
        acc: &mut [f32],
        act: GluAct,
    ) {
        for shex in &layer.moe.shared_experts {
            // Prefer one Metal FFN CB (gate∥up→SiLU→down) over three
            // `apply_batch` round-trips — Qwen shexp is 4× routed width.
            #[cfg(feature = "metal")]
            let down = if frink_core::metal_dense_enabled()
                && frink_metal::few_row::takes_batch(batch_size)
            {
                match (
                    shex.gate.mul_mm_sg_launch(),
                    shex.up.mul_mm_sg_launch(),
                    shex.down.mul_mm_sg_launch(),
                    // The launch's last argument selects GELU over
                    // SiLU inside the kernel; hardcoding `false` here
                    // ran a shared expert as SwiGLU on a GeGLU model,
                    // and `!is_swiglu()` would run a third activation
                    // as GELU. `None` keeps the host path.
                    act.fused_kernel_gelu_flag(),
                ) {
                    (Some(g), Some(u), Some(d), Some(gelu)) => {
                        frink_metal::gpu::launch_dense_ffn_swiglu_batch(
                            &g,
                            &u,
                            &d,
                            normed2_batch,
                            batch_size,
                            gelu,
                        )
                        .ok()
                    }
                    _ => None,
                }
            } else {
                None
            };
            #[cfg(not(feature = "metal"))]
            let down: Option<Vec<f32>> = None;
            // Without `metal` the binding above is a literal `None`; the
            // fallback is the only arm and clippy flags the unwrap.
            #[cfg_attr(not(feature = "metal"), allow(clippy::unnecessary_literal_unwrap))]
            let down = down.unwrap_or_else(|| {
                let ffn_acts = shex.gate.quantize_batch_acts(normed2_batch, batch_size);
                // One rotation for the pair when they share a fold
                // (`apply_batch_pair_with_acts`); two independent calls
                // otherwise, which is every unfolded model.
                let (gate, up) = WeightMatrix::apply_batch_pair_with_acts(
                    &shex.gate,
                    &shex.up,
                    normed2_batch,
                    batch_size,
                    ffn_acts.as_ref(),
                );
                let activated = act.apply(&gate, &up);
                shex.down.apply_batch(&activated, batch_size)
            });
            // `ffn_post_shexp_norm`, as in the row body.
            let mut down = down;
            if let Some(n) = &layer.moe.expert_norms {
                n.shared(&mut down);
            }
            if let Some(gate) = &layer.moe.shared_expert_gate {
                for b in 0..batch_size {
                    let x = &normed2_batch[b * hidden_dim..(b + 1) * hidden_dim];
                    let scale = gate.scale(x);
                    let out = &down[b * hidden_dim..(b + 1) * hidden_dim];
                    let row = &mut acc[b * hidden_dim..(b + 1) * hidden_dim];
                    for (a, &o) in row.iter_mut().zip(out.iter()) {
                        *a += scale * o;
                    }
                }
            } else {
                for (a, &o) in acc.iter_mut().zip(down.iter()) {
                    *a += o;
                }
            }
        }
    }

    /// `normed2` is what the DENSE half (the shared experts) reads;
    /// `routed_input` is what the routed experts read -- the same slice
    /// for every architecture but Arctic, whose routed branch reads
    /// `ffn_norm_exps(inpSA)` (`crate::router_input`). Two arguments
    /// rather than one so a caller cannot hand the experts the wrong
    /// vector without saying so.
    ///
    /// `after_routing` runs once this layer's own reads are queued and
    /// before any expert runs: where a read ahead for a later layer goes
    /// (`crate::decoder::gate_ahead`), behind this layer's. A caller with
    /// none passes `&mut || {}`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn combine_ffn_outputs_for_position(
        layer_idx: usize,
        layer: &LayerWeights,
        normed2: &[f32],
        routed_input: &[f32],
        router_logits: &[f32],
        config: &ModelConfig,
        hidden_dim: usize,
        plan: Option<&PlacementPlan>,
        after_routing: &mut dyn FnMut(),
    ) -> Vec<f32> {
        let decision = Self::route_for_layer(layer, router_logits, config);
        let acts = config.layer_ffn_acts(layer_idx);
        layer.moe.record_activations(&decision.expert_ids);
        // A stored layer's top-k starts reading now, on the store's
        // readers; the shared experts and the latent projection below
        // run meanwhile, and whichever consumer lends the top-k
        // (`try_metal_moe_topk`, `MoeWeights::with_experts`) takes the
        // reads over. Placement is the acquire's, so the answer is the
        // one a load at the acquire gives.
        let _reads = layer.moe.prefetch_experts(&decision.expert_ids);
        after_routing();

        let mut out = Self::combine_routed_bank(
            &layer.moe,
            normed2,
            routed_input,
            &decision,
            config,
            hidden_dim,
            plan,
            acts,
        );
        // The second bank, on the same input and the same choice
        // (`crate::chunk_experts`).
        if let Some(c) = &layer.moe.chunk {
            let sums = Self::combine_routed_bank(
                &c.bank,
                normed2,
                routed_input,
                &c.decision(&decision),
                config,
                hidden_dim,
                None,
                acts,
            );
            c.add_to(&mut out, &sums);
        }
        out
    }

    /// One bank's output for one position routed as `decision` says:
    /// `moe`'s shared experts, its routed experts by their weights, and
    /// the projections and norms it has around them.
    #[allow(clippy::too_many_arguments)] // combine_ffn_outputs_for_position's
    fn combine_routed_bank(
        moe: &MoeWeights,
        normed2: &[f32],
        routed_input: &[f32],
        decision: &frink_moe::RoutingDecision,
        config: &ModelConfig,
        hidden_dim: usize,
        plan: Option<&PlacementPlan>,
        acts: crate::act_layers::LayerFfnActs,
    ) -> Vec<f32> {
        let act = acts.routed;
        // Shared experts fire on every token regardless of routing (and
        // run before the routed ones so they overlap the reads above), so
        // there's no offload decision to make for them the way there
        // is for routed experts -- always CPU, matching `run_expert`.
        let mut shared_outputs: Vec<Vec<f32>> = moe
            .shared_experts
            .iter()
            .map(|e| run_expert(normed2, e, acts.dense))
            .collect();
        // Qwen2-MoE-specific: see `MoeWeights::shared_expert_gate`'s doc
        // comment. Scaling here (before `combine_expert_outputs`, which
        // is architecture-agnostic and knows nothing about this gate)
        // keeps the gate a decoder-level detail, not a frink-moe API
        // change.
        // `ffn_post_shexp_norm` on the shared expert's output
        // (`crate::expert_norms`); a no-op on a layer without it.
        if let Some(n) = &moe.expert_norms {
            for out in shared_outputs.iter_mut() {
                n.shared(out);
            }
        }
        if let Some(gate) = &moe.shared_expert_gate {
            let gate_value = gate.scale(normed2);
            for out in shared_outputs.iter_mut() {
                for x in out.iter_mut() {
                    *x *= gate_value;
                }
            }
        }

        // A latent layer's experts read `ffn_latent_down` of the routed
        // operand (normed, where the layer has `ffn_pre_exp_norm`) and
        // write that width (`crate::moe_latent`); the router above read
        // the full width. Every other layer's experts read the operand
        // itself, `hidden_dim` wide.
        let latent_input = moe.latent.as_ref().map(|l| l.enter(routed_input, 1));
        let routed_input = latent_input.as_deref().unwrap_or(routed_input);
        let routed_dim = routed_input.len();

        // Metal: fuse all top-k experts into one CB (one wait) when every
        // routed expert has Metal matvec launches.
        #[cfg(feature = "metal")]
        if frink_core::metal_dense_enabled() && Self::topk_launch_matches_host(moe, config, act) {
            if let Some(fused) = Self::try_metal_moe_topk(moe, routed_input, decision) {
                return fused;
            }
        }

        let routed_outputs =
            Self::routed_slot_outputs(moe, routed_input, decision, config, plan, act);
        match &moe.latent {
            None => combine_expert_outputs(&routed_outputs, &shared_outputs, hidden_dim),
            // The weighted sum in the latent width, then `ffn_latent_up`
            // (`maion-coder.cpp:130`), then the shared experts, which
            // read the unprojected input (`nemotron-h.cpp:206-231`).
            Some(latent) => {
                let routed = combine_expert_outputs(&routed_outputs, &[], routed_dim);
                combine_expert_outputs(
                    &[(latent.up.apply(&routed), 1.0)],
                    &shared_outputs,
                    hidden_dim,
                )
            }
        }
    }

    /// What each of one position's routed experts gives, with its router
    /// weight, the norms after an expert applied. `routed_input` is the
    /// experts' own operand: a latent layer's is in the latent width.
    fn routed_slot_outputs(
        moe: &MoeWeights,
        routed_input: &[f32],
        decision: &frink_moe::RoutingDecision,
        config: &ModelConfig,
        plan: Option<&PlacementPlan>,
        act: GluAct,
    ) -> Vec<(Vec<f32>, f32)> {
        let routed_dim = routed_input.len();
        // CUDA: the experts on the device, through the stack's own
        // launches. Latent layers keep the host path: the device
        // launches write the routed width and have no projection back,
        // and the per-slot outputs are what the latent step reads.
        // A routed weight applied before the FFN keeps it too: the
        // device combine weights the output, not the input.
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let cuda_routed = if !config.moe.routed_weight_before_ffn && !moe.experts_need_host() {
            Self::try_cuda_moe_routed(
                moe,
                routed_input,
                1,
                &decision.expert_ids,
                &decision.weights,
                act,
            )
        } else {
            None
        };
        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        let cuda_routed: Option<Vec<f32>> = None;

        let mut routed_outputs: Vec<(Vec<f32>, f32)> = if let Some(out) = cuda_routed {
            // One entry per token, weighted by the routing inside the
            // device combine.
            vec![(out, 1.0)]
        } else {
            // llama.cpp mul_mat_id: one shared Q8 act + flat (slot,row)
            // parallel over all top-k experts (not serial expert loops each
            // with their own rayon fork-join).
            let all_cpu = plan
                .map(|p| {
                    decision
                        .expert_ids
                        .iter()
                        .all(|&eid| matches!(p.placement_for(eid), ExpertPlacement::Cpu))
                })
                .unwrap_or(true);
            // The parallel-slot kernel quantises ONE input for every
            // slot; a model that weights the input per slot
            // (`crate::routed_weight_site`) takes the serial site.
            let before = config.moe.routed_weight_before_ffn;
            // ONE lend of all top-k for either backing, so a streamed
            // layer runs exactly the kernels a resident one does
            // (`MoeWeights::with_experts`). This used to match
            // `ExpertBacking::Resident` here and send a streamed layer
            // to the serial body unconditionally.
            moe.with_experts(&decision.expert_ids, |experts| {
                if all_cpu && !before {
                    if let Some(outs) = Self::cpu_moe_topk_parallel_slots(
                        experts,
                        routed_input,
                        decision,
                        routed_dim,
                        act,
                    ) {
                        return outs;
                    }
                }
                Self::cpu_moe_serial_experts(experts, routed_input, decision, plan, act, before)
            })
        };
        // `ffn_post_exp_norm` on each expert's output, before its router
        // weight (`crate::moe_latent`); a no-op on a layer without it.
        if let Some(latent) = &moe.latent {
            for (out, _) in routed_outputs.iter_mut() {
                latent.expert_out(out);
            }
        }
        // ...or the expert's own `ffn_post_exp_norm` row
        // (`crate::expert_norms`). Slot `i` is `decision.expert_ids[i]`:
        // the host paths above return one output per slot, in order, and
        // the device paths that would not are fenced off such a layer.
        if let Some(n) = &moe.expert_norms {
            debug_assert_eq!(routed_outputs.len(), decision.expert_ids.len());
            for ((out, _), &eid) in routed_outputs.iter_mut().zip(&decision.expert_ids) {
                n.routed(eid, out);
            }
        }
        routed_outputs
    }

    /// A host MoE prefill of 2 to 31 tokens, under [`Self::moe_ffn_batch`]'s
    /// floor: the routed experts position by position, and the plain
    /// products around them (a latent layer's two projections, the shared
    /// experts) over the whole batch, as ggml's graph runs them. A row of a
    /// batch is not that row alone to the bit where ggml has a batch kernel
    /// (`frink_core::ggml_f32::takes_sgemm`, #918); `ggml_mul_mat_id` has
    /// none, so the routed experts may go either way.
    #[allow(clippy::too_many_arguments)] // moe_ffn_batch's
    pub(super) fn moe_ffn_few_rows(
        layer_idx: usize,
        layer: &LayerWeights,
        normed2_batch: &[f32],
        routed_batch: &[f32],
        router_logits_batch: &[f32],
        batch_size: usize,
        config: &ModelConfig,
        plan: Option<&PlacementPlan>,
    ) -> Option<Vec<f32>> {
        if batch_size < 2 || Self::is_dense_layer(layer) {
            return None;
        }
        // Nothing around the experts: the per-position body is the same.
        if layer.moe.latent.is_none() && layer.moe.shared_experts.is_empty() {
            return None;
        }
        #[cfg(feature = "metal")]
        if frink_core::metal_dense_enabled() {
            return None;
        }
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        if frink_core::weight_matrix::cuda_dense_enabled() {
            return None;
        }
        let acts = config.layer_ffn_acts(layer_idx);
        let latent = layer.moe.latent.as_ref();
        let latent_batch = latent.map(|l| l.enter(routed_batch, batch_size));
        let routed_batch = latent_batch.as_deref().unwrap_or(routed_batch);
        let width = routed_batch.len() / batch_size;
        let n_experts = layer.moe.n_experts();
        let mut sums = Vec::with_capacity(routed_batch.len());
        for (input, logits) in routed_batch
            .chunks_exact(width)
            .zip(router_logits_batch.chunks_exact(n_experts))
        {
            let decision = Self::route_for_layer(layer, logits, config);
            layer.moe.record_activations(&decision.expert_ids);
            let _reads = layer.moe.prefetch_experts(&decision.expert_ids);
            let outputs =
                Self::routed_slot_outputs(&layer.moe, input, &decision, config, plan, acts.routed);
            sums.extend(combine_expert_outputs(&outputs, &[], width));
        }
        let mut acc = match latent {
            Some(l) => l.up.apply_batch(&sums, batch_size),
            None => sums,
        };
        Self::accumulate_shared_experts_batch(
            layer,
            normed2_batch,
            batch_size,
            config.hidden_dim,
            &mut acc,
            acts.dense,
        );
        Some(acc)
    }

    /// The dense FFN for a whole batch of positions in three batched
    /// matmuls (gate, up, down) instead of three per position.
    ///
    /// This is the counterpart of what `forward_hidden_batch` already
    /// did for Q/K/V and the router, and it is where a dense model's
    /// prefill time actually goes: `WeightMatrix::apply_batch` reads
    /// each weight row once and dots it against every position, rather
    /// than re-reading the whole FFN for each one.
    ///
    /// `None` for anything that is not a plain dense layer -- MoE
    /// routing is per position by construction, so those keep the
    /// sequential path.
    ///
    /// On a GPU backend the per-position alternative is one *fused*
    /// gate+up+SiLU+down launch (`apply_gpu_dense_ffn_swiglu`), so this
    /// used to be gated off there: three separate batched launches lost
    /// to it while `apply_batch` was still a batched *matvec*.
    ///
    /// That stopped being true once the simdgroup GEMM landed, and the
    /// old gate turned out to be the dominant cost of Metal prefill --
    /// a 512-token prompt ran the FFN one position at a time, 512 x
    /// n_layers fused launches, which a profile put at 90% of prefill
    /// while the GEMM it bypassed accounted for 21%.
    ///
    /// Decode (`batch_size == 1`) still takes the fused per-position
    /// launch, which is the right shape there.
    pub(super) fn dense_ffn_batch(
        layer_idx: usize,
        layer: &LayerWeights,
        normed2_batch: &[f32],
        batch_size: usize,
        config: &ModelConfig,
    ) -> Option<Vec<f32>> {
        let act = config.layer_ffn_acts(layer_idx).dense;
        // Below four rows the host's and CUDA's per-call overhead outweighs
        // the weight reuse. Metal takes ggml-metal's rule.
        #[cfg(feature = "metal")]
        let takes_batch = if frink_core::weight_matrix::metal_dense_enabled() {
            frink_metal::few_row::takes_batch(batch_size)
        } else {
            batch_size >= 4
        };
        #[cfg(not(feature = "metal"))]
        let takes_batch = batch_size >= 4;
        if !Self::is_dense_layer(layer) || !takes_batch {
            return None;
        }
        // On a GPU backend this only wins when the weights have a real
        // batched GEMM; otherwise `apply_batch` is a batched matvec and
        // loses to the fused per-position launch.
        #[cfg(any(feature = "metal", any(feature = "cuda", feature = "rocm")))]
        {
            #[cfg(feature = "metal")]
            let gpu_dense = frink_core::weight_matrix::metal_dense_enabled();
            #[cfg(not(feature = "metal"))]
            let gpu_dense = false;
            #[cfg(any(feature = "cuda", feature = "rocm"))]
            let gpu_dense = gpu_dense || frink_core::weight_matrix::cuda_dense_enabled();
            if gpu_dense {
                let all_gemm = layer.moe.with_expert(0, |ex| {
                    ex.gate.prefers_gpu_batch()
                        && ex.up.prefers_gpu_batch()
                        && ex.down.prefers_gpu_batch()
                });
                if !all_gemm {
                    return None;
                }
            }
        }
        layer.moe.record_activations(&[0]);
        // One command buffer for the whole FFN when every matrix has a
        // simdgroup GEMM: gate and up feed the activation and the down
        // projection without the intermediates ever touching the host.
        // Three separate launches cost three round trips per layer plus
        // four copies of a `batch x ffn_dim` tensor. Not for a layer
        // with a norm between the activation and `down`
        // (`ffn_sub_norm`): the kernel has no such site.
        // ...nor a bias at any of its three sites (`crate::proj_bias`).
        #[cfg(feature = "metal")]
        if let (true, Some(gelu), None, None) = (
            frink_core::weight_matrix::metal_dense_enabled(),
            act.fused_kernel_gelu_flag(),
            layer.moe.ffn_sub_norm.as_ref(),
            layer.moe.dense_bias.as_ref(),
        ) {
            let fused = layer.moe.with_expert(0, |ex| {
                let (g, u, d) = (
                    ex.gate.mul_mm_sg_launch()?,
                    ex.up.mul_mm_sg_launch()?,
                    ex.down.mul_mm_sg_launch()?,
                );
                frink_metal::gpu::launch_dense_ffn_swiglu_batch(
                    &g,
                    &u,
                    &d,
                    normed2_batch,
                    batch_size,
                    gelu,
                )
                .ok()
            });
            if let Some(out) = fused {
                return Some(out);
            }
        }
        Some(layer.moe.with_expert(0, |ex| {
            let ffn_acts = ex.gate.quantize_batch_acts(normed2_batch, batch_size);
            let (mut gate, mut up) = WeightMatrix::apply_batch_pair_with_acts(
                &ex.gate,
                &ex.up,
                normed2_batch,
                batch_size,
                ffn_acts.as_ref(),
            );
            // `build_ffn`: `up_b` / `gate_b` before the activation
            // (`crate::proj_bias`). On an ungated layer `gate` is an
            // alias of `up` and only `up_b` exists; `act.apply` reads
            // `up` alone for it, so the gate copy going unbiased is not
            // read.
            if let Some(bias) = &layer.moe.dense_bias {
                bias.add_pre_activation(&mut gate, &mut up, batch_size);
            }
            let mut activated = act.apply(&gate, &up);
            // bitnet.cpp:135-140, per row, on the same vector the row
            // body norms in `frink_moe::run_expert_sub_normed`.
            if let Some(w) = &layer.moe.ffn_sub_norm {
                let width = w.len();
                activated = activated
                    .chunks(width)
                    .flat_map(|row| rms_norm(row, w, config.rms_norm_eps))
                    .collect();
            }
            let mut down = ex.down.apply_batch(&activated, batch_size);
            if let Some(bias) = &layer.moe.dense_bias {
                bias.add_post_down(&mut down, batch_size);
            }
            down
        }))
    }

    /// CPU MoE prefill: bucket tokens by expert, then one
    /// `apply_batch` per expert with tokens instead of per-token
    /// `combine_ffn_outputs_for_position`. Shared experts append via
    /// [`Self::accumulate_shared_experts_batch`]. Each token's outputs are
    /// added in the order it ranked them (`routed_batch::sum_by_rank`), as
    /// the row body and ggml do, not in the order the experts run. `None`
    /// when gates fail
    /// (small batch, dense, Metal preferred, non-resident, or any
    /// GPU-placed expert). Both gated activations are served here --
    /// the combine goes through [`GluAct`], so GeGLU no longer falls out
    /// to the per-position path.
    /// `routed_batch` is what the experts read, `normed2_batch` what the
    /// shared experts read: the same rows for every architecture but
    /// Arctic (see `combine_ffn_outputs_for_position`).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn moe_ffn_batch(
        layer_idx: usize,
        layer: &LayerWeights,
        normed2_batch: &[f32],
        routed_batch: &[f32],
        router_logits_batch: &[f32],
        batch_size: usize,
        config: &ModelConfig,
        plan: Option<&PlacementPlan>,
    ) -> Option<Vec<f32>> {
        let hidden_dim = config.hidden_dim;
        if batch_size < 32 || Self::is_dense_layer(layer) {
            return None;
        }
        // Metal prefill owns MoE when dense Metal is on
        // (`try_metal_moe_prefill_batch`); do not steal the path.
        #[cfg(feature = "metal")]
        if frink_core::metal_dense_enabled() {
            return None;
        }
        let acts = config.layer_ffn_acts(layer_idx);
        let act = acts.routed;
        // Either backing: each bucket's expert is lent for its three
        // GEMMs (`MoeWeights::with_expert`). This was resident-only, so
        // a streamed prefill of 32+ tokens ran per-position matvecs
        // instead and answered differently in the last bits.
        let n_experts = layer.moe.n_experts();
        let all_cpu = plan
            .map(|p| (0..n_experts).all(|eid| matches!(p.placement_for(eid), ExpertPlacement::Cpu)))
            .unwrap_or(true);
        if !all_cpu || n_experts == 0 {
            return None;
        }

        let mut routed = RoutedBatch::default();
        for b in 0..batch_size {
            let logits = &router_logits_batch[b * n_experts..(b + 1) * n_experts];
            let decision = Self::route_for_layer(layer, logits, config);
            layer.moe.record_activations(&decision.expert_ids);
            routed.picked.push(decision.expert_ids.len());
            routed.ids.extend(decision.expert_ids);
            routed.weights.extend(decision.weights);
        }

        // The same choice over the second bank (`crate::chunk_experts`).
        let chunk = layer.moe.chunk.as_ref().map(|c| {
            let mut of_chunks = routed.clone();
            for id in of_chunks.ids.iter_mut() {
                *id = c.chunk_of(*id);
            }
            (
                c,
                Self::bucketed_bank(&c.bank, routed_batch, of_chunks, config, act),
            )
        });
        let mut acc = Self::bucketed_bank(&layer.moe, routed_batch, routed, config, act);
        if let Some((c, sums)) = chunk {
            c.add_to(&mut acc, &sums);
        }

        Self::accumulate_shared_experts_batch(
            layer,
            normed2_batch,
            batch_size,
            hidden_dim,
            &mut acc,
            acts.dense,
        );
        Some(acc)
    }

    /// One bank's routed experts over a batch: the tokens gathered by
    /// expert, and each token's outputs summed in the order it ranked
    /// them.
    fn bucketed_bank(
        moe: &MoeWeights,
        routed_batch: &[f32],
        routed: RoutedBatch,
        config: &ModelConfig,
        act: GluAct,
    ) -> Vec<f32> {
        let RoutedBatch {
            ids: flat_ids,
            weights: mut flat_weights,
            picked,
        } = routed;
        let batch_size = picked.len();
        let n_experts = moe.n_experts();
        // Who runs each expert: the token, and its slot in `flat_ids`.
        let mut buckets: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_experts];
        let tokens = picked
            .iter()
            .enumerate()
            .flat_map(|(b, &k)| std::iter::repeat_n(b, k));
        for (slot, (&eid, b)) in flat_ids.iter().zip(tokens).enumerate() {
            buckets[eid].push((b, slot));
        }

        // A latent layer's experts read and write the latent width
        // (`crate::moe_latent`), as in the row body.
        let latent_batch = moe
            .latent
            .as_ref()
            .map(|l| l.enter(routed_batch, batch_size));
        let routed_batch = latent_batch.as_deref().unwrap_or(routed_batch);
        let width = routed_batch.len() / batch_size;

        // CUDA: the experts on the device, through the stack's own
        // grouped GEMMs. Fenced as the row body's device path is: no
        // latent layer, no per-slot input weighting.
        #[cfg(any(feature = "cuda", feature = "rocm"))]
        let cuda_routed = if !config.moe.routed_weight_before_ffn && !moe.experts_need_host() {
            Self::try_cuda_moe_routed(moe, routed_batch, batch_size, &flat_ids, &flat_weights, act)
        } else {
            None
        };
        #[cfg(not(any(feature = "cuda", feature = "rocm")))]
        let cuda_routed: Option<Vec<f32>> = None;

        if let Some(out) = cuda_routed {
            out
        } else {
            let mut each = vec![0f32; flat_ids.len() * width];
            // A stored layer reads one bucket's expert ahead: the next
            // expert's read starts before this one's GEMMs, and its
            // `with_expert` takes the read over. One expert in flight
            // beyond the one computing, so the extra memory is bounded
            // by one expert, and placement stays in bucket order.
            let used: Vec<usize> = (0..n_experts).filter(|&e| !buckets[e].is_empty()).collect();
            let mut ahead = used.first().and_then(|&e| moe.prefetch_experts(&[e]));
            for (u, &eid) in used.iter().enumerate() {
                let next = used.get(u + 1).and_then(|&e| moe.prefetch_experts(&[e]));
                let _this = std::mem::replace(&mut ahead, next);
                let toks = &buckets[eid];
                let n = toks.len();
                let mut gathered = vec![0f32; n * width];
                // Each gathered row is one (token, slot): the slot's input
                // and the weight its output carries come from the one
                // helper the row body uses (`crate::routed_weight_site`).
                for (i, &(tok, slot)) in toks.iter().enumerate() {
                    let (input, w) = crate::routed_weight_site::routed_slot(
                        &routed_batch[tok * width..(tok + 1) * width],
                        flat_weights[slot],
                        config.moe.routed_weight_before_ffn,
                    );
                    gathered[i * width..(i + 1) * width].copy_from_slice(&input);
                    flat_weights[slot] = w;
                }
                let mut down = moe.with_expert(eid, |ex| {
                    let ffn_acts = ex.gate.quantize_batch_acts(&gathered, n);
                    let gate = ex.gate.apply_batch_routed(&gathered, n, ffn_acts.as_ref());
                    let up = ex.up.apply_batch_routed(&gathered, n, ffn_acts.as_ref());
                    let activated = act.apply(&gate, &up);
                    ex.down.apply_batch_routed(&activated, n, None)
                });
                // `ffn_post_exp_norm` on each row, before its weight, as in
                // the row body.
                if let Some(latent) = &moe.latent {
                    for out in down.chunks_mut(width) {
                        latent.expert_out(out);
                    }
                }
                if let Some(norms) = &moe.expert_norms {
                    norms.routed(eid, &mut down);
                }
                for (&(_, slot), out) in toks.iter().zip(down.chunks_exact(width)) {
                    each[slot * width..(slot + 1) * width].copy_from_slice(out);
                }
            }
            let mut rest = flat_weights.as_slice();
            let weights = picked.iter().map(|&k| {
                let (mine, others) = rest.split_at(k);
                rest = others;
                mine
            });
            let acc = crate::routed_batch::sum_by_rank(&each, weights, width);
            // `ffn_latent_up` on the latent sums, before the shared experts.
            match &moe.latent {
                Some(latent) => latent.up.apply_batch(&acc, batch_size),
                None => acc,
            }
        }
    }

    /// gpt-oss's MoE FFN for one position.
    ///
    /// A separate function rather than another branch inside
    /// `combine_ffn_outputs_for_position` on purpose: that path carries
    /// residency placement, a Metal top-k fusion
    /// and a batched parallel-slot kernel, and every one of them would
    /// need its own gpt-oss variant to stay honest. This is the whole
    /// gpt-oss FFN in one readable block, checked end-to-end against
    /// llama.cpp, and slow — routed experts run serially. It is the
    /// correct-first shape; making it fast is a separate change with its
    /// own A/B, not something to smuggle in under a correctness fix.
    ///
    /// Ported from `llama-graph.cpp::build_moe_ffn` with
    /// `gating_op = LLAMA_EXPERT_GATING_FUNC_TYPE_SOFTMAX_WEIGHT`,
    /// `type_op = LLM_FFN_SWIGLU_OAI_MOE`, `norm_w = false`,
    /// `w_scale = 1`, all four bias tensors present.
    pub(super) fn gpt_oss_ffn(
        layer: &LayerWeights,
        oai: &GptOssLayer,
        normed2: &[f32],
        config: &ModelConfig,
        hidden_dim: usize,
        after_routing: &mut dyn FnMut(),
    ) -> Vec<f32> {
        let decision = Self::gpt_oss_route(oai, layer.moe.router.apply(normed2), config);
        layer.moe.record_activations(&decision.expert_ids);
        // As in `combine_ffn_outputs_for_position`.
        let _reads = layer.moe.prefetch_experts(&decision.expert_ids);
        after_routing();

        let mut out = vec![0f32; hidden_dim];
        for (slot, &eid) in decision.expert_ids.iter().enumerate() {
            let w = decision.weights[slot];
            let expert_out = layer.moe.with_expert(eid, |ex| {
                frink_moe::run_expert_oai(
                    normed2,
                    ex,
                    oai.expert_bias
                        .expert(eid)
                        .expect("the loader checked one bias row per expert"),
                    frink_moe::SWIGLU_OAI_ALPHA,
                    frink_moe::SWIGLU_OAI_LIMIT,
                )
            });
            for (o, e) in out.iter_mut().zip(expert_out.iter()) {
                *o += w * e;
            }
        }
        out
    }

    /// gpt-oss's routing of one position's router logits: the router's
    /// bias added, selection on the raw biased logits, and a softmax over
    /// the winners only (`route_top_k_softmax_weight`). The host FFN and
    /// the CUDA stack's routing both call it, so the two route alike.
    pub(super) fn gpt_oss_route(
        oai: &GptOssLayer,
        mut router_logits: Vec<f32>,
        config: &ModelConfig,
    ) -> frink_moe::RoutingDecision {
        for (x, b) in router_logits.iter_mut().zip(oai.router_bias.iter()) {
            *x += b;
        }
        frink_moe::route_top_k_softmax_weight(
            &router_logits,
            config.moe.n_experts_active,
            frink_moe::RankedOn::this_run(),
        )
    }

    /// `forward_token`'s MoE FFN block for one position: the dense
    /// fast path (see `is_dense_layer`) or the full router+combine path
    /// with the router computed inline via a single-position `apply`.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn run_ffn_block(
        layer_idx: usize,
        layer: &LayerWeights,
        normed2: &[f32],
        config: &ModelConfig,
        hidden_dim: usize,
        plan: Option<&PlacementPlan>,
        operand: ffn_block::RouterOperand,
        after_routing: &mut dyn FnMut(),
    ) -> Vec<f32> {
        if Self::is_dense_layer(layer) {
            layer.moe.record_activations(&[0]);
            after_routing();
            // One expert, run exactly the way a routed one is. The GeGLU
            // arm used to be spelled out here and nowhere else, which is
            // precisely how the routed paths ended up SwiGLU-only.
            let act = config.layer_ffn_acts(layer_idx).dense;
            return Self::run_dense_expert(layer, normed2, act, config.rms_norm_eps);
        }
        // What the router reads is the caller's fact (`crate::router_input`):
        // the normed FFN input here, logits computed before attention, or
        // Arctic's normed layer input, which its experts read too.
        let (router_logits, routed_input): (Vec<f32>, &[f32]) = match &operand {
            ffn_block::RouterOperand::FfnInput => (layer.moe.router.apply(normed2), normed2),
            ffn_block::RouterOperand::Precomputed(logits) => (logits.clone(), normed2),
            ffn_block::RouterOperand::BranchInput(x) => (layer.moe.router.apply(x), x.as_slice()),
        };
        Self::combine_ffn_outputs_for_position(
            layer_idx,
            layer,
            normed2,
            routed_input,
            &router_logits,
            config,
            hidden_dim,
            plan,
            after_routing,
        )
    }
}
