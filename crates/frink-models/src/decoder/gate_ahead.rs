//! Gate-ahead prediction: while layer `l` runs its experts, layer
//! `l + 1`'s router is asked early, on the residual as it stands, and
//! the experts it names start reading (#406).
//!
//! The residual changes slowly from one layer to the next, so the next
//! router often names the same experts on this layer's residual as it
//! will on its own. That is a guess and is only ever used as one: the
//! reads it starts are speculative (`ExpertStore::prefetch_predicted`),
//! nothing here records a selection, and layer `l + 1` still routes on
//! its own input and acquires what ITS router chose. A guess changes
//! which bytes are read when, never a token.
//!
//! Cost, per streamed layer and token: one norm and one router matvec,
//! what that layer's own routing costs, so the routers run twice. It is
//! skipped where no read could come of it: the next layer's experts are
//! resident or not streamed. The reads are at most one top-k per layer
//! and held to the store's bound on predicted bytes, but a wrong one
//! that a reader had started is I/O for nothing, which is why this is
//! opt-in (`FRINK_EXPERT_GATE_AHEAD=1`) until someone measures it.
//!
//! The decode step only, on the host bodies and on Metal's host-routed
//! MoE arm ([`Decoder::overlap_streamed_reads`]). There a guessed read
//! runs behind this layer's experts launch and the next layer's attention
//! launch; without a guess nothing on Metal overlaps a read, because a
//! streamed layer there has no shared expert or other host work between
//! its router and its experts. A CUDA or Vulkan run is refused at load,
//! and a prefill batch reads one bucket ahead already
//! (`Decoder::moe_ffn_batch`).

use frink_core::expert_store::{ExpertKey, Prefetch};

use super::ffn_block::{BranchInputs, FfnInput, RouterOperand};
use super::{Decoder, ExpertBacking};
use crate::loader::GgufExpertSource;

/// The reads guessed for the layer after the one running, carried
/// across one decode step's layers. Dropping it cancels or discards
/// what the routers did not confirm.
#[derive(Default)]
pub(crate) struct GateAhead<'a> {
    pub(super) next: Option<Prefetch<'a, GgufExpertSource>>,
}

/// Whether a backend runs the matvecs whose decode bodies make no
/// prediction, so that asking for one must be refused.
pub(crate) fn backend_cannot_read_ahead() -> bool {
    #[cfg(any(feature = "cuda", feature = "rocm"))]
    let cuda = frink_core::weight_matrix::cuda_dense_enabled();
    #[cfg(not(any(feature = "cuda", feature = "rocm")))]
    let cuda = false;
    #[cfg(feature = "vulkan")]
    let vulkan = frink_core::weight_matrix::vulkan_dense_enabled();
    #[cfg(not(feature = "vulkan"))]
    let vulkan = false;
    cuda || vulkan
}

impl Decoder {
    /// Metal's host-routed MoE arm, between a streamed layer's router
    /// and its experts launch: starts reading the experts the router
    /// CHOSE, lets go of the guesses it did not confirm, and guesses the
    /// next layer's on the residual `launch_moe_decode_pre` left in
    /// `step`. The guess routes in a parallel region, in which this
    /// worker may run another sequence's whole decode step, so anything
    /// the experts launch still needs has to be in a value this step
    /// owns and never in a thread's or the process's (#875). Hold the returned reads until the experts are acquired.
    ///
    /// `None`, having done nothing, unless gate-ahead is on: the acquire
    /// that follows starts the same reads at once, so without a guess to
    /// make there is nothing to overlap them with.
    #[cfg(feature = "metal")]
    pub(super) fn overlap_streamed_reads<'a>(
        &'a self,
        step: &frink_metal::attn::MoeDecodeStep,
        layer_idx: usize,
        layer: &'a super::LayerWeights,
        chosen: &[usize],
        ahead: &mut GateAhead<'a>,
    ) -> Option<Prefetch<'a, GgufExpertSource>> {
        let guessed = ahead.next.take();
        let ExpertBacking::Stored { store, .. } = &layer.moe.experts else {
            return None;
        };
        if !store.gate_ahead() {
            return None;
        }
        // Takes the right guesses over, so dropping the handle cancels
        // the wrong ones only.
        let reads = layer.moe.prefetch_experts(chosen);
        drop(guessed);
        ahead.next = self.read_ahead_of_router(layer_idx, &step.hidden());
        reads
    }

    /// Starts reading the experts layer `layer_idx + 1` would choose if
    /// it routed on `residual`, one row, the stream after layer
    /// `layer_idx`'s attention. `None` when there is nothing to read
    /// ahead (see the module docs).
    pub(super) fn read_ahead_of_router(
        &self,
        layer_idx: usize,
        residual: &[f32],
    ) -> Option<Prefetch<'_, GgufExpertSource>> {
        let next_idx = layer_idx + 1;
        if next_idx >= self.config.n_layers {
            return None;
        }
        let next = self.layer_for(next_idx);
        let ExpertBacking::Stored { store, layer, .. } = &next.moe.experts else {
            return None;
        };
        if !store.gate_ahead()
            || backend_cannot_read_ahead()
            || self.config.layer_shape(next_idx).ffn_dim == 0
            || Self::is_dense_layer(next)
        {
            return None;
        }
        let layer = *layer;
        let key = |expert: usize| ExpertKey {
            layer,
            expert: expert as u32,
        };
        if store.all_resident((0..next.moe.n_experts()).map(key)) {
            return None;
        }

        // The operand the real path would build at that layer, from this
        // residual: the same two constructors, on a copy of the stream
        // because the pre-norm may rewrite it.
        let BranchInputs { router, ffn } = self.branch_inputs(next, residual, 1);
        let logits = match router {
            RouterOperand::Precomputed(logits) => logits,
            RouterOperand::BranchInput(x) => next.moe.router.apply(&x),
            RouterOperand::FfnInput => {
                let normed = match ffn {
                    FfnInput::LayerInput { normed, .. } => normed,
                    FfnInput::PostAttnResidual => {
                        self.pre_norm_residual(&next.moe.norm_weight, &mut residual.to_vec(), 1)
                    }
                };
                next.moe.router.apply(&normed)
            }
        };
        let decision = match &self.gpt_oss {
            Some(g) => {
                let oai = &g.layers[self.physical_index(next_idx)];
                Self::gpt_oss_route(oai, logits, &self.config)
            }
            None => Self::route_for_layer(next, &logits, &self.config),
        };
        let keys: Vec<ExpertKey> = decision.expert_ids.iter().map(|&e| key(e)).collect();
        Some(store.prefetch_predicted(&keys))
    }
}
