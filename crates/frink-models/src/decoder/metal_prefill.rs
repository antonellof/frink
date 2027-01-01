//! The fused Metal prefill stack for runs of dense and MoE layers
//! (resident, or streamed through the expert store's slot slab): which
//! layers a run may cover, and the launch that encodes it.

use frink_core::cache::KvCache;
#[cfg(feature = "metal")]
use frink_metal::attn::{OutputRows, RopePositions, StackLane};
#[cfg(feature = "metal")]
use frink_metal::routed_log::RoutedLog;
use frink_moe::GluAct;

use crate::config::ModelConfig;

use super::embd_rows::BatchRows;
use super::metal_moe_slab::{LayerPins, StackSlab};
use super::{Decoder, ExpertBacking, LayerWeights};
use frink_metal::gpu::ExpertsAt;

impl Decoder {
    /// Dense layer eligible for the one-CB `mul_mm_sg` prefill stack.
    /// QKV bias / QK-norm are applied on-GPU via [`AttnExtras`] (same as
    /// decode), and a sliding window inside the attention kernel
    /// ([`Self::metal_prefill_window`]).
    #[cfg(feature = "metal")]
    pub(super) fn metal_prefill_dense_layer_eligible(
        layer: &LayerWeights,
        config: &ModelConfig,
        lora_attached: bool,
    ) -> bool {
        Self::fused_prefill_dense_layer_eligible(layer, config, lora_attached)
    }

    /// The window the Metal prefill kernels take for this batch on layer
    /// `layer_idx`: `Some(None)` full causal, `Some(Some(w))` a sliding
    /// window, `None` when the batch needs one window per query (a
    /// chunked layer whose queries straddle a chunk boundary,
    /// `crate::chunked_swa`), which the kernels do not take.
    #[cfg(feature = "metal")]
    pub(super) fn metal_prefill_window(
        &self,
        layer_idx: usize,
        start_pos: usize,
        batch_size: usize,
    ) -> Option<Option<usize>> {
        match self
            .config
            .layer_spec(layer_idx)
            .batch_window(start_pos, batch_size)
        {
            crate::config::BatchWindow::Uniform(window) => Some(window),
            crate::config::BatchWindow::PerQuery => None,
        }
    }

    /// Routed-expert FFN for the fused prefill stack, or `None` when this
    /// layer must keep the host-routed path (`launch_moe_prefill_q4_0`).
    ///
    /// A streamed layer's planes are its store's slot slab, and `slab`
    /// says where in it each expert is pinned (`super::metal_moe_slab`);
    /// without one a streamed layer has nothing to launch over.
    ///
    /// Routing happens on the GPU here, so what it chose never reaches
    /// `record_activations`: expert hotness for the store and for
    /// `inspect-plan` comes from the paths that do. An onlooker gets it
    /// ([`Self::stack_layers`]' `chosen`).
    #[cfg(feature = "metal")]
    pub(super) fn metal_prefill_moe<'a>(
        &'a self,
        l: usize,
        layer: &'a LayerWeights,
        config: &ModelConfig,
        lora_attached: bool,
        slab: Option<&StackSlab<'a>>,
    ) -> Option<frink_metal::gpu::PrefillMoeMetal<'a>> {
        if !Self::metal_can_serve_model(config, lora_attached)
            || Self::is_dense_layer(layer)
            || !layer.moe.shared_experts.is_empty()
            || !config.model_ffn_act().is_some_and(GluAct::is_swiglu)
            // See `gpu_router_matches_host_routing`: the GPU router
            // takes router weights and nothing else.
            || !Self::gpu_router_matches_host_routing(layer, config)
        {
            return None;
        }
        // Only a router whose rows are f32: no file with another was checked.
        layer.moe.router.f32_rows()?;
        let router = crate::metal_launch::gemm(&layer.moe.router)?;
        let (packed, experts_at) = match (&layer.moe.experts, slab) {
            (ExpertBacking::Resident(_), _) => (Self::moe_packed_q4(&layer.moe)?, ExpertsAt::Index),
            (ExpertBacking::Stored { .. }, Some(slab)) => {
                let (packed, map) = Self::stack_planes(layer, slab)?;
                (packed, ExpertsAt::Slots(map))
            }
            (ExpertBacking::Stored { .. }, None) => return None,
        };
        // gpt-oss's router bias, expert biases and clamped SwiGLU, or no
        // stack for a gpt-oss layer that has no side-table row.
        let oai = self.metal_moe_oai(l);
        if self.gpt_oss.is_some() && oai.is_none() {
            return None;
        }
        if router.cols() != packed.hidden_rows {
            return None;
        }
        let moe = frink_metal::gpu::PrefillMoeMetal {
            router,
            top_k: config.moe.n_experts_active,
            renormalize: config.moe.norm_topk_prob,
            gate: Default::default(),
            act: frink_metal::glu::GluMetal::Swiglu,
            packed,
            oai,
            experts_at,
            report: None,
        };
        moe.is_supported().then_some(moe)
    }

    /// FFN half of a fused-prefill-stack layer: dense `mul_mm_sg` launches
    /// or (MoE) the routed-expert description.
    #[cfg(feature = "metal")]
    pub(super) fn metal_prefill_ffn<'a>(
        &'a self,
        l: usize,
        layer: &'a LayerWeights,
        config: &ModelConfig,
        lora_attached: bool,
        slab: Option<&StackSlab<'a>>,
    ) -> Option<frink_metal::attn::PrefillFfnMetal<'a>> {
        if Self::ffn_needs_host(&layer.moe) {
            return None;
        }
        if let Some(moe) = self.metal_prefill_moe(l, layer, config, lora_attached, slab) {
            return Some(frink_metal::attn::PrefillFfnMetal::Moe(moe));
        }
        if !Self::is_dense_layer(layer) {
            return None;
        }
        let ExpertBacking::Resident(experts) = &layer.moe.experts else {
            return None;
        };
        let ex = experts.first()?;
        Some(frink_metal::attn::PrefillFfnMetal::Dense {
            gate: ex.gate.mul_mm_sg_launch()?,
            up: ex.up.mul_mm_sg_launch()?,
            down: ex.down.mul_mm_sg_launch()?,
        })
    }

    /// Whether the stack has a kernel for every matrix of layer `li`,
    /// whatever batch comes.
    #[cfg(feature = "metal")]
    fn stack_layer_launches(&self, li: usize) -> bool {
        let layer = &self.layers[li];
        layer.attn.q_proj.mul_mm_sg_launch().is_some()
            && layer.attn.k_proj.mul_mm_sg_launch().is_some()
            && layer.attn.v_proj.mul_mm_sg_launch().is_some()
            && layer.attn.o_proj.mul_mm_sg_launch().is_some()
            && match &layer.moe.experts {
                ExpertBacking::Stored { .. } if !Self::is_dense_layer(layer) => {
                    self.stack_can_stream(li, layer)
                }
                _ => self
                    .metal_prefill_ffn(li, layer, &self.config, self.lora_attached(), None)
                    .is_some(),
            }
    }

    /// Whether every layer of the model runs on the stack, asked before a
    /// sequence's rows are put on the device for it.
    #[cfg(feature = "metal")]
    pub(super) fn stack_serves_every_layer(&self) -> bool {
        let n = self.layers.len();
        n >= 2
            && (0..n).all(|li| self.stack_layer_launches(li))
            && self.stack_run_fitting_slab(0, n) == n
    }

    /// Length of a consecutive run of Metal prefill-stack layers from
    /// `start`, or `None` when fewer than two layers qualify.
    #[cfg(feature = "metal")]
    pub(super) fn metal_prefill_dense_stack_run_len(
        &self,
        start: usize,
        rows: &BatchRows<'_>,
        batch_size: usize,
        kv_caches: &[KvCache],
        metal_kvs: Option<&[frink_metal::attn::MetalKvBuffers]>,
    ) -> Option<usize> {
        let metal_kvs = metal_kvs?;
        // The fused stack attends causally.
        if rows.non_causal() {
            return None;
        }
        let start_pos = rows.start_pos();
        let mut run = 0usize;
        for li in start..self.layers.len() {
            let cache = &kv_caches[li];
            if self
                .metal_prefill_window(li, start_pos, batch_size)
                .is_none()
            {
                break;
            }
            // SLOTS: Metal holds this cache's, and the batch continues
            // them (`BatchRows::continues`).
            if metal_kvs[li].seq_len != cache.positions() || !rows.continues(cache) {
                break;
            }
            if !self.stack_layer_launches(li) {
                break;
            }
            run += 1;
        }
        // Every streamed layer of a run stays pinned whole until the one
        // command buffer completes, so the run ends where the slab cannot
        // hold the next one too.
        let run = self.stack_run_fitting_slab(start, run);
        (run >= 2).then_some(run)
    }

    /// Try [`frink_metal::attn::launch_prefill_dense_stack`] for
    /// `run_len` layers starting at `start`. Advances host + Metal KV
    /// on success.
    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    pub(super) fn try_metal_prefill_dense_stack(
        &self,
        start: usize,
        run_len: usize,
        hidden_batch: &[f32],
        rows: &BatchRows<'_>,
        batch_size: usize,
        metal_kvs: &mut [frink_metal::attn::MetalKvBuffers],
        kv_caches: &mut [KvCache],
        host_kv_authoritative: bool,
        outputs: OutputRows,
    ) -> Option<Vec<f32>> {
        // The run-length check saw a uniform window on every layer.
        let windows: Vec<Option<usize>> = (start..start + run_len)
            .map(|l| {
                self.metal_prefill_window(l, rows.start_pos(), batch_size)
                    .flatten()
            })
            .collect();
        let h_out = self.launch_stack_run(
            start,
            hidden_batch,
            rows.metal_positions(),
            &windows,
            &mut [StackLane {
                kvs: &mut metal_kvs[start..start + run_len],
                rows: batch_size,
            }],
            outputs,
        )?;
        let kvs = &mut metal_kvs[start..start + run_len];
        for (mkv, cache) in kvs.iter_mut().zip(&mut kv_caches[start..start + run_len]) {
            Self::advance_host_kv_after_metal_prefill(
                mkv,
                cache,
                batch_size,
                host_kv_authoritative,
            );
        }
        Some(h_out)
    }

    /// The run of `windows.len()` layers from `start` in one command
    /// buffer, over one sequence's rows or several's, and the rows of its
    /// last layer that `outputs` names. The lanes' device
    /// KV has their rows afterwards; the host's is the caller's to bring
    /// in step. `None` when it did not launch.
    #[cfg(feature = "metal")]
    pub(super) fn launch_stack_run(
        &self,
        start: usize,
        hidden_batch: &[f32],
        positions: RopePositions<'_>,
        windows: &[Option<usize>],
        lanes: &mut [StackLane<'_>],
        outputs: OutputRows,
    ) -> Option<Vec<f32>> {
        // `None` for an activation no fused kernel implements: the
        // stack does not launch, rather than running it as GELU.
        let gelu = self
            .config
            .model_ffn_act()
            .and_then(GluAct::fused_kernel_gelu_flag)?;
        // Every expert of each streamed layer in the run, pinned before
        // anything is encoded and held until the command buffer has
        // completed: the GPU routes inside it, so which experts it reads
        // is unknown until then.
        let pins = self.pin_stack_run(start, windows.len())?;
        let mut launch = |view: Option<&frink_core::expert_store::SlabView<'_>>| {
            self.launch_prefill_stack(
                start,
                hidden_batch,
                positions,
                windows,
                lanes,
                gelu,
                view,
                &pins,
                outputs,
            )
        };
        let h_out = match self.expert_store() {
            Some(store) if pins.iter().any(Option::is_some) => launch(Some(&store.slab()?))?,
            _ => launch(None)?,
        };
        self.note_stack_streamed(&pins);
        Some(h_out)
    }

    /// The encode-and-wait half of [`Self::launch_stack_run`],
    /// with streamed layers read through `view` at the slots `pins` hold.
    #[cfg(feature = "metal")]
    #[allow(clippy::too_many_arguments)]
    fn launch_prefill_stack(
        &self,
        start: usize,
        hidden_batch: &[f32],
        positions: RopePositions<'_>,
        windows: &[Option<usize>],
        lanes: &mut [StackLane<'_>],
        gelu: bool,
        view: Option<&frink_core::expert_store::SlabView<'_>>,
        pins: &[Option<LayerPins>],
        outputs: OutputRows,
    ) -> Option<Vec<f32>> {
        let slabs: Vec<Option<StackSlab<'_>>> = pins
            .iter()
            .map(|p| match (p, view) {
                (Some((_, map)), Some(view)) => Some(StackSlab { view, slot_of: map }),
                _ => None,
            })
            .collect();
        let chosen = RoutedLog::new();
        let slab = |li: usize| slabs[li - start].as_ref();
        let prefill_layers = self.stack_layers(start, windows, slab, &chosen)?;
        let batch_size = lanes.iter().map(|l| l.rows).sum();
        let out = frink_metal::attn::launch_prefill_dense_stack(
            hidden_batch,
            &prefill_layers,
            lanes,
            self.config.n_heads,
            batch_size,
            self.metal_rope(),
            positions,
            self.config.rms_norm_eps,
            gelu,
            self.metal_score(),
            None,
            None,
            outputs,
        )
        .ok()?;
        self.observe_routed(chosen.read());
        Some(out)
    }

    /// What the stack launches for the layers of `windows` from `start`,
    /// the streamed ones out of `slab`. A watched layer that routes writes
    /// what it chose to `chosen`.
    #[cfg(feature = "metal")]
    pub(super) fn stack_layers<'a>(
        &'a self,
        start: usize,
        windows: &[Option<usize>],
        slab: impl Fn(usize) -> Option<&'a StackSlab<'a>>,
        chosen: &'a RoutedLog,
    ) -> Option<Vec<frink_metal::attn::PrefillDenseLayerMetal<'a>>> {
        let mut prefill_layers = Vec::with_capacity(windows.len());
        for (li, &window) in (start..).zip(windows) {
            let layer = &self.layers[li];
            let mut ffn =
                self.metal_prefill_ffn(li, layer, &self.config, self.lora_attached(), slab(li))?;
            match &mut ffn {
                frink_metal::attn::PrefillFfnMetal::Dense { .. } => {
                    layer.moe.record_activations(&[0])
                }
                frink_metal::attn::PrefillFfnMetal::Moe(moe) => {
                    moe.report = self.report_to(li, chosen)
                }
            }
            let (q, k, v, o) = (
                layer.attn.q_proj.mul_mm_sg_launch()?,
                layer.attn.k_proj.mul_mm_sg_launch()?,
                layer.attn.v_proj.mul_mm_sg_launch()?,
                layer.attn.o_proj.mul_mm_sg_launch()?,
            );
            prefill_layers.push(frink_metal::attn::PrefillDenseLayerMetal {
                // `?`, not a `&`: the kernel applies the RMSNorm itself
                // and the post-norm-only topology has no weight to give
                // it, so the stack declines and the host body runs. See
                // `crate::norm`.
                attn_norm_w: layer.attn.norm_weight.rms_weights()?,
                ffn_norm_w: layer.moe.norm_weight.rms_weights()?,
                q,
                // `kvs` below is the run's own slice of the caches.
                kv: frink_metal::attn::LayerKv::Own {
                    k,
                    v,
                    slot: li - start,
                },
                o,
                ffn,
                post_attn_norm: layer.attn.post_attn_norm.as_ref(),
                post_ffn_norm: layer.attn.post_ffn_norm.as_ref(),
                extras: self.metal_attn_extras(layer),
                rope: self.metal_layer_rope(li),
                window,
                layer_idx: li as u32,
                per_layer: None,
                out_scale: None,
                streams: None,
            });
        }
        Some(prefill_layers)
    }
}
