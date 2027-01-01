//! Which fused GPU launches may serve this model and each of its
//! layers: the model-wide predicate every fused stack shares, the per-
//! layer attention / FFN / MoE checks, and the views and RoPE
//! descriptions those launches are handed.

#[cfg(feature = "metal")]
use frink_core::weight_matrix::WeightMatrix;
#[cfg(any(
    feature = "metal",
    any(feature = "cuda", feature = "rocm"),
    feature = "vulkan"
))]
use frink_moe::GluAct;

use crate::config::ModelConfig;
#[cfg(feature = "metal")]
use crate::layer_shapes::AttnShape;

#[cfg(feature = "metal")]
use super::fused_view;
use super::{Decoder, LayerWeights, MoeWeights};
#[cfg(feature = "metal")]
use super::{ExpertBacking, MoePackedQ4Planes};

/// Whether the fused Metal attention block is switched on in this
/// process: dense Metal AND `FRINK_METAL_ATTN`. ONE spelling for every
/// site that asks. `KvWindowPolicy::from_env` once read the second half
/// alone, so `FRINK_METAL=0 FRINK_METAL_ATTN=1` (or a host-pinned test)
/// turned the host's KV window eviction off for a device path that
/// could not run.
#[cfg(feature = "metal")]
pub(crate) fn metal_attn_switched_on() -> bool {
    frink_core::metal_dense_enabled() && frink_metal::attn::metal_attn_enabled()
}

impl Decoder {
    /// Metal's launch description for `m`, or `None` when no kernel
    /// serves its storage. Delegates to `crate::metal_launch`, which is
    /// where both this file and `crate::gdn` read it from.
    #[cfg(feature = "metal")]
    pub(super) fn metal_matvec_launch<'a>(
        m: &'a WeightMatrix,
    ) -> Option<frink_metal::gpu::MatvecLaunch<'a>> {
        crate::metal_launch::matvec(m)
    }

    /// The per-model facts no fused Metal kernel implements, as ONE
    /// predicate the four Metal eligibility checks share.
    ///
    /// Five today. `residual_scale`: every fused launch that folds a
    /// residual add in -- the dense decode stack, the resident MoE
    /// decode stack, and both prefill stacks -- adds the branch output
    /// to the stream on device, with no uniform for a multiplier, so a
    /// Granite layer served by any of them would be scaled by the host
    /// bodies and not by the GPU. `clamp_kqv`: the fused launches apply
    /// the QKV bias inside their kernels (`AttnExtras`) and clamp
    /// nothing, so a DBRX or clamped-OLMo layer served by any of them
    /// would run unclamped projections while the host bodies clamp
    /// (`decoder/qkv_bias.rs`). An FFN activation the kernels cannot
    /// spell: every fused dense launch takes a `gelu: bool`, so the
    /// ungated ReLU-squared FFN (`GluAct::Reglu`, arcee) has no value to
    /// pass and every site that asks `fused_kernel_gelu_flag` gets
    /// `None` -- this predicate keeps the whole model off the stacks so
    /// that a layer is never half-served. And per-layer shapes: the
    /// stacks size Q/K/V and the Metal KV plane from ONE head count
    /// (`n_heads` is a launch argument, `MetalKvBuffers` one geometry),
    /// so a model whose layers disagree (`crate::layer_shapes`, deci /
    /// openelm) stays on the host bodies, which read each layer's own.
    /// And the per-position attention temperature
    /// (`crate::attn_temperature`): no fused launch takes a per-token Q
    /// scale, so a Ministral-3 layer served by any of them would attend
    /// at temperature 1 while the host bodies step it with position.
    /// Either way it is the same weights answering differently
    /// depending on which backend took the token, the exact failure
    /// `attention_scale` is fenced off for next door.
    ///
    /// It is one function rather than four spellings because the GPU
    /// router's eligibility check has already drifted four ways in this
    /// file -- prefill tested three conditions, fused decode two, and
    /// the whole-stack decode NONE.
    ///
    /// `lora_attached` is the fifth fact, and the first that is not a
    /// property of the file: a LoRA delta lives inside a
    /// `WeightMatrix::Adapted` and is served by that type's methods,
    /// while every fused stack takes its weights as raw bytes through
    /// `metal_matvec_launch` / `mul_mm_sg_launch` (both answer `None`
    /// for an adapted matrix). Fencing the whole model here, too, is
    /// what keeps a model with an adapter on one layer from being served
    /// half by a stack and half by the host.
    ///
    /// Named for the backend that had fused stacks first. The CUDA
    /// resident prefill layer (`decoder/cuda_prefill.rs`, #259) asks the
    /// same question through `fused_view`, because the facts are
    /// properties of the model and not of the kernel language. The
    /// Vulkan stack asks [`Self::fused_can_serve_layers`] and sizes each
    /// layer from its own shape (`vulkan_stack`).
    #[cfg(any(feature = "metal", any(feature = "cuda", feature = "rocm")))]
    pub(super) fn metal_can_serve_model(config: &ModelConfig, lora_attached: bool) -> bool {
        Self::metal_can_serve_layers(config, lora_attached) && config.cache_geometry_uniform()
    }

    /// [`Self::metal_can_serve_model`] without the one fact that is
    /// about a launch and not a kernel: that every layer has the same
    /// head counts. The Metal prefill run takes each layer's own counts
    /// and its own KV mirror (`frink_metal::gdn_prefill_attn`), so it
    /// asks this; everything else asks the whole predicate.
    #[cfg(any(feature = "metal", feature = "cuda", feature = "rocm"))]
    pub(super) fn metal_can_serve_layers(config: &ModelConfig, lora_attached: bool) -> bool {
        Self::fused_can_serve_layers(config, lora_attached, false)
    }

    /// The shared model fence for stacks with an unscaled residual and
    /// no parallel Mamba-2 block. Vulkan can mask chunks per query.
    #[cfg(any(
        feature = "metal",
        feature = "cuda",
        feature = "rocm",
        feature = "vulkan"
    ))]
    pub(super) fn fused_can_serve_layers(
        config: &ModelConfig,
        lora_attached: bool,
        supports_chunked_windows: bool,
    ) -> bool {
        Self::fused_can_serve_scaled_layers(config, lora_attached)
            && config.residual_scale.is_none()
            && !config.parallel_ssm
            && (supports_chunked_windows || !config.swa_chunked)
    }

    /// The Metal hybrid and prefill stacks apply Granite's residual
    /// scale and can run a Mamba-2 mixer beside attention.
    #[cfg(feature = "metal")]
    pub(super) fn metal_can_serve_scaled_layers(config: &ModelConfig, lora_attached: bool) -> bool {
        Self::fused_can_serve_scaled_layers(config, lora_attached) && !config.swa_chunked
    }

    #[cfg(any(
        feature = "metal",
        feature = "cuda",
        feature = "rocm",
        feature = "vulkan"
    ))]
    fn fused_can_serve_scaled_layers(config: &ModelConfig, lora_attached: bool) -> bool {
        Self::fused_refusal(config, lora_attached).is_none()
    }

    /// The first fact that keeps the whole model off every fused stack,
    /// in the words a user reads ([`Self::decode_attention_on_host`]).
    ///
    /// The check and the message are one list, so a fact cannot be
    /// fenced without a reason to print.
    #[cfg(any(
        feature = "metal",
        feature = "cuda",
        feature = "rocm",
        feature = "vulkan"
    ))]
    fn fused_refusal(config: &ModelConfig, lora_attached: bool) -> Option<&'static str> {
        let facts = [
            (lora_attached, "a LoRA adapter is attached"),
            // `minimax-01.cpp:249,428`: the residual a fused kernel
            // adds its branch to is the PRE-NORM's output, which never
            // leaves the device in any of these stacks
            // (`crate::normed_residual`).
            (
                config.normed_residual_scale.is_some(),
                "the residual is the pre-norm's output",
            ),
            // `beam.cpp:109-113` scales the stream as well as the branch;
            // every fused launch adds its branch to an unscaled stream,
            // and the hybrid and prefill runs' `residual_scale` uniform
            // is a branch scale only (`crate::residual_form`).
            (
                config.residual_form.device_refusal().is_some(),
                "the residual stream is scaled as well as the branch",
            ),
            // `muse-spark.cpp:129-133,145,191-192`: a norm over the
            // heads before `wo`, and post-norms in the two forms no
            // fused kernel spells (`crate::post_norm`).
            (
                config.block_norms.device_refusal().is_some(),
                "a norm over the heads, or a post-norm of another form",
            ),
            // No fused launch projects the experts' operand down and
            // their sum back up (`crate::moe_latent`, `maion-coder.cpp:
            // 118-130`).
            (
                config.moe_latent.is_some(),
                "the experts run in a narrower latent width",
            ),
            // Every fused MoE launch takes one expert geometry for the
            // model; `clover-moe.cpp:70` and `ergo.cpp:61` size each
            // layer's experts by its own `n_ff_exp(il)`.
            (
                config.expert_ffn_per_layer.is_some(),
                "the experts' width differs by layer",
            ),
            // No fused launch routes V through value experts
            // (`crate::value_experts`, `k2-horizon.cpp:136-207`).
            (
                config.value_experts.is_some(),
                "V is routed through experts",
            ),
            // No fused stack keeps every layer's input to mix the next
            // ones from (`crate::mudd`, `limite.cpp:117-157`).
            (
                config.mudd.is_some(),
                "a layer's input mixes earlier layers' inputs",
            ),
            // No fused head launch spells the sigmoid logit cap
            // (`crate::logit_cap`, `limite.cpp:255-261`), and a folded
            // argmax id must not be capped by one that could reorder.
            (
                config
                    .final_logit_softcap
                    .is_some_and(|cap| cap.tanh().is_none()),
                "the logits have a sigmoid cap",
            ),
            // No fused launch routes a token to an adapter slot or adds a
            // per-row LoRA delta, and the stacks keep one KV plane per
            // layer with no router layer past them
            // (`crate::adapter_switch`, `granite-switch.cpp:262-286`).
            (
                config.adapter_switch.is_some(),
                "each token picks its own adapter",
            ),
            (config.clamp_kqv.is_some(), "Q, K and V are clamped"),
            (
                config.attn_temperature.is_some(),
                "the attention temperature changes with position",
            ),
            // BitNet's two inner norms (`crate::sub_norms`): no fused
            // kernel norms between attention and `wo`, or between the
            // activation and `down`.
            (
                config.block_sub_norms,
                "a norm before the attention and FFN output projections",
            ),
            // Every fused launch bakes the pre-FFN norm over the
            // POST-ATTENTION residual into its kernel; a parallel layer
            // norms the layer INPUT (`crate::parallel_residual`).
            (
                config.parallel_residual,
                "attention and FFN read the same input",
            ),
            // The GPU embedding gather has no add and no stack sees
            // `pos` for it (`crate::position_embd`).
            (config.learned_positions, "learned position embeddings"),
            // No fused kernel norms Q and K without a weight after
            // RoPE (`crate::weightless_qk_norm`).
            (
                config.weightless_qk_norm != crate::weightless_qk_norm::WeightlessQkNorm::Off,
                "a Q and K norm without weights",
            ),
            // No fused kernel adds a per-key bias (`crate::alibi`).
            (config.alibi_max_bias.is_some(), "ALiBi position bias"),
            // Every fused launch takes ONE epsilon for the whole layer;
            // `muse-glimmer.cpp:63` runs its post-norms at a literal
            // 1e-8 and its pre-norms at the model's
            // (`NormFacts::post_norm_eps_literal`), so a model whose
            // two epsilons differ stays on the host rather than having
            // its post-norms silently run at the wrong one.
            (
                config.post_norm_eps() != config.rms_norm_eps,
                "the post-norms have their own epsilon",
            ),
            // Every fused launch takes ONE head width for K and V (the
            // KV buffers, the attention tile, the `wo` fold); MiMo-V2's
            // split widths stay on the host (`crate::kv_head_dims`).
            (config.kv_head_dims_split(), "K and V heads differ in width"),
            // ...and ONE head width for every layer: `domyn-edge.cpp:42,
            // 87` sizes its sliding layers' heads by
            // `attention.key_length_swa`, which only the host bodies
            // read per layer (`crate::swa_head_dims`).
            (
                config.head_dims_vary_by_layer(),
                "the head width differs by layer",
            ),
            // No fused kernel scales the branch after its `wo` fold
            // (`crate::attn_value_scale`).
            (
                config.attn_value_scale.is_some(),
                "the attention output is scaled",
            ),
            // Every fused launch indexes `layers[l]` and `metal_kvs[l]`
            // with ONE `l`; a looped model's logical layers outnumber
            // its weights (`crate::layer_loops`).
            (
                config.layer_loops.is_some(),
                "the layers run more than once",
            ),
            // Talkie: an embedding norm no gather kernel applies, a
            // second residual no stack carries, a per-head SCALAR Q gain
            // and a weightless K norm no `AttnExtras` spells
            // (`crate::skip_stream`, `QkNormStyle::PerHeadScalar`).
            (
                config.skip_stream,
                "a second residual stream from the embeddings",
            ),
            (
                config.qk_norm_style == crate::capability::QkNormStyle::PerHeadScalar,
                "Q is scaled by one number per head",
            ),
            // `model_ffn_act` is `None` for an activation that varies
            // by layer (xIELU's parameters), which no fused kernel
            // takes; `fused_kernel_gelu_flag` is `None` for one no
            // kernel spells.
            (
                config
                    .model_ffn_act()
                    .and_then(GluAct::fused_kernel_gelu_flag)
                    .is_none(),
                "the FFN activation has no GPU kernel",
            ),
            // Each fused launch takes ONE rotary width (`MetalRope::
            // rot_dim`); a model whose sliding layers rotate a
            // different width from its full ones (`rope_dim_swa`,
            // Step-3.5 and Laguna-XS.2) stays on the host bodies, which
            // read each layer's own through `layer_rope`.
            (
                config.rope_dim_varies_by_layer(),
                "the rotary width differs by layer",
            ),
        ];
        facts
            .into_iter()
            .find_map(|(holds, why)| holds.then_some(why))
    }

    /// Why a decode step's attention stays on the CPU, or `None` when a
    /// fused stack takes it. The stacks are asked themselves; the reason
    /// comes from the fence that refused.
    #[cfg(feature = "metal")]
    fn decode_attention_refusal(&self) -> Option<&'static str> {
        let on_a_stack = self
            .layers
            .iter()
            .all(|l| self.layer_supports_metal_stack_attn(l));
        if on_a_stack || self.metal_hybrid_serves() {
            return None;
        }
        let config = &self.config;
        if let Some(why) = Self::fused_refusal(config, self.lora_attached()) {
            return Some(why);
        }
        let mixers = || (0..self.layers.len()).map(|l| config.layer_shape(l).attention);
        // Qwen3.5 and Qwen3-Next: the gated delta net's layers and the
        // attention between them run on Metal in runs of their own
        // (`fused_recurrent_run`).
        if mixers().any(|m| m == AttnShape::Gdn) {
            return None;
        }
        let attends = |l: &usize| matches!(config.layer_shape(*l).attention, AttnShape::Gqa { .. });
        let of_a_layer = || {
            (0..self.layers.len()).filter(attends).find_map(|l| {
                self.fused_attn_layer_refusal(
                    &self.layers[l],
                    fused_view::FusedAttnCaps::METAL_STACK,
                    config.parallel_ssm,
                )
            })
        };
        config
            .swa_chunked
            .then_some("the sliding window moves in chunks")
            .or(config
                .residual_scale
                .and(Some("each branch has a residual multiplier")))
            .or_else(of_a_layer)
            .or((!config.cache_geometry_uniform()).then_some("the layers' attention shapes differ"))
            .or(Some("a weight's type has no GPU kernel"))
    }

    /// The line a user gets at load when Metal is on and the model's
    /// attention does not run there, `None` otherwise (#980).
    ///
    /// It speaks of decoding only: a prefill can still send a layer's
    /// attention to the device, one launch at a time
    /// (`decoder/host_attention.rs`), and the matrix products may run
    /// there either way.
    pub fn placement_notice(&self) -> Option<String> {
        #[cfg(feature = "metal")]
        if metal_attn_switched_on() {
            return self
                .decode_attention_refusal()
                .map(|why| format!("attention runs on the CPU while decoding: {why}"));
        }
        None
    }

    /// True when this layer can use the fused Metal attention block
    /// (Norm or NeoX RoPE, quantized projections; QKV bias + QK-norm
    /// via [`frink_metal::attn::AttnExtras`]).
    #[cfg(feature = "metal")]
    pub(super) fn layer_supports_metal_attn(&self, layer: &LayerWeights) -> bool {
        self.layer_supports_metal_attn_under(layer, fused_view::FusedAttnCaps::METAL)
    }

    /// Both Metal attention predicates, under the caps each launch family
    /// has. The backend-neutral questions are `fused_view`'s; what is
    /// left is whether Metal has a launch for every projection.
    #[cfg(feature = "metal")]
    fn layer_supports_metal_attn_under(
        &self,
        layer: &LayerWeights,
        caps: fused_view::FusedAttnCaps,
    ) -> bool {
        self.layer_supports_fused_attn(layer, caps)
            && Self::metal_matvec_launch(&layer.attn.q_proj).is_some()
            && Self::metal_matvec_launch(&layer.attn.k_proj).is_some()
            && Self::metal_matvec_launch(&layer.attn.v_proj).is_some()
            && Self::metal_matvec_launch(&layer.attn.o_proj).is_some()
    }

    /// [`Self::layer_supports_metal_attn`] for the fused stacks, which
    /// also apply the attention sinks and `wo`'s bias (gpt-oss, #627).
    /// It is what `use_metal_attn` asks; a per-layer launch is kept off
    /// the layers only a stack serves by [`Self::layer_needs_metal_stack`].
    #[cfg(feature = "metal")]
    pub(super) fn layer_supports_metal_stack_attn(&self, layer: &LayerWeights) -> bool {
        self.layer_supports_metal_attn_under(layer, fused_view::FusedAttnCaps::METAL_STACK)
    }

    /// Layer features only the fused stacks implement — the per-layer
    /// Metal launches would silently skip them (wrong output).
    #[cfg(feature = "metal")]
    pub(super) fn layer_needs_metal_stack(&self, layer: &LayerWeights, layer_idx: usize) -> bool {
        // The sinks and `wo`'s bias (`FusedAttnCaps::METAL` refuses
        // both), and gpt-oss's FFN: its router bias, expert biases and
        // clamped SwiGLU have kernels on the MoE decode stack and the
        // prefill stack only (`frink_metal::moe_oai`).
        layer.attn.sinks.is_some()
            || layer.attn.o_bias.is_some()
            || self.gpt_oss.is_some()
            || layer.attn.post_attn_norm.is_some()
            || layer.attn.post_ffn_norm.is_some()
            || self.config.layer_spec(layer_idx).sliding_window.is_some()
            || !self.config.layer_ffn_acts(layer_idx).all_swiglu()
            // `Some(base)` when this layer rotates at the model's own
            // base, so this ONE comparison covers both stack-only RoPE
            // facts: a per-layer base (Gemma-3's sliding layers) and a
            // layer that does not rotate at all (`crate::rope_layers`,
            // EXAONE-4 32B's full-attention layers). A second predicate
            // beside it is exactly the drift this file keeps paying for.
            || self.config.layer_spec(layer_idx).rope.map(|r| r.theta)
                != Some(self.config.rope_theta)
    }

    /// BOTH halves of layer `il`'s RoPE, in the shape the Metal
    /// launches take.
    ///
    /// One conversion, every Metal call site, because
    /// `ModelConfig::layer_rope` returning a pair and the launches
    /// taking a pair is only worth anything while nothing in between
    /// gets to take one half and default the other. That is exactly
    /// what the fused stacks used to do: a per-layer `rope_theta` beside
    /// ONE `freq_factors` slice for the whole run, which refused
    /// Gemma-3 4B/12B/27B off the fused path entirely rather than rope
    /// five layers in six at the wrong scale.
    #[cfg(feature = "metal")]
    pub(super) fn metal_layer_rope(
        &self,
        layer_idx: usize,
    ) -> Option<frink_metal::attn::LayerRope<'_>> {
        // Exhaustive on purpose: the third field is the rotary width,
        // which the Metal kernels take as ONE uniform for every layer
        // (`MetalRope::rot_dim`, from `metal_rope`). A layer whose width
        // differs from the model's must never reach a launch, and
        // `metal_can_serve_model` refuses such a model up front; this
        // is the check that the fence held, not a second fence.
        let crate::config::LayerRopeParams {
            theta,
            freq_factors,
            rot_dim,
            attn_factor,
        } = self.config.layer_spec(layer_idx).rope?;
        assert_eq!(
            attn_factor, self.config.rope_attn_factor,
            "layer {layer_idx} rotates at a magnitude of its own"
        );
        assert_eq!(
            rot_dim,
            self.config.rope_dim.filter(|w| *w < self.config.head_dim),
            "layer {layer_idx} rotates a different width from the model's; \
             `metal_can_serve_model` must have refused this model"
        );
        Some(frink_metal::attn::LayerRope {
            theta,
            freq_factors,
        })
    }

    /// [`Self::fused_attn_extras`] -- the ONE exhaustive destructure of
    /// `AttnWeights`, in `fused_view` -- in Metal's spelling.
    ///
    /// Under the stacks' caps, so the sinks and `wo`'s bias come through;
    /// a per-layer launch handed them refuses
    /// (`AttnExtras::refuse_stack_only`), and the decoder never hands
    /// them one (`layer_needs_metal_stack`).
    #[cfg(feature = "metal")]
    pub(super) fn metal_attn_view<'a>(
        &self,
        layer: &'a LayerWeights,
    ) -> Option<frink_metal::attn::AttnExtras<'a>> {
        self.metal_attn_view_under(layer, fused_view::FusedAttnCaps::METAL_STACK)
    }

    /// [`Self::metal_attn_view`] under another launch family's caps.
    #[cfg(feature = "metal")]
    pub(super) fn metal_attn_view_under<'a>(
        &self,
        layer: &'a LayerWeights,
        caps: fused_view::FusedAttnCaps,
    ) -> Option<frink_metal::attn::AttnExtras<'a>> {
        Some(self.metal_attn_view_from(Self::fused_attn_extras(layer, caps)?))
    }

    /// The one conversion of [`fused_view::FusedAttnExtras`] into
    /// Metal's spelling, whichever question produced them.
    #[cfg(feature = "metal")]
    pub(super) fn metal_attn_view_from<'a>(
        &self,
        extras: fused_view::FusedAttnExtras<'a>,
    ) -> frink_metal::attn::AttnExtras<'a> {
        let fused_view::FusedAttnExtras {
            q_bias,
            k_bias,
            v_bias,
            q_norm,
            k_norm,
            sinks,
            o_bias,
        } = extras;
        frink_metal::attn::AttnExtras {
            q_bias,
            k_bias,
            v_bias,
            q_norm,
            k_norm,
            v_norm: None,
            score: self.metal_score(),
            sinks,
            o_bias,
        }
    }

    /// gpt-oss's FFN additions to layer `l` for the Metal MoE stacks, or
    /// `None` for every other model.
    #[cfg(feature = "metal")]
    pub(super) fn metal_moe_oai(&self, l: usize) -> Option<frink_metal::moe_oai::MoeOaiMetal<'_>> {
        let oai = self.gpt_oss.as_ref()?.layers.get(self.physical_index(l))?;
        let (gate_bias, up_bias, down_bias) = oai.expert_bias.shared_planes();
        Some(frink_metal::moe_oai::MoeOaiMetal {
            router_bias: &oai.router_bias,
            gate_bias,
            up_bias,
            down_bias,
            alpha: frink_moe::SWIGLU_OAI_ALPHA,
            limit: frink_moe::SWIGLU_OAI_LIMIT,
        })
    }

    /// Whether the MoE decode stack (`MoeLayerMetal`) carries everything
    /// layer `l` needs. It has per-layer RoPE, a window, the sinks, `wo`'s
    /// bias and gpt-oss's FFN; it has no sandwich norms and only a SwiGLU
    /// (plain, or gpt-oss's clamped one through `metal_moe_oai`).
    #[cfg(feature = "metal")]
    pub(super) fn layer_fits_metal_moe_stack(&self, layer: &LayerWeights, l: usize) -> bool {
        layer.attn.post_attn_norm.is_none()
            && layer.attn.post_ffn_norm.is_none()
            && self.config.layer_ffn_acts(l).all_swiglu()
            && (self.gpt_oss.is_none() || self.metal_moe_oai(l).is_some())
    }

    /// Optional QKV bias / QK-norm ops for the Metal attn paths, for a
    /// layer [`Self::layer_supports_metal_attn`] has admitted. The
    /// `expect` can only fire when a launch site runs without asking
    /// that predicate, which is the drift this file's eligibility
    /// checks exist to stop, and a panic there beats a silent answer
    /// without the gate or the sinks.
    #[cfg(feature = "metal")]
    pub(super) fn metal_attn_extras<'a>(
        &self,
        layer: &'a LayerWeights,
    ) -> frink_metal::attn::AttnExtras<'a> {
        self.metal_attn_view(layer)
            .expect("layer_supports_metal_attn admits this layer, so its weights have a Metal view")
    }

    /// GPU expert residency only when Metal attention stays on-device
    /// (when the Metal dense+attn path is active). Avoids CPU-attention
    /// ↔ GPU-expert activation ping-pong on Metal MoE.
    #[cfg(feature = "metal")]
    pub(super) fn expert_residency_plan(
        &self,
        use_metal_attn: bool,
    ) -> Option<frink_moe::ResidencyPlan> {
        if metal_attn_switched_on() && !use_metal_attn {
            return None;
        }
        self.gpu_vram_budget_bytes.map(|b| self.residency_plan(b))
    }

    #[cfg(not(feature = "metal"))]
    pub(super) fn expert_residency_plan(
        &self,
        _use_metal_attn: bool,
    ) -> Option<frink_moe::ResidencyPlan> {
        self.gpu_vram_budget_bytes.map(|b| self.residency_plan(b))
    }

    /// Map this checkpoint's RoPE onto the Metal kernel uniforms:
    /// pairing convention, rotary width (`n_rot`), and ggml `rope_yarn`'s
    /// `mscale`. The last two are what
    /// [`Decoder::apply_rope_head_theta`] and
    /// [`Decoder::apply_rope_attn_factor`] do on the CPU side, so the
    /// two backends stay one graph.
    #[cfg(feature = "metal")]
    pub(super) fn metal_rope(&self) -> frink_metal::attn::MetalRope {
        use crate::config::RopeLayout;
        let layout = match self.config.rope_layout {
            RopeLayout::Norm => frink_metal::attn::MetalRopeLayout::Norm,
            RopeLayout::Neox => frink_metal::attn::MetalRopeLayout::Neox,
        };
        frink_metal::attn::MetalRope {
            layout,
            rot_dim: self
                .config
                .rope_dim
                .filter(|rot| *rot < self.config.head_dim),
            attn_factor: self.config.rope_attn_factor,
            // The config holds YaRN as divisors (#1164).
            yarn: None,
        }
    }

    /// Dense FFN (single expert) with Metal-capable gate/up/down.
    #[cfg(feature = "metal")]
    pub(super) fn layer_supports_metal_dense_ffn(layer: &LayerWeights) -> bool {
        Self::is_dense_layer(layer)
            // No fused FFN kernel adds a bias (`crate::proj_bias`).
            && layer.moe.dense_bias.is_none()
            && layer.moe.with_expert(0, |ex| {
                Self::metal_matvec_launch(&ex.gate).is_some()
                    && Self::metal_matvec_launch(&ex.up).is_some()
                    && Self::metal_matvec_launch(&ex.down).is_some()
            })
    }

    /// True when a plain top-k softmax over the raw router logits picks
    /// the SAME experts with the SAME weights that
    /// [`Self::route_for_layer`] would.
    ///
    /// Every Metal MoE path either routes on the GPU (which implements
    /// exactly that plain top-k and takes no other input) or, in
    /// `launch_moe_decode_pre`'s case, used to re-implement it on the
    /// host. `route_for_layer` has three arms this does not: grouped
    /// routing, a per-expert router bias (`exp_probs_bias`), and
    /// `expert_weights_scale`. A checkpoint carrying any of them routes
    /// to DIFFERENT experts with DIFFERENT weights depending on which
    /// backend served the token -- not an error, a different model.
    ///
    /// One predicate rather than the four hand-copied `.is_none()` lists
    /// this used to be, because those lists had already drifted three
    /// ways: the prefill sites checked all three conditions, the fused
    /// decode layer checked two of them, and the whole-stack decode
    /// checked none. Mirror `route_for_layer` arm for arm when either
    /// changes.
    ///
    /// A layer with a second bank (`crate::chunk_experts`) routes the same
    /// and is still not theirs: they run one bank with the router.
    // Read by the three Metal MoE eligibility predicates, and by
    // `the_gpu_router_predicate_admits_only_routing_it_reproduces`. A
    // CPU-only build has no Metal path to gate, so it is dead there.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(super) fn gpu_router_matches_host_routing(
        layer: &LayerWeights,
        config: &ModelConfig,
    ) -> bool {
        Self::routing_is_plain_top_k(layer, config) && layer.moe.chunk.is_none()
    }

    /// [`Self::gpu_router_matches_host_routing`] for a launch that takes
    /// the host's choice and runs one bank at a time
    /// ([`Self::try_metal_moe_prefill_batch`]).
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(super) fn routing_is_plain_top_k(layer: &LayerWeights, config: &ModelConfig) -> bool {
        Self::weighs_by_plain_softmax(layer, config)
            && config.moe.selection == frink_moe::SelectionRule::BiasAfterGating
    }

    /// [`Self::routing_is_plain_top_k`] but for what the router ranks,
    /// which is all a launch has to ask that is given the host's choice.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(super) fn weighs_by_plain_softmax(layer: &LayerWeights, config: &ModelConfig) -> bool {
        matches!(config.moe.gating, frink_moe::GatingFunction::Softmax)
            // Every GPU router reads `normed2`; a model whose router
            // reads the raw layer input (`crate::router_input`) would
            // route on the wrong tensor at full speed.
            && config.router_input == crate::router_input::RouterInput::NormedFfnInput
            // Conservative on purpose: `route_for_layer` only takes its
            // grouped arm for `n_groups > 1`, but a checkpoint that
            // declares the key at all is one this kernel was never
            // checked against.
            && config.moe.expert_group_count.is_none()
            && layer.moe.exp_probs_bias.is_none()
            && config.moe.expert_weights_scale == 1.0
            // Where the weight lands: these launches put it on the
            // expert's output (`crate::routed_weight_site`).
            && !config.moe.routed_weight_before_ffn
            // Not routing, but every caller runs the experts on `normed2`
            // right after: a latent layer's read `ffn_latent_down` of it
            // (`crate::moe_latent`), and a layer with expert norms norms
            // each output before the combine (`crate::expert_norms`).
            && !layer.moe.experts_need_host()
    }

    /// Whether `launch_moe_topk_swiglu` computes what the host does for a
    /// layer's routed experts: SwiGLU, each output times its routing
    /// weight, summed at `hidden_dim`. So not a GeGLU layer, not a model
    /// that weights an expert's INPUT (`crate::routed_weight_site`), and
    /// not a latent layer or one with expert norms. A layer with shared
    /// experts keeps the host path, where they already ran.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(super) fn topk_launch_matches_host(
        moe: &MoeWeights,
        config: &ModelConfig,
        act: frink_moe::GluAct,
    ) -> bool {
        act.is_swiglu()
            && !config.moe.routed_weight_before_ffn
            && moe.shared_experts.is_empty()
            && !moe.experts_need_host()
    }

    /// MoE layer eligible for resident Metal decode (attn+router+experts
    /// without host residual ping-pong). Requires SwiGLU, no shared
    /// experts, resident or streamed expert backing, Metal router/QKV/O,
    /// and a routing decision the GPU router reproduces exactly.
    #[cfg(feature = "metal")]
    pub(super) fn layer_supports_metal_moe_resident(
        layer: &LayerWeights,
        config: &ModelConfig,
        lora_attached: bool,
    ) -> bool {
        Self::metal_can_serve_model(config, lora_attached)
            && !Self::is_dense_layer(layer)
            && layer.moe.shared_experts.is_empty()
            && Self::gpu_router_matches_host_routing(layer, config)
            && config.model_ffn_act().is_some_and(GluAct::is_swiglu)
            // Streamed experts are eligible too: the per-layer decode
            // arm routes them on the host, pins the top-k, and runs it
            // over the store's slot slab (`decoder::metal_moe_slab`).
            // Only the GPU-routed launches (the whole-model stack, the
            // fused layer) still keep to resident experts.
            && matches!(
                layer.moe.experts,
                ExpertBacking::Resident(_) | ExpertBacking::Stored { .. }
            )
            && Self::metal_matvec_launch(&layer.moe.router).is_some()
            && Self::metal_matvec_launch(&layer.attn.q_proj).is_some()
            && Self::metal_matvec_launch(&layer.attn.k_proj).is_some()
            && Self::metal_matvec_launch(&layer.attn.v_proj).is_some()
            && Self::metal_matvec_launch(&layer.attn.o_proj).is_some()
    }

    /// Contiguous Q4_0 expert planes for llama-style `mul_mv_id` MoE.
    #[cfg(feature = "metal")]
    pub(super) fn moe_packed_q4(moe: &MoeWeights) -> Option<frink_metal::gpu::MoePackedQ4<'_>> {
        moe.packed_q4.as_ref().map(MoePackedQ4Planes::view)
    }

    /// [`Self::moe_packed_q4`], only when every plane has a `mul_mv_id`
    /// kernel. The one fence the host-routed prefill and both fused
    /// decode launches take: a layer packed in a kind with no id kernel
    /// runs one matvec per expert instead (#448). The fused prefill
    /// stack fences on both id kernels itself (`PrefillMoeMetal::is_supported`).
    #[cfg(feature = "metal")]
    pub(super) fn moe_packed_id(moe: &MoeWeights) -> Option<frink_metal::gpu::MoePackedQ4<'_>> {
        Self::moe_packed_q4(moe).filter(|p| {
            frink_metal::gpu::moe_packed_mul_mv_id_supported(p.gate_kind, p.up_kind, p.down_kind)
        })
    }
}

#[cfg(test)]
mod tests {
    use crate::config::ModelConfig;

    /// Every `ModelConfig` field, destructured with no `..`, so a NEW
    /// field does not compile here until somebody has decided whether
    /// the fused Metal launches can serve a model that sets it (#403
    /// step 14, the plan's Metal guard). The decision lives in
    /// `Decoder::metal_can_serve_layers` (a whole-model refusal) or
    /// `Decoder::layer_needs_metal_stack` (per layer, through
    /// `crate::layer_spec::LayerSpec`); a field that needs neither is
    /// listed here with no further change, which is itself the decision.
    ///
    /// The same guard covers the CUDA, ROCm and Vulkan stacks: their
    /// model-wide fence is this one (`metal_can_serve_model` through
    /// `layer_supports_fused_attn` and `fused_prefill_dense_layer_eligible`,
    /// `fused_can_serve_layers` in `vulkan_stack_layer`), and their
    /// per-layer reads go through `LayerSpec` (#403), so a second
    /// destructure per backend would ask the same question again.
    #[test]
    fn every_config_field_has_a_metal_decision() {
        let ModelConfig {
            // Refused whole-model by `metal_can_serve_layers`
            // (`block_norms.device_refusal()`): no fused launch spells a
            // norm over the heads before `wo` or the post-norm forms
            // `muse-spark.cpp:129-133,145,191-192` use (`crate::post_norm`).
            block_norms: _,
            swa_chunked: _,
            name: _,
            kv_types: _,
            // The host body's. `kv_budget::host_flash_attn` refuses `off`
            // on a device run.
            flash_attn: _,
            flash_attn_forced_off: _,
            n_layers: _,
            n_mtp_blocks: _,
            hidden_dim: _,
            n_heads: _,
            n_kv_heads: _,
            head_dim: _,
            v_head_dim: _,
            vocab_size: _,
            rope_theta: _,
            rms_norm_eps: _,
            post_norm_eps: _,
            norm_function: _,
            moe: _,
            attention: _,
            sliding_window: _,
            n_dense_leading_layers: _,
            moe_interleave_step: _,
            moe_latent: _,
            // Refused in `metal_can_serve_scaled_layers`: every fused
            // launch takes one expert width (`clover-moe.cpp:70`).
            expert_ffn_per_layer: _,
            // Refused in `metal_can_serve_scaled_layers`: no fused launch
            // routes V through value experts (`crate::value_experts`).
            value_experts: _,
            // Refused in `fused_can_serve_scaled_layers`: no fused stack
            // keeps the earlier layers' inputs (`crate::mudd`).
            mudd: _,
            // Refused in `metal_can_serve_scaled_layers`: no fused launch
            // routes a token to an adapter slot (`crate::adapter_switch`).
            adapter_switch: _,
            rope_freqs: _,
            rope_freqs_long: _,
            rope_freqs_short: _,
            rope_orig_ctx: _,
            rope_dim: _,
            rope_dim_swa: _,
            // Refused in `fused_can_serve_scaled_layers` when two layers'
            // widths differ: every fused launch holds one head width
            // (`crate::swa_head_dims`).
            head_dims_swa: _,
            rope_attn_factor: _,
            // Quark's, whose residual form every fused stack refuses;
            // `Self::metal_layer_rope` checks it.
            rope_attn_factor_swa: _,
            rope_layout: _,
            qk_norm_style: _,
            swa_layers: _,
            rope_layers: _,
            layer_shapes: _,
            attn_logit_softcap: _,
            // Refused in `fused_can_serve_scaled_layers` when sigmoid
            // (`crate::logit_cap`); the tanh cap is folded or applied by
            // `Logits` on every stack.
            final_logit_softcap: _,
            embedding_scale: _,
            residual_scale: _,
            normed_residual_scale: _,
            residual_form: _,
            logit_multiplier: _,
            attention_scale: _,
            // Handed to the launches (`metal_score`).
            scales_query: _,
            clamp_kqv: _,
            attn_temperature: _,
            // A token's rotation is folded into `rope_freqs`; the band
            // table is read only by embedding rows, which carry it to the
            // device arms themselves (`BatchRows::metal_positions`).
            mrope: _,
            // Rows at text positions rotate as tokens there do; a
            // non-causal batch is declined by the fused arms and taken by
            // the per-layer one (`BatchRows::non_causal`).
            text_position_embedding_rows: _,
            router_input: _,
            block_sub_norms: _,
            parallel_residual: _,
            learned_positions: _,
            attn_value_scale: _,
            alibi_max_bias: _,
            layer_loops: _,
            skip_stream: _,
            parallel_ssm: _,
            weightless_qk_norm: _,
            rope_theta_swa: _,
            ffn_activation: _,
            best_effort_fields: _,
        } = crate::config::test_dense_fixture();
    }

    /// `limite` keeps every layer's input to mix the later ones from
    /// and caps its logits with a sigmoid; no fused stack does either,
    /// so each alone must keep the model off them (`-ngl` then runs the
    /// host bodies, which match libllama, `tests/limite_graphs.rs`).
    #[cfg(feature = "metal")]
    #[test]
    fn the_cross_layer_mix_and_the_sigmoid_cap_each_keep_a_model_off_the_fused_stacks() {
        use crate::logit_cap::LogitCap;
        let mut config = crate::config::test_dense_fixture();
        assert!(crate::Decoder::metal_can_serve_model(&config, false));
        config.mudd = Some(crate::mudd::MuddTaps {
            n_taps: 1,
            n_ff: 1,
            layers: vec![None; config.n_layers],
        });
        assert!(
            !crate::Decoder::metal_can_serve_model(&config, false),
            "MUDD"
        );
        config.mudd = None;
        config.final_logit_softcap = Some(LogitCap::Sigmoid {
            scale: 10.0,
            shift: 0.0,
            temperature: 1.0,
        });
        assert!(
            !crate::Decoder::metal_can_serve_model(&config, false),
            "sigmoid cap"
        );
        config.final_logit_softcap = Some(LogitCap::Tanh(30.0));
        assert!(
            crate::Decoder::metal_can_serve_model(&config, false),
            "tanh cap"
        );
    }

    /// `domynedge`'s sliding layers run narrower heads than its full
    /// ones (`crate::swa_head_dims`), and every fused stack, the Metal
    /// KV plane and the per-layer device attention hold ONE width, so a
    /// model whose widths vary must stay on the host bodies; a second
    /// pair on a model none of whose layers slides is no variation.
    #[cfg(feature = "metal")]
    #[test]
    fn a_second_head_width_keeps_a_model_off_the_fused_stacks() {
        use crate::swa_head_dims::HeadDims;
        let mut config = crate::config::test_dense_fixture();
        config.head_dims_swa = Some(HeadDims {
            k: config.head_dim / 2,
            v: config.head_dim / 2,
        });
        assert!(
            crate::Decoder::metal_can_serve_model(&config, false),
            "no layer slides, so no layer takes the second pair"
        );
        config.sliding_window = Some(3);
        config.swa_layers = crate::swa_layers::SwaLayers::Period {
            period: std::num::NonZeroUsize::new(2).expect("nonzero"),
            dense_first: false,
        };
        assert!(config.head_dims_vary_by_layer());
        assert!(!crate::Decoder::metal_can_serve_layers(&config, false));
        assert!(!crate::Decoder::metal_can_serve_model(&config, false));
    }

    /// The reason a user reads is the fact that keeps the model off the
    /// stacks, and a model a stack serves has none, the recurrent and the
    /// residual-scaled ones on the hybrid stack included.
    #[cfg(feature = "metal")]
    #[test]
    fn a_model_off_the_stacks_says_why() {
        for (fixture, why) in [
            ("gemma", None),
            ("mistral3", None),
            ("lfm2", None),
            ("granitehybrid", None),
            ("qwen35", None),
            ("granite", Some("each branch has a residual multiplier")),
            ("maincoder", Some("Q and K are normed after the rotation")),
            ("mimo2", Some("K and V heads differ in width")),
            ("dbrx", Some("Q, K and V are clamped")),
        ] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
                .join(format!("tests/fixtures/{fixture}_tiny.gguf"));
            let file = frink_gguf::GgufFile::open(&path).expect("opens");
            let config = ModelConfig::from_gguf(&file).expect("config");
            let decoder = crate::Decoder::from_gguf(&path, config).expect("loads");
            assert_eq!(decoder.decode_attention_refusal(), why, "{fixture}");
        }
    }
}
