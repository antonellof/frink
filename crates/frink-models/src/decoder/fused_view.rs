//! What a fused GPU launch may take from one layer, decided ONCE for
//! every backend that has such launches.
//!
//! Metal has had fused dense stacks since the beginning and CUDA gained
//! its resident prefill layer on 2026-09-17 (#259). The decisions about
//! which layers they may serve -- which `AttnWeights` fields a fused
//! attention kernel can apply, which model-wide facts fence a model off
//! every fused launch, what a dense layer must not carry -- are the same
//! questions for both, so they are answered here and each backend maps
//! the answer onto its own launch types. Two copies of the exhaustive
//! destructure would be the drift this file exists to stop: a field
//! added to `AttnWeights` fails to compile here until it is named, and
//! then it is named for both backends at once.

use super::{AttnWeights, Decoder, LayerWeights, MoeWeights};

/// The optional per-layer attention ops every fused launch applies
/// between the QKV projections and RoPE, backend-neutral. Metal wraps
/// it as `frink_metal::attn::AttnExtras`, CUDA as
/// `frink_cuda::prefill::AttnExtrasCuda`.
#[derive(Clone, Copy)]
pub(crate) struct FusedAttnExtras<'a> {
    pub q_bias: Option<&'a std::sync::Arc<[f32]>>,
    pub k_bias: Option<&'a std::sync::Arc<[f32]>>,
    pub v_bias: Option<&'a std::sync::Arc<[f32]>>,
    pub q_norm: Option<&'a std::sync::Arc<[f32]>>,
    pub k_norm: Option<&'a std::sync::Arc<[f32]>>,
    /// Only under caps that apply them ([`FusedAttnCaps`]); `None`
    /// otherwise, because a layer carrying one was refused. Read by the
    /// CUDA stack and the Metal stacks.
    #[cfg_attr(
        not(any(any(feature = "cuda", feature = "rocm"), feature = "metal")),
        allow(dead_code)
    )]
    pub sinks: Option<&'a std::sync::Arc<[f32]>>,
    #[cfg_attr(
        not(any(any(feature = "cuda", feature = "rocm"), feature = "metal")),
        allow(dead_code)
    )]
    pub o_bias: Option<&'a std::sync::Arc<[f32]>>,
}

/// What a backend's fused attention applies beyond the extras every
/// backend takes: gpt-oss's attention sinks (one logit per head in the
/// softmax, with no value) and a bias on `wo`. CUDA's resident stack
/// applies both, and so do Metal's fused stacks (the dense and MoE
/// decode stacks and the prefill stack, #627). Metal's per-layer
/// launches apply neither, so a layer carrying either takes the host
/// body whenever no stack serves it.
#[derive(Clone, Copy)]
pub(crate) struct FusedAttnCaps {
    pub sinks: bool,
    pub o_bias: bool,
    /// Qwen3.5's double-width `wq` with the output gate interleaved
    /// per head (`qwen35.cpp:191-199,229-230`): only the Metal prefill
    /// run splits it and gates the attention before `wo`.
    pub q_gate: bool,
    /// `{arch}.attention.scale` (Granite's `kq_scale`,
    /// `granite-hybrid.cpp:223-224`), an operand of the score. Only
    /// the launches that run Granite-4.0-H, the hybrid decode stack and
    /// the Metal prefill run, are handed it.
    pub attention_scale: bool,
    /// Values mixed from layer 0's (`crate::value_anchor`): the same two
    /// launches, which carry layer 0's from layer to layer. Whoever is
    /// handed the extras under this cap hands the launch the layer's part.
    pub value_anchor: bool,
}

impl FusedAttnCaps {
    /// Metal's per-layer launches (`launch_decode_attn_block` and the
    /// other one-layer launches).
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(crate) const METAL: Self = Self {
        sinks: false,
        o_bias: false,
        q_gate: false,
        attention_scale: false,
        value_anchor: false,
    };
    /// Metal's fused stacks.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(crate) const METAL_STACK: Self = Self {
        sinks: true,
        o_bias: true,
        q_gate: false,
        attention_scale: false,
        value_anchor: false,
    };
    #[cfg_attr(not(any(feature = "cuda", feature = "rocm")), allow(dead_code))]
    pub(crate) const CUDA: Self = Self {
        sinks: true,
        o_bias: true,
        q_gate: false,
        attention_scale: false,
        value_anchor: false,
    };
    /// The Metal prefill run's attention layers
    /// (`frink_metal::gdn_prefill_attn`): the interleaved Q gate and the
    /// sinks, not `wo`'s bias.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(crate) const METAL_PREFILL_RUN: Self = Self {
        sinks: true,
        o_bias: false,
        q_gate: true,
        attention_scale: true,
        value_anchor: true,
    };
    /// The recurrent decode stack (`decoder::metal_hybrid`): the fused
    /// stacks' caps and the attention scale.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(crate) const METAL_HYBRID_STACK: Self = Self {
        attention_scale: true,
        value_anchor: true,
        ..Self::METAL_STACK
    };
    /// The Vulkan decode stack (`vulkan_stack`): the interleaved Q gate
    /// (#720) and `wo`'s bias, with sinks left to the host.
    #[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
    pub(crate) const VULKAN: Self = Self {
        sinks: false,
        o_bias: true,
        q_gate: true,
        attention_scale: false,
        value_anchor: false,
    };
}

impl Decoder {
    /// What the fused attention launches can take from one layer's
    /// attention weights, or `None` when the layer carries something
    /// none of them applies.
    ///
    /// An EXHAUSTIVE destructure with no `..`, on purpose: every field
    /// of [`AttnWeights`] is named here and either handed out in
    /// [`FusedAttnExtras`], consumed by the launch some other way (the
    /// four projections, the pre-norm, the post-norms), or the reason
    /// for the `None`. A field added to `AttnWeights` therefore fails
    /// to compile until this function says which of the three it is.
    /// The output gate is one no launch serves, and the attention sinks
    /// and `wo`'s bias are served only where `caps` says so: all three
    /// sit between the softmax and the residual, which the kernels fuse
    /// with no host round-trip, so a launch that ignored one would
    /// answer differently from the host bodies for the same weights --
    /// the fifth and sixth things found written into the Metal stacks
    /// unconditionally, after the final norm, the rotation, the
    /// residual scale and the activation.
    pub(crate) fn fused_attn_extras<'a>(
        layer: &'a LayerWeights,
        caps: FusedAttnCaps,
    ) -> Option<FusedAttnExtras<'a>> {
        Self::attn_extras(&layer.attn, caps, false)
    }

    /// [`Self::fused_attn_extras`] for a launch that runs the layer's
    /// parallel block itself (`decoder::metal_hybrid`), so the
    /// block is not a reason to refuse the attention beside it.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(crate) fn fused_attn_extras_beside_ssm<'a>(
        layer: &'a LayerWeights,
        caps: FusedAttnCaps,
    ) -> Option<FusedAttnExtras<'a>> {
        Self::attn_extras(&layer.attn, caps, true)
    }

    /// [`Self::fused_attn_extras`] over the attention weights alone.
    fn attn_extras(
        attn: &AttnWeights,
        caps: FusedAttnCaps,
        ssm_beside: bool,
    ) -> Option<FusedAttnExtras<'_>> {
        let AttnWeights {
            q_proj: _,
            k_proj: _,
            v_proj: _,
            o_proj: _,
            norm_weight: _,
            q_norm,
            k_norm,
            q_bias,
            k_bias,
            v_bias,
            post_attn_norm: _,
            post_ffn_norm: _,
            output_gate,
            sinks,
            attn_sub_norm,
            o_bias,
            shortconv,
            ssm,
            // Only beside `ssm`, which is refused below.
            local_mix: _,
            q_gate_interleaved,
            value_experts,
            value_residual,
            value_anchor,
            value_embd_gate,
            xsa,
            mudd,
        } = attn;
        // No fused attention kernel gates, routes V, norms between the V
        // sum and `wo`, or runs a convolution or a state
        // space in its place, and only the backends whose caps say so apply
        // sinks or a bias on `wo`; a layer with any other runs on the
        // host.
        if output_gate.is_some()
            // Its `v_proj` is empty: V is the value experts' (`crate::value_experts`).
            || value_experts.is_some()
            // V reads the embedding rows too (`crate::value_residual`).
            || value_residual.is_some()
            // V reads layer 0's (`crate::value_anchor`).
            || (value_anchor.is_some() && !caps.value_anchor)
            // V adds a gated row of the value embedding, the output loses
            // its projection on its own V, and the input is mixed from
            // earlier layers' (`crate::value_embd`, `crate::xsa`,
            // `crate::mudd`; `limite.cpp:117-157,166-204`).
            || value_embd_gate.is_some()
            || xsa.is_some()
            || mudd.is_some()
            || (sinks.is_some() && !caps.sinks)
            || attn_sub_norm.is_some()
            || (o_bias.is_some() && !caps.o_bias)
            || shortconv.is_some()
            || (ssm.is_some() && !ssm_beside)
            || (*q_gate_interleaved && !caps.q_gate)
        {
            return None;
        }
        Some(FusedAttnExtras {
            q_bias: q_bias.as_ref(),
            k_bias: k_bias.as_ref(),
            v_bias: v_bias.as_ref(),
            q_norm: q_norm.as_ref(),
            k_norm: k_norm.as_ref(),
            sinks: sinks.as_ref(),
            o_bias: o_bias.as_ref(),
        })
    }

    /// The backend-neutral half of "may a fused attention launch take
    /// this layer": the model-wide fence, the gpt-oss family, the
    /// `AttnWeights` fields, the RoPE layout and width, the QK-norm
    /// shape and order, `attention_scale`, the head width. Each backend
    /// adds the one question only it can answer -- whether its GEMM
    /// serves every projection -- on top of this. The Vulkan stack asks
    /// [`Self::fused_attn_layer_ok`] under its own fence.
    #[cfg(any(feature = "metal", any(feature = "cuda", feature = "rocm")))]
    pub(crate) fn layer_supports_fused_attn(
        &self,
        layer: &LayerWeights,
        caps: FusedAttnCaps,
    ) -> bool {
        Self::metal_can_serve_model(&self.config, self.lora_attached())
            && self.fused_attn_layer_ok(layer, caps)
    }

    /// [`Self::layer_supports_fused_attn`] past the model-wide fence:
    /// what this layer's attention carries. Asked on its own by a
    /// launch that serves per-layer shapes (the Metal prefill run), on
    /// top of [`Self::metal_can_serve_layers`].
    pub(crate) fn fused_attn_layer_ok(&self, layer: &LayerWeights, caps: FusedAttnCaps) -> bool {
        self.fused_attn_layer_ok_with(layer, caps, false)
    }

    /// [`Self::fused_attn_layer_ok`] for the launch that runs a parallel
    /// Mamba-2 block beside the attention (`decoder::metal_hybrid`).
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    pub(crate) fn fused_attn_layer_ok_beside_ssm(
        &self,
        layer: &LayerWeights,
        caps: FusedAttnCaps,
    ) -> bool {
        self.fused_attn_layer_ok_with(layer, caps, true)
    }

    fn fused_attn_layer_ok_with(
        &self,
        layer: &LayerWeights,
        caps: FusedAttnCaps,
        ssm_beside: bool,
    ) -> bool {
        self.fused_attn_layer_refusal(layer, caps, ssm_beside)
            .is_none()
    }

    /// What of this layer's attention a launch with `caps` does not run,
    /// in the words a user reads (`Decoder::placement_notice`), or `None`
    /// when it runs all of it.
    pub(super) fn fused_attn_layer_refusal(
        &self,
        layer: &LayerWeights,
        caps: FusedAttnCaps,
        ssm_beside: bool,
    ) -> Option<&'static str> {
        use crate::config::RopeLayout;
        // gpt-oss: a backend without the sinks and `wo`'s bias would
        // compute a *different* attention than the CPU path for the same
        // weights, so the family stays off it (Metal's per-layer
        // launches) rather than letting the two disagree. The tensors are refused one line down too;
        // the name is the fence for whatever else the family carries.
        // Its FFN (the biased router, expert biases, the clamped SwiGLU)
        // is the FFN eligibility's question, not this one. See
        // `Decoder::gpt_oss`.
        if self.gpt_oss.is_some() && !(caps.sinks && caps.o_bias) {
            return Some("the attention sinks of gpt-oss");
        }
        if Self::attn_extras(&layer.attn, caps, ssm_beside).is_none() {
            return Some("the attention has a gate, a norm or a mixer the kernels lack");
        }
        if !matches!(self.config.rope_layout, RopeLayout::Norm | RopeLayout::Neox) {
            return Some("positions are not rotated the way the kernels rotate");
        }
        // QKV bias (Qwen2) and QK-norm -- per-head (Qwen3/Gemma-3) or
        // whole-vector (OLMoE) -- run on the device through the extras.
        // NOT the per-head norm with a DISTINCT row per head (PLaMo-2):
        // its weight is exactly as long as a whole-vector one, and every
        // fused kernel would read it as one norm over the projection.
        if self.config.qk_norm_style == crate::capability::QkNormStyle::PerHeadDistinct {
            return Some("each head has its own Q and K norm");
        }
        let q_len = self.config.n_heads * self.config.head_dim;
        let k_len = self.config.n_kv_heads * self.config.head_dim;
        let qk_norm_ok = |w: Option<&std::sync::Arc<[f32]>>, vec_len: usize| -> bool {
            match w {
                None => true,
                Some(w) if w.len() == self.config.head_dim => true,
                Some(w) if w.len() == vec_len => true,
                _ => false,
            }
        };
        if !qk_norm_ok(layer.attn.q_norm.as_ref(), q_len)
            || !qk_norm_ok(layer.attn.k_norm.as_ref(), k_len)
        {
            return Some("the Q and K norms have another width");
        }
        // NOT the QK-norm ORDER. The extras hand the norm weights to
        // kernels that apply them before their own RoPE, so a
        // `maincoder` / `hunyuan-moe` layer would be normed on the wrong
        // side of the rotation by every fused launch while the host
        // bodies got it right -- the same weights answering differently
        // depending on which backend served the token. Same fence, same
        // reason, as `attention_scale` below.
        if self.qk_norm_after_rope {
            return Some("Q and K are normed after the rotation");
        }
        // Softcaps: final logit softcap is applied on the host after
        // lm_head. Attention softcap runs inside every fused attention
        // kernel (decode + prefill, both backends).
        //
        // NOT attention_scale unless `caps` says the launch applies it,
        // and this is a refusal rather than a comment. The extras have no
        // field for it and only the hybrid decode stack and the Metal
        // prefill run scale Q, so on any other launch a checkpoint
        // carrying one would be scaled by the host bodies and not by the
        // fused launch -- the same weights answering at two different
        // temperatures depending on which backend served the token.
        //
        // LIVE, not latent: `capability::attention_scale_override` sets
        // it for Gemma-2-27B and Gemma-3-27B, so those two checkpoints
        // take the host path here and are scaled exactly once.
        if self.config.attention_scale.is_some() && !caps.attention_scale {
            return Some("the attention scores have their own scale");
        }
        if self.config.head_dim > 256 {
            return Some("the heads are wider than 256");
        }
        // Partial rotary (`n_rot < head_dim`) and LongRoPE's `mscale`
        // ride the RoPE kernels as their `rot_dim` / `mscale` inputs, so
        // Phi-3/Phi-4 are admitted here. `n_rot` must still be even --
        // ggml's `ggml_rope_impl` asserts it, and an odd width would
        // leave one channel's pairing undefined rather than merely
        // unrotated.
        self.config
            .rope_dim
            .is_some_and(|rot| rot == 0 || rot % 2 != 0 || rot > self.config.head_dim)
            .then_some("the rotary width is not one the kernels take")
    }

    /// A dense layer a fused prefill stack may take, on either backend:
    /// one expert and no shared experts, nothing added at any FFN site
    /// (`crate::proj_bias`), on a model the fence admits.
    #[cfg(any(feature = "metal", any(feature = "cuda", feature = "rocm")))]
    pub(crate) fn fused_prefill_dense_layer_eligible(
        layer: &LayerWeights,
        config: &crate::config::ModelConfig,
        lora_attached: bool,
    ) -> bool {
        Self::dense_ffn_layer_ok(layer) && Self::metal_can_serve_model(config, lora_attached)
    }

    /// The layer's half of [`Self::fused_prefill_dense_layer_eligible`],
    /// for a stack that fences the model itself (the Vulkan stack, which
    /// serves per-layer shapes): one expert and no shared experts,
    /// nothing added at any FFN site.
    pub(crate) fn dense_ffn_layer_ok(layer: &LayerWeights) -> bool {
        Self::is_dense_layer(layer) && !Self::ffn_needs_host(&layer.moe)
    }

    /// Whether the FFN has a part that no fused prefill stack runs, dense or
    /// routed: a stack that does not ask answers without it.
    ///
    /// No `..`, as in [`Self::attn_extras`]: a field added to
    /// [`MoeWeights`] does not compile until it is answered for here.
    pub(crate) fn ffn_needs_host(moe: &MoeWeights) -> bool {
        let MoeWeights {
            router: _,
            experts: _,
            // Each stack says whether it runs them, and the gate is theirs.
            shared_experts: _,
            shared_expert_gate: _,
            // `NormOp::rms_weights` is how a stack takes it.
            norm_weight: _,
            // Who chooses the experts asks (`Self::weighs_by_plain_softmax`).
            exp_probs_bias: _,
            ffn_sub_norm,
            dense_bias,
            exps_norm,
            latent,
            expert_norms,
            chunk,
            parallel_sum_scale,
            parallel,
            activation_counts: _,
            #[cfg(feature = "metal")]
                packed_q4: _,
        } = moe;
        ffn_sub_norm.is_some()
            || dense_bias.is_some()
            || exps_norm.is_some()
            || latent.is_some()
            || expert_norms.is_some()
            || chunk.is_some()
            || parallel_sum_scale.is_some()
            || parallel.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::norm::NormOp;
    use frink_core::{Tensor, WeightMatrix};

    fn attn(sinks: bool, o_bias: bool) -> AttnWeights {
        let m = |r: usize, c: usize| WeightMatrix::F32(Tensor::new(vec![0.0; r * c], vec![r, c]));
        AttnWeights {
            q_proj: m(8, 8),
            k_proj: m(8, 8),
            v_proj: m(8, 8),
            o_proj: m(8, 8),
            norm_weight: NormOp::None,
            q_norm: None,
            k_norm: None,
            q_bias: None,
            k_bias: None,
            v_bias: None,
            post_attn_norm: None,
            post_ffn_norm: None,
            output_gate: None,
            sinks: sinks.then(|| vec![0.5; 2].into()),
            attn_sub_norm: None,
            o_bias: o_bias.then(|| vec![0.25; 8].into()),
            shortconv: None,
            ssm: None,
            local_mix: None,
            q_gate_interleaved: false,
            value_experts: None,
            value_residual: None,
            value_anchor: None,
            value_embd_gate: None,
            xsa: None,
            mudd: None,
        }
    }

    /// gpt-oss's sinks and `wo` bias reach a backend whose caps apply
    /// them (CUDA, Metal's stacks), and refuse the layer on one whose
    /// caps do not (Metal's per-layer launches), each of the two on its
    /// own.
    #[test]
    fn sinks_and_the_o_bias_reach_only_a_backend_that_applies_them() {
        let gpt_oss = attn(true, true);
        assert!(Decoder::attn_extras(&gpt_oss, FusedAttnCaps::METAL, false).is_none());
        for caps in [FusedAttnCaps::CUDA, FusedAttnCaps::METAL_STACK] {
            let both = Decoder::attn_extras(&gpt_oss, caps, false).expect("these caps apply both");
            assert_eq!(both.sinks.map(|w| &w[..]), Some(&[0.5f32; 2][..]));
            assert_eq!(both.o_bias.map(|w| &w[..]), Some(&[0.25f32; 8][..]));
        }
        for (sinks, o_bias) in [(true, false), (false, true)] {
            let one = attn(sinks, o_bias);
            assert!(Decoder::attn_extras(&one, FusedAttnCaps::METAL, false).is_none());
            assert!(Decoder::attn_extras(&one, FusedAttnCaps::CUDA, false).is_some());
            assert!(Decoder::attn_extras(&one, FusedAttnCaps::METAL_STACK, false).is_some());
        }
        let plain = attn(false, false);
        let extras = Decoder::attn_extras(&plain, FusedAttnCaps::METAL, false).unwrap();
        assert!(extras.sinks.is_none() && extras.o_bias.is_none());
    }
}
