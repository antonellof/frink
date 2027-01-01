//! A layer as [`launch_prefill_dense_stack`] takes it, and its weights on
//! the device.

use super::*;

/// Per-layer `mul_mm_sg` launches for [`launch_prefill_dense_layer`] /
/// [`launch_prefill_dense_stack`].
pub struct PrefillDenseLayerMetal<'a> {
    pub attn_norm_w: &'a Arc<[f32]>,
    pub ffn_norm_w: &'a Arc<[f32]>,
    pub q: MulMmSgLaunch<'a>,
    /// This layer's own K/V projections and cache slot, or the slot of
    /// an earlier layer it attends over; see [`LayerKv`].
    pub kv: LayerKv<MulMmSgLaunch<'a>>,
    pub o: MulMmSgLaunch<'a>,
    /// Dense SwiGLU/GeGLU FFN, or a routed-expert MoE FFN. The attention
    /// half of the layer is identical either way.
    pub ffn: PrefillFfnMetal<'a>,
    pub post_attn_norm: Option<&'a Arc<[f32]>>,
    pub post_ffn_norm: Option<&'a Arc<[f32]>>,
    /// QKV bias / QK-norm (Qwen2.5, Qwen3, Gemma-3). Applied after GEMM,
    /// before RoPE — same order as the CPU / decode paths.
    pub extras: AttnExtras<'a>,
    /// This layer's RoPE base AND divisors, or `None` where this layer
    /// does not rotate at all; see [`LayerRope`].
    pub rope: Option<LayerRope<'a>>,
    /// Layer index for [`PrefillCbCache`] keying only.
    pub layer_idx: u32,
    /// Sliding-window size for this layer (`None` = full causal), applied
    /// per query inside the attention kernel ([`AttnMask`]): query at
    /// position `p` reads keys `(p - window, p]`, llama.cpp's
    /// `LLAMA_SWA_TYPE_STANDARD`. A chunked window is not this; see
    /// [`DenseLayerMetal::window`].
    pub window: Option<usize>,
    /// Gemma-4's per-layer embedding gate; see
    /// [`DenseLayerMetal::per_layer`].
    pub per_layer: Option<PerLayerGateMetal<'a, MulMmSgLaunch<'a>>>,
    /// Gemma-4's `layer_output_scale`.
    pub out_scale: Option<f32>,
    /// Gemma 3n's streams; see [`DenseLayerMetal::streams`].
    pub streams: Option<LayerAltupMetal<'a, MulMmSgLaunch<'a>>>,
}

/// FFN half of a fused-prefill-stack layer.
// One a layer, on the launch's stack and gone with it.
#[allow(clippy::large_enum_variant)]
pub enum PrefillFfnMetal<'a> {
    Dense {
        gate: MulMmSgLaunch<'a>,
        up: MulMmSgLaunch<'a>,
        down: MulMmSgLaunch<'a>,
    },
    /// Routed experts through the id kernels with the router and top-k run
    /// on the GPU, so the layer still adds no command buffer of its own.
    Moe(crate::gpu::PrefillMoeMetal<'a>),
}

impl<'a> PrefillFfnMetal<'a> {
    /// Intermediate FFN width (dense rows, or one expert's rows).
    pub(super) fn ffn_rows(&self) -> usize {
        match self {
            Self::Dense { gate, .. } => gate.rows,
            Self::Moe(moe) => moe.packed.ffn_rows,
        }
    }

    pub(super) fn hidden_out_rows(&self) -> usize {
        match self {
            Self::Dense { down, .. } => down.rows,
            Self::Moe(moe) => moe.packed.hidden_rows,
        }
    }

    pub(super) fn dense(
        &self,
    ) -> Option<(&MulMmSgLaunch<'a>, &MulMmSgLaunch<'a>, &MulMmSgLaunch<'a>)> {
        match self {
            Self::Dense { gate, up, down } => Some((gate, up, down)),
            Self::Moe(_) => None,
        }
    }
}

pub(super) struct PrefillDenseLayerResident {
    pub(super) attn_nw: std::sync::Arc<ResidentF32Buffer>,
    pub(super) ffn_nw: std::sync::Arc<ResidentF32Buffer>,
    pub(super) q_w: std::sync::Arc<ResidentWeightBuffer>,
    /// `None` on a layer that reads another layer's KV.
    pub(super) kv_w: Option<(
        std::sync::Arc<ResidentWeightBuffer>,
        std::sync::Arc<ResidentWeightBuffer>,
    )>,
    pub(super) o_w: std::sync::Arc<ResidentWeightBuffer>,
    pub(super) ffn_w: PrefillFfnResident,
    pub(super) post_attn_w: Option<std::sync::Arc<ResidentF32Buffer>>,
    pub(super) post_ffn_w: Option<std::sync::Arc<ResidentF32Buffer>>,
    pub(super) extras: AttnExtrasResident,
}

pub(super) enum PrefillFfnResident {
    Dense {
        gate_w: std::sync::Arc<ResidentWeightBuffer>,
        up_w: std::sync::Arc<ResidentWeightBuffer>,
        down_w: std::sync::Arc<ResidentWeightBuffer>,
    },
    Moe {
        packed: crate::gpu::MoePackedResident,
        router_w: std::sync::Arc<ResidentWeightBuffer>,
        oai: Option<crate::moe_oai::MoeOaiResident>,
    },
}

pub(super) fn resident_prefill_dense_layer(
    device: &Retained<ProtocolObject<dyn MTLDevice>>,
    layer: &PrefillDenseLayerMetal<'_>,
    hidden_dim: usize,
) -> Result<PrefillDenseLayerResident, MetalError> {
    let post_attn_w = if let Some(post) = layer.post_attn_norm {
        assert_eq!(post.len(), hidden_dim);
        Some(resident_f32_shared(device, post)?)
    } else {
        None
    };
    let post_ffn_w = if let Some(post) = layer.post_ffn_norm {
        assert_eq!(post.len(), hidden_dim);
        Some(resident_f32_shared(device, post)?)
    } else {
        None
    };
    let ffn_w = match &layer.ffn {
        PrefillFfnMetal::Dense { gate, up, down } => PrefillFfnResident::Dense {
            gate_w: resident_weight_buffer(device, gate.weights)?,
            up_w: resident_weight_buffer(device, up.weights)?,
            down_w: resident_weight_buffer(device, down.weights)?,
        },
        PrefillFfnMetal::Moe(moe) => PrefillFfnResident::Moe {
            packed: crate::gpu::moe_packed_resident(device, &moe.packed)?,
            router_w: crate::gpu::resident_weight_buffer(device, moe.router.weights)?,
            oai: moe
                .oai
                .as_ref()
                .map(|o| {
                    o.check(
                        moe.packed.n_experts,
                        moe.packed.ffn_rows,
                        moe.packed.hidden_rows,
                    );
                    crate::moe_oai::MoeOaiResident::new(device, o)
                })
                .transpose()?,
        },
    };
    Ok(PrefillDenseLayerResident {
        attn_nw: resident_f32_shared(device, layer.attn_norm_w)?,
        ffn_nw: resident_f32_shared(device, layer.ffn_norm_w)?,
        q_w: resident_weight_buffer(device, layer.q.weights)?,
        kv_w: match layer.kv.own() {
            Some((k, v)) => Some((
                resident_weight_buffer(device, k.weights)?,
                resident_weight_buffer(device, v.weights)?,
            )),
            None => None,
        },
        o_w: resident_weight_buffer(device, layer.o.weights)?,
        ffn_w,
        post_attn_w,
        post_ffn_w,
        extras: resident_attn_extras(device, &layer.extras)?,
    })
}
