//! What a dedicated engine's device run is described with beside its own
//! graph: the launch of a matrix or why there is none, a feed-forward, and
//! a routed layer's experts as the id kernels index them. Qwen4's
//! ([`crate::models::qwen4exp`]) and GLM-5.3-Flash's
//! ([`crate::models::glm5_next`]).

use std::sync::Arc;

use frink_core::weight_matrix::WeightMatrix;
use frink_metal::gdn_prefill::PrefillFfnBlock;
use frink_metal::gpu::{MetalError, MulMmSgLaunch};
use frink_moe::{ClampForm, ExpertWeights, GluAct};

use crate::decoder::{ExpertBacking, MoePackedQ4Planes, MoeWeights};
use crate::loader::pack_experts;
use crate::metal_launch::gemm;

/// Why the device cannot run a file.
pub(crate) type Refused = &'static str;

/// `m`'s launch, its bytes and its scale together, or `what`.
pub(crate) fn launch<'a>(m: &'a WeightMatrix, what: Refused) -> Result<MulMmSgLaunch<'a>, Refused> {
    gemm(m).ok_or(what)
}

pub(crate) fn unsupported(e: MetalError) -> Refused {
    match e {
        MetalError::Unsupported(why) => why,
        _ => "no Metal device",
    }
}

/// The limit of a SwiGLU as the device's kernels take it.
pub(crate) fn swiglu_clamp(act: GluAct) -> Result<Option<f32>, Refused> {
    match act {
        GluAct::Swiglu => Ok(None),
        GluAct::SwigluClamped {
            limit,
            form: ClampForm::BeforeSilu,
        } => Ok(Some(limit)),
        _ => Err("the feed-forward's activation has no Metal kernel"),
    }
}

/// A gated linear unit, no routed experts beside it.
pub(crate) fn glu<'a>(w: &'a ExpertWeights, act: GluAct) -> Result<PrefillFfnBlock<'a>, Refused> {
    let what = "the feed-forward's weights have no Metal kernel";
    Ok(PrefillFfnBlock {
        gate: launch(&w.gate, what)?,
        up: launch(&w.up, what)?,
        down: launch(&w.down, what)?,
        fold_x: None,
        fold_act: None,
        clamp: swiglu_clamp(act)?,
        routed: None,
    })
}

/// What a routed layer needs beside the engine's own tensors.
pub(crate) struct RoutedPlan {
    /// The experts as planes the id kernels index.
    pub experts: MoePackedQ4Planes,
    /// `ffn_gate_inp` widened when the file quantizes it: the routing
    /// kernel reads f32 rows. Quantizers leave it f32.
    router: Option<Vec<f32>>,
    /// `exp_probs_b`.
    pub selection_bias: Option<Arc<[f32]>>,
}

impl RoutedPlan {
    pub fn new(m: &MoeWeights) -> Result<Self, Refused> {
        let ExpertBacking::Resident(experts) = &m.experts else {
            return Err("the experts are streamed (FRINK_EXPERT_CACHE_BYTES)");
        };
        let router = &m.router;
        Ok(Self {
            experts: pack_experts(experts)
                .ok_or("the experts are not one plane of a kind with Metal kernels")?,
            router: match router.f32_rows() {
                Some(_) => None,
                None => Some(
                    (0..router.rows())
                        .flat_map(|r| router.dequant_row(r))
                        .collect(),
                ),
            },
            selection_bias: m.exp_probs_bias.as_deref().map(Arc::from),
        })
    }

    /// `ffn_gate_inp`'s rows, `m` the layer this was made from.
    pub fn router<'a>(&'a self, m: &'a MoeWeights) -> Result<&'a [f32], Refused> {
        match (&self.router, m.router.f32_rows()) {
            (Some(widened), _) => Ok(widened),
            (None, Some(t)) => Ok(&t.data),
            (None, None) => Err("ffn_gate_inp has no f32 rows"),
        }
    }
}
