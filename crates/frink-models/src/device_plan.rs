//! What a dedicated engine's device run is described with beside its own
//! graph: the launch of a matrix or why there is none, a feed-forward, and
//! a routed layer's experts as the id kernels index them. Qwen4's
//! ([`crate::models::qwen4exp`]) and GLM-5.3-Flash's
//! ([`crate::models::glm5_next`]).

use std::sync::Arc;

use frink_core::weight_matrix::WeightMatrix;
use frink_metal::gdn_prefill::PrefillFfnBlock;
use frink_metal::glu::GluMetal;
use frink_metal::gpu::{f32_mul_mm_sg_launch, ExpertsAt, MetalError, MoePackedQ4, MulMmSgLaunch};
use frink_moe::{ClampForm, ExpertWeights, GluAct, SWIGLU_OAI_ALPHA, SWIGLU_OAI_LIMIT};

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

/// The activation as the device's kernels take it.
pub(crate) fn glu_act(act: GluAct) -> Result<GluMetal, Refused> {
    match act {
        GluAct::Swiglu => Ok(GluMetal::Swiglu),
        GluAct::SwigluClamped {
            limit,
            form: ClampForm::BeforeSilu,
        } => Ok(GluMetal::Clamped(limit)),
        GluAct::SwigluClamped {
            limit,
            form: ClampForm::AfterSilu,
        } => Ok(GluMetal::ClampedAfterSilu(limit)),
        GluAct::Situ { beta, linear_beta } => Ok(GluMetal::Situ { beta, linear_beta }),
        GluAct::SwigluOai => Ok(GluMetal::SwigluOai {
            alpha: SWIGLU_OAI_ALPHA,
            limit: SWIGLU_OAI_LIMIT,
        }),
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
        act: glu_act(act)?,
        routed: None,
    })
}

/// What a routed layer needs beside the engine's own tensors.
pub(crate) struct RoutedPlan {
    /// The experts as planes the id kernels index; `None` of a streamed
    /// layer, whose plane is its store's slab.
    experts: Option<MoePackedQ4Planes>,
    /// `ffn_gate_inp` widened when the file quantizes it: the routing
    /// kernel reads f32 rows. Quantizers leave it f32.
    router: Option<Vec<f32>>,
    /// `exp_probs_b`.
    pub selection_bias: Option<Arc<[f32]>>,
}

impl RoutedPlan {
    pub fn new(m: &MoeWeights) -> Result<Self, Refused> {
        match &m.experts {
            ExpertBacking::Resident(_) => Self::streamed_too(m),
            ExpertBacking::Stored { .. } => {
                Err("the experts are streamed (FRINK_EXPERT_CACHE_BYTES)")
            }
        }
    }

    /// For a run that asks a streamed layer's store what is held
    /// ([`crate::models::deepseek4`]).
    pub fn streamed_too(m: &MoeWeights) -> Result<Self, Refused> {
        let router = &m.router;
        let experts = match &m.experts {
            ExpertBacking::Stored { .. } => None,
            ExpertBacking::Resident(experts) => Some(
                pack_experts(experts)
                    .ok_or("the experts are not one plane of a kind with Metal kernels")?,
            ),
        };
        Ok(Self {
            experts,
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

    /// The planes, `m` the layer this was made from.
    pub fn planes<'a>(&'a self, m: &'a MoeWeights) -> Result<MoePackedQ4<'a>, Refused> {
        match &self.experts {
            Some(planes) => Ok(planes.view()),
            None => m.slab_plane().ok_or(
                "the streamed experts have no slot in memory the GPU shares: the cache holds \
                 less than one, or their kind has no Metal kernel",
            ),
        }
    }

    /// Where the router's experts are in [`Self::planes`].
    pub fn experts_at(&self, m: &MoeWeights) -> ExpertsAt<'static> {
        match self.experts {
            Some(_) => ExpertsAt::Index,
            None => ExpertsAt::Held {
                experts: m.n_experts(),
            },
        }
    }

    /// `ffn_gate_inp`, `m` the layer this was made from.
    pub fn router<'a>(&'a self, m: &'a MoeWeights) -> Result<MulMmSgLaunch<'a>, Refused> {
        match &self.router {
            Some(widened) => f32_mul_mm_sg_launch(widened, m.router.rows(), m.router.cols(), false),
            None => gemm(&m.router),
        }
        .ok_or("ffn_gate_inp has no f32 rows")
    }
}
