//! Models a device launch takes whole or not at all, and what both of the
//! recurrent models' launches are told of a layer beside its weights.
//!
//! Quark's layers mix layer 0's values into their own
//! (`crate::value_anchor`), and on the device those live as long as the launch
//! and nowhere else. A launch that stopped before the last layer would leave
//! the host a layer whose values it never had, so the prefill run
//! (`decoder::gdn_prefill`) plans every layer and the output head before it
//! submits anything, and leaves the whole batch to the host if one of them is
//! not the device's. The decode stack (`decoder::metal_hybrid`) plans every
//! model that way.
//!
//! Only such a run is given a window, sinks, norms on the branches or an
//! activation other than SwiGLU. Its kernels would serve any other model's,
//! but none of those has an answer of libllama's Metal to hold it to.

use frink_core::WeightMatrix;
use frink_metal::glu::GluMetal;
use frink_metal::gpu::MulMmSgLaunch;
use frink_metal::residual::{AddScales, ResidualScales};
use frink_moe::GluAct;

use super::Decoder;
use crate::residual_form::Sublayer;
use crate::value_anchor::ValueAnchor;

/// The activation as the recurrent models' launches take it, or `None` for
/// one they have no kernel for.
pub(super) fn run_act(act: GluAct) -> Option<GluMetal> {
    match act {
        GluAct::RegluSqr => Some(GluMetal::RegluSqr),
        other => other.fused_kernel_gelu_flag().map(GluMetal::gelu_or_silu),
    }
}

/// How a prefill run makes its GEMMs: of any matrix for a model that runs
/// whole, whose f32 and f16 files were checked. The others' attention and FFN
/// take the quantized ones, and leave a layer with f32 rows to the host.
pub(crate) fn run_gemm(whole: bool) -> fn(&WeightMatrix) -> Option<MulMmSgLaunch<'_>> {
    match whole {
        true => crate::metal_launch::gemm,
        false => WeightMatrix::mul_mm_sg_launch,
    }
}

impl Decoder {
    /// Whether a launch has to take every layer of this model.
    pub(super) fn runs_whole(&self) -> bool {
        let first = self.layers.first();
        first.is_some_and(|l| matches!(l.attn.value_anchor, Some(ValueAnchor::Source)))
    }

    /// The batches a prefill run takes: for a model that runs whole every
    /// one of more than a row, with the product kernels ggml-metal has for so
    /// few (`frink_metal::few_row`). For the others, below its device
    /// crossover the host body is the faster one: the chunked recurrence's
    /// for a gated delta-net model (the floor `delta_chunk_rows` sends rows
    /// to the device at, below which the host steps them one at a time), and
    /// the device scan's for the Mamba and conv models.
    pub(super) fn prefill_rows_take_device(&self, rows: usize) -> bool {
        let enough = if self.runs_whole() {
            frink_metal::few_row::takes_batch(rows)
        } else if self.has_gdn_layers() {
            rows >= frink_core::gdn_chunk::DEVICE_ROWS
        } else {
            rows >= frink_core::mamba2::DEVICE_SCAN_MIN_ROWS
        };
        enough && frink_core::weight_matrix::metal_dense_enabled()
    }

    /// The factors of layer `l`'s two residual adds, as
    /// [`crate::ModelConfig::residual_add`] gives them to the host.
    pub(super) fn metal_residual(&self, l: usize) -> ResidualScales {
        let of = |site| {
            let add = self.config.residual_add(l, site, None);
            AddScales {
                stream: add.stream_scale,
                branch: add.branch_scale,
            }
        };
        ResidualScales {
            attn: of(Sublayer::Attention),
            ffn: of(Sublayer::Ffn),
        }
    }
}
