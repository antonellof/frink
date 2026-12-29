//! The three `nextn` tensors an MTP block has beyond a decoder layer
//! (`crate::mtp`).

use frink_core::weight_matrix::WeightMatrix;
use frink_gguf::ShardedGguf;

use super::tensors::{load_f32_vec, load_weight_matrix};
use super::LoadError;
use crate::config::ModelConfig;
use crate::norm::NormOp;

/// What turns a token's embedding and the row before it into the block's
/// input.
pub(crate) struct MtpInput {
    /// `[embedding | hidden]` to one row (`eh_proj`).
    pub(crate) proj: WeightMatrix,
    pub(crate) embd_norm: NormOp,
    pub(crate) hidden_norm: NormOp,
}

impl MtpInput {
    pub(crate) fn load(
        file: &ShardedGguf,
        block: usize,
        config: &ModelConfig,
    ) -> Result<Self, LoadError> {
        let name = |part: &str| format!("blk.{block}.nextn.{part}");
        // The norms are of the function the family's others are.
        let norm = |part: &str| {
            config
                .norm_function
                .resolve(|p| load_f32_vec(file, &format!("{}.{}", name(part), p.suffix())))
        };
        let proj = load_weight_matrix(file, &name("eh_proj.weight"))?;
        let (rows, cols) = (proj.rows(), proj.cols());
        if (rows, cols) != (config.hidden_dim, 2 * config.hidden_dim) {
            return Err(LoadError::UnsupportedFeature(
                name("eh_proj.weight"),
                format!(
                    "{rows} rows of {cols} for a model {} wide",
                    config.hidden_dim
                ),
            ));
        }
        Ok(MtpInput {
            proj,
            embd_norm: norm("enorm")?,
            hidden_norm: norm("hnorm")?,
        })
    }
}
