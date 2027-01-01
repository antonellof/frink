//! A recurrent block run BESIDE a layer's attention, on the same normed
//! rows, and how the two outputs become one branch.
//!
//! ```text
//!   // src/models/falcon-h1.cpp:156-160, every layer
//!   cur = attn_out + ssm_out                           // Mamba-2
//!   // src/models/quark.cpp:207-213, the sliding layers
//!   y   = y_conv + (y_attn - y_conv) * local_mix       // short convolution
//! ```
//!
//! Such a layer is `AttnShape::Gqa` with `AttnWeights::ssm` set: its cache
//! holds attention's rows and the block's `RecurrentState`, and attention
//! counts the positions. The block runs before the K/V push
//! (`Decoder::parallel_ssm_rows`) and is joined after `wo`, before the
//! post-attention norm (`Decoder::project_attn_rows`): Quark norms the two
//! joined (`quark.cpp:220`), Falcon-H1 has no such norm.

use std::sync::Arc;

use frink_gguf::TensorSource;

use crate::loader::{load_f32_vec, LoadError};
use crate::mamba2::Mamba2;
use crate::shortconv::ShortConv;
use crate::ssm_block::SsmBlock;
use crate::ModelConfig;

/// Which block an architecture's attention layers run beside attention
/// (`TopologyFacts::beside_attention`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BesideAttention {
    /// None, as almost every graph.
    None,
    /// Mamba-2 on every layer, summed (`falcon-h1.cpp:55-71,156-160`).
    Mamba2,
    /// The short convolution on the sliding layers, mixed per channel
    /// (`quark.cpp:70-77,207-213`).
    ShortConvOnSliding,
}

impl BesideAttention {
    fn runs_on(self, config: &ModelConfig, l: usize) -> bool {
        match self {
            BesideAttention::None => false,
            BesideAttention::Mamba2 => true,
            BesideAttention::ShortConvOnSliding => config.layer_sliding_window(l).is_some(),
        }
    }

    /// Layer `l`'s block, or `None` where it runs none.
    pub fn load(
        self,
        file: &impl TensorSource,
        arch: &str,
        config: &ModelConfig,
        l: usize,
    ) -> Result<Option<SsmBlock>, LoadError> {
        if !self.runs_on(config, l) {
            return Ok(None);
        }
        let hidden = config.hidden_dim;
        Ok(match self {
            BesideAttention::None => None,
            BesideAttention::Mamba2 => Some(SsmBlock::Mamba2(Mamba2::load(file, arch, l, hidden)?)),
            BesideAttention::ShortConvOnSliding => {
                Some(SsmBlock::ShortConv(ShortConv::load(file, arch, l, hidden)?))
            }
        })
    }

    /// Layer `l`'s `local_mix`, REQUIRED where the short convolution runs
    /// (`quark.cpp:77`); `None` where the two outputs are summed.
    pub fn load_mix(
        self,
        file: &impl TensorSource,
        config: &ModelConfig,
        l: usize,
    ) -> Result<Option<Arc<[f32]>>, LoadError> {
        if self != BesideAttention::ShortConvOnSliding || !self.runs_on(config, l) {
            return Ok(None);
        }
        let name = format!("blk.{l}.local_mix.weight");
        let mix = load_f32_vec(file, &name)?;
        if mix.len() != config.hidden_dim {
            return Err(LoadError::UnsupportedFeature(
                name,
                format!(
                    "{} entries; quark.cpp:77 creates it {{n_embd {}}}",
                    mix.len(),
                    config.hidden_dim
                ),
            ));
        }
        Ok(Some(mix.into()))
    }
}

/// Joins the block's rows to attention's `projected`: the sum, or with
/// `mix` the lerp from the block toward attention, in ggml's steps
/// (`ggml_sub`, `ggml_mul`, `ggml_add`, `quark.cpp:211`).
pub(crate) fn join(projected: &mut [f32], beside: &[f32], mix: Option<&[f32]>) {
    assert_eq!(beside.len(), projected.len());
    match mix {
        None => {
            for (p, s) in projected.iter_mut().zip(beside) {
                *p += s;
            }
        }
        Some(mix) => {
            for (row, other) in projected
                .chunks_mut(mix.len())
                .zip(beside.chunks(mix.len()))
            {
                for ((p, s), m) in row.iter_mut().zip(other).zip(mix) {
                    *p = s + (*p - s) * m;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A weight of 1 keeps attention, 0 the block, each channel its own, on
    /// every row; without weights the two are summed.
    #[test]
    fn the_mix_goes_from_the_block_to_attention_channel_by_channel() {
        let beside = [10.0f32, 20.0, 30.0, 40.0, 50.0, 60.0];
        let attention = [1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let mut got = attention;
        join(&mut got, &beside, Some(&[1.0, 0.0, 0.25]));
        assert_eq!(got, [1.0, 20.0, 23.25, 4.0, 50.0, 46.5]);
        let mut got = attention;
        join(&mut got, &beside, None);
        assert_eq!(got, [11.0, 22.0, 33.0, 44.0, 55.0, 66.0]);
    }
}
