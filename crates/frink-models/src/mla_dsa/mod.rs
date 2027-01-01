//! Multi-head latent attention with a lightning indexer: the attention of
//! `glm5-next.cpp`, `glm-dsa.cpp` and the graphs written after them.
//!
//! A position is cached as one row, its normed latent and then, where the
//! architecture rotates, the rotated channels. The row is K whole, and its
//! latent is V. A query head is taken into the latent's space by
//! `attn_k_b`, attends there over the positions the layer's indexer keeps,
//! and what it reads is taken back out by `attn_v_b`. A layer without an
//! indexer reads what the last one with one kept, and every position where
//! there is none before it.
//!
//! [`attn`] is the attention, [`index`] the indexer and [`load`] their
//! tensors; [`engine`] is the model that is this, on the hybrids delta
//! attention too, and in MiniMax-M3 grouped-query attention over chosen
//! blocks in its place ([`mixer`], [`grouped`]), [`residual`] what a block
//! reads of it in Kimi K3 and [`streams`] in Raon-1 mini and Xing 4.0,
//! [`header`] its keys and [`SERVED`] the architectures on it. What differs
//! is in their shapes: whether anything is rotated and how, whether a key stands
//! for a position or for a pooled block, and whether the index keys are
//! cached under a Hadamard rotation.

pub mod attn;
pub mod engine;
pub mod gain;
pub mod grouped;
pub mod header;
pub(crate) mod hybrid;
pub mod index;
pub mod load;
pub mod looped;
#[cfg(feature = "metal")]
pub(crate) mod metal;
pub mod mixer;
pub mod residual;
pub mod streams;

use std::sync::Arc;

use frink_gguf::ShardedGguf;

use crate::config::MlaRopeConfig;
use crate::loader::LoadError;
use crate::mla::rotate_pe;
use crate::mla_yarn::PeScaling;

pub use crate::config::RopeLayout as Pairing;
pub use crate::models::deepseek4::moe::{Ffn, Moe};

/// An architecture on [`engine`].
pub struct Served {
    pub family: &'static header::Family,
    pub load: fn(&ShardedGguf) -> Result<engine::MlaDsaEngine, LoadError>,
}

/// Every architecture on [`engine`]. What selects one, names it and lists
/// it reads this.
pub const SERVED: [Served; 14] = [
    Served {
        family: &crate::models::glm_dsa::GLM_DSA,
        load: crate::models::glm_dsa::load_glm_dsa_engine,
    },
    Served {
        family: &crate::models::deepseek32::DEEPSEEK32,
        load: crate::models::deepseek32::load_deepseek32_engine,
    },
    Served {
        family: &crate::models::dots3note::DOTS3NOTE,
        load: crate::models::dots3note::load_dots3note_engine,
    },
    Served {
        family: &crate::models::mistral_large4::MISTRAL_LARGE4,
        load: crate::models::mistral_large4::load_mistral_large4_engine,
    },
    Served {
        family: &crate::models::glm_loop::GLM_LOOP,
        load: crate::models::glm_loop::load_glm_loop_engine,
    },
    Served {
        family: &crate::models::kimi_linear::KIMI_LINEAR,
        load: crate::models::kimi_linear::load_kimi_linear_engine,
    },
    Served {
        family: &crate::models::kimi_k3::KIMI_K3,
        load: crate::models::kimi_k3::load_kimi_k3_engine,
    },
    Served {
        family: &crate::models::kimi_k31::KIMI_K31,
        load: crate::models::kimi_k31::load_kimi_k31_engine,
    },
    Served {
        family: &crate::models::bailingmoe3::BAILINGMOE3,
        load: crate::models::bailingmoe3::load_bailingmoe3_engine,
    },
    Served {
        family: &crate::models::raon1::RAON1,
        load: crate::models::raon1::load_raon1_engine,
    },
    Served {
        family: &crate::models::xing4_0::XING4_0,
        load: crate::models::xing4_0::load_xing4_0_engine,
    },
    Served {
        family: &crate::models::hy_v4::HY_V4,
        load: crate::models::hy_v4::load_hy_v4_engine,
    },
    Served {
        family: &crate::models::hy_v4_flash::HY_V4_FLASH,
        load: crate::models::hy_v4_flash::load_hy_v4_flash_engine,
    },
    Served {
        family: &crate::models::minimax_m3::MINIMAX_M3,
        load: crate::models::minimax_m3::load_minimax_m3_engine,
    },
];

/// The row of `arch`.
pub fn served(arch: &str) -> Option<&'static Served> {
    const ROWS: &[Served] = &SERVED;
    ROWS.iter().find(|s| s.family.arch == arch)
}

/// The family of a file of `arch`, for a person.
pub fn family_name(arch: &str) -> &'static str {
    served(arch).map_or("latent attention", |s| s.family.name)
}

/// A rotation of `n_rot` of a head's channels: the last ones of an
/// attention head, the first ones of an indexer head.
#[derive(Debug, Clone)]
pub struct HeadRope {
    pub n_rot: usize,
    pub cfg: MlaRopeConfig,
    /// YaRN's divisors, a pair each, and what the turned channels are
    /// multiplied by.
    pub scaling: Option<Arc<PeScaling>>,
}

impl HeadRope {
    pub fn new(n_rot: usize, theta: f32, layout: Pairing, scaling: Option<PeScaling>) -> Self {
        Self {
            n_rot,
            cfg: MlaRopeConfig { theta, layout },
            scaling: scaling.map(Arc::new),
        }
    }

    /// The same rotation over channels paired another way.
    pub fn paired(&self, layout: Pairing) -> Self {
        let mut to = self.clone();
        to.cfg.layout = layout;
        to
    }

    pub fn pairs(&self) -> Pairing {
        self.cfg.layout
    }

    fn turn(&self, channels: &mut [f32], pos: usize) {
        debug_assert_eq!(channels.len(), self.n_rot);
        rotate_pe(channels, pos, &self.cfg, self.scaling.as_deref());
    }
}
