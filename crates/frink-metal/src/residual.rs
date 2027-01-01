//! What the two sides of a layer's residual adds are multiplied by.

use crate::bind::{Dev, Enc};
use crate::elem::encode_scale;
use crate::gpu::MetalError;
use crate::mem_ranges::MemRanges;
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLBuffer;

/// One add: `stream * s + branch * b`, each side only where it has a factor.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct AddScales {
    pub stream: Option<f32>,
    pub branch: Option<f32>,
}

/// A layer's adds: the mixer's, and the FFN's after it.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct ResidualScales {
    pub attn: AddScales,
    pub ffn: AddScales,
}

impl ResidualScales {
    /// Granite's `residual_scale`: both branches by one factor
    /// (`granite-hybrid.cpp:236-238`, and again after the FFN).
    pub fn branches(scale: Option<f32>) -> Self {
        let add = AddScales {
            stream: None,
            branch: scale,
        };
        Self {
            attn: add,
            ffn: add,
        }
    }
}

impl AddScales {
    /// Multiplies both sides in place, before whichever dispatch adds them.
    /// Nothing at all without a factor.
    pub(crate) fn encode(
        self,
        enc: &Enc,
        mrs: &mut MemRanges,
        dev: &Dev,
        stream: &ProtocolObject<dyn MTLBuffer>,
        branch: &ProtocolObject<dyn MTLBuffer>,
        n: usize,
    ) -> Result<(), MetalError> {
        for (buf, scale) in [(stream, self.stream), (branch, self.branch)] {
            let Some(s) = scale else { continue };
            mrs.begin_op(enc, &[buf], &[buf]);
            encode_scale(enc, dev, buf, s, n as u32)?;
            mrs.end_op(&[buf], &[buf]);
        }
        Ok(())
    }
}

/// What the run applies beside its layers.
#[derive(Clone, Copy, Default)]
pub struct RunOptions<'a> {
    pub residual: RunResidual<'a>,
}

/// The factors of a run's residual adds.
#[derive(Clone, Copy)]
pub enum RunResidual<'a> {
    /// The same on every layer.
    Every(ResidualScales),
    /// One for each layer, in order. Not for a run that starts with an
    /// attention layer's tail, which is none of its layers.
    Each(&'a [ResidualScales]),
}

impl Default for RunResidual<'_> {
    fn default() -> Self {
        Self::Every(ResidualScales::default())
    }
}

impl RunResidual<'_> {
    /// Whether it says something for each of `layers` layers, and for the
    /// tail in front of them if there is one.
    pub(crate) fn covers(&self, layers: usize, tail: bool) -> bool {
        match self {
            Self::Every(_) => true,
            Self::Each(of) => of.len() == layers && !tail,
        }
    }

    pub(crate) fn of(&self, layer: usize) -> ResidualScales {
        match self {
            Self::Every(s) => *s,
            Self::Each(of) => of[layer],
        }
    }
}
