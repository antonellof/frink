//! Masked-diffusion text models: decoders whose every token sees the whole
//! text.

mod model;

pub use model::{is_diffusion_arch, DiffusionModel};
