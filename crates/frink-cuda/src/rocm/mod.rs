//! What AMD needs beyond the runtime: the HIP prelude the kernel text
//! is compiled behind ([`prelude`]), the architectures served and
//! refused ([`targets`]), and every kernel compiled for AMD
//! ([`census`]). Pure data and text, always compiled, so the default
//! `cargo test -p frink-cuda` checks them on any host; the runtime that
//! uses them is `crate::drv`'s HIP vendor, behind `rocm`.
//!
//! Folded in from the R1 `frink-rocm` beachhead (docs/plans/amd.md):
//! the seam needs them, and `frink-rocm` depending on `frink-cuda`
//! would have made the reverse edge a cycle.

pub mod census;
pub mod prelude;
pub mod targets;
