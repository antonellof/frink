//! Frink — a pure-Rust GGUF / MoE inference engine.
//!
//! [`Model`] loads a checkpoint and generates text. The engine's own
//! crates are re-exported beside it, under one name, for a program that
//! needs more than that; they change more often. (The name `frink` on
//! crates.io belongs to an unrelated crate.)
//!
//! The command-line tools are not here. `cargo install frink-cli`
//! installs the `frink` binary; `frink-server` is the
//! OpenAI-compatible HTTP server. Shipping a second binary called
//! `frink` from this crate would just fight the first one over
//! `~/.cargo/bin`.
//!
//! # Layout
//!
//! The stack, bottom to top:
//!
//! | Module | Crate | What it is |
//! |---|---|---|
//! | [`gguf`] | `frink-gguf` | GGUF mmap reader, sharded checkpoints |
//! | [`quant`] | `frink-quant` | Block layouts and fused dequant+dot |
//! | [`safetensors`] | `frink-safetensors` | SafeTensors mmap reader |
//! | [`core`] | `frink-core` | Tensor ops, RoPE, GQA, KV cache |
//! | [`moe`] | `frink-moe` | Expert routing and dispatch |
//! | [`models`] | `frink-models` | Loaders and decoder stacks |
//! | [`api`] | `frink-api` | Route constants + wire DTOs (feature `api`) |
//!
//! # Example
//!
//! ```no_run
//! use frink_inference::{GenerateOptions, Message, Model};
//!
//! let model = Model::load("model.gguf")?;
//! let answer = model.chat(&[Message::user("Hello")], &GenerateOptions::default())?;
//! println!("{}", answer.text);
//! # Ok::<(), frink_inference::Error>(())
//! ```
//!
//! # Driving the decoder on Metal
//!
//! [`Model`] needs no care here. A program that calls
//! [`models::Decoder`] itself shares the KV cache with the GPU: with the
//! `metal` feature the rows are on the device and the host's
//! [`core::cache::KvCache`] only counts them. Roll back with
//! `Decoder::truncate_kv`, copy a sequence with `Decoder::fork_kv`, and
//! call `Decoder::sync_metal_attn_kv_to_host` before reading rows.
//! `KvCache::truncate`, `k_rows`, `v_rows` and a clone's next forward
//! panic when a row is only on the device. `FRINK_METAL_ATTN=0` keeps the
//! rows on the host.
//!
//! # Features
//!
//! - `metal` — Apple Metal kernels. Apple Silicon only.
//! - `cuda` — CUDA/NVRTC kernels. Builds without a CUDA toolkit and
//!   loads the driver at run time. See `docs/FEATURES.md`.
//! - `api` — pull in `frink-api` for client-side route constants.
//!
//! Neither GPU feature is on by default.

#![forbid(unsafe_code)]

mod model;

pub use frink_models::SamplingParams;
pub use model::{Answer, Error, Finish, GenerateOptions, LoadOptions, Message, Model};

pub use frink_core as core;
pub use frink_gguf as gguf;
pub use frink_models as models;
pub use frink_moe as moe;
pub use frink_quant as quant;
pub use frink_safetensors as safetensors;

#[cfg(feature = "api")]
pub use frink_api as api;

/// The workspace version this facade was built from.
///
/// Every crate in the workspace shares one version, so this is the
/// version of the whole engine, not just of the facade.
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

/// Compiles the README's example.
#[cfg(doctest)]
#[doc = include_str!("../README.md")]
struct Readme;

#[cfg(test)]
mod tests {
    /// The facade is only useful if it actually re-exports. These
    /// paths would fail to COMPILE -- not merely assert false -- if a
    /// module were dropped from `lib.rs`, which is the failure mode
    /// worth catching: a facade that silently stops re-exporting one
    /// layer looks fine until a dependent upgrades and cannot build.
    #[allow(dead_code)]
    fn every_layer_is_reachable_through_the_facade() {
        let _: Option<super::gguf::ShardedGguf> = None;
        let _: Option<super::quant::QuantError> = None;
        let _: Option<super::core::cache::KvCache> = None;
        let _: Option<super::safetensors::SafetensorsFile> = None;
        let _ = std::mem::size_of::<super::models::Decoder>();
        let _ = std::mem::size_of::<super::moe::MoeLayerConfig>();
    }

    #[test]
    fn version_is_the_workspace_version() {
        assert_eq!(super::VERSION, env!("CARGO_PKG_VERSION"));
        assert!(!super::VERSION.is_empty());
    }
}
