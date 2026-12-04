//! [`LayerSpec`]: everything the host decode paths decide per layer,
//! as one value (#403 step 13, `docs/plans/arch-registry-migration.md`).
//!
//! The plan names this the `LayerPlan`; it is spelled `LayerSpec`
//! because `frink_moe::ResidencyPlan::layer_plan` already names a
//! different thing, the expert placement plan for one layer.
//!
//! A pure function of the config, not a cache: `ModelConfig::layer_spec`
//! builds it from the per-layer accessors every time, so the tests that
//! mutate `d.config.*` after load see the new answer. The host bodies
//! (`decoder::rope`, `decoder::qk_norm`, `decoder::attn_block`,
//! `decoder::batch`, `decoder::construct`) read a layer's choices from
//! here, and so do the Metal eligibility checks and the fused Metal
//! launches (step 14), the Vulkan stack and the CUDA prefill stack; a
//! test scans them so a direct accessor call cannot come back.

use crate::config::{BatchWindow, LayerRopeParams, ModelConfig};

/// One layer's choices.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct LayerSpec<'a> {
    /// The layer, 0-indexed.
    pub layer: usize,
    /// `ModelConfig::layer_is_dense`: an ordinary dense FFN rather than
    /// the model's MoE topology.
    pub dense_ffn: bool,
    /// `ModelConfig::layer_sliding_window`: `None` is full causal.
    pub sliding_window: Option<usize>,
    /// The window is CHUNKED (`crate::chunked_swa`): a query sees its own
    /// chunk, not the last `window` positions.
    pub chunked_window: bool,
    /// `ModelConfig::layer_rope`: `None` means the layer does not rotate.
    pub rope: Option<LayerRopeParams<'a>>,
}

impl LayerSpec<'_> {
    /// Does the layer rotate at all?
    pub fn rotates(&self) -> bool {
        self.rope.is_some()
    }

    /// The window the single-query kernels take for a query at `pos`:
    /// the sliding window, or, when it is chunked, the `pos % chunk + 1`
    /// positions of the query's own chunk. `None` for a full layer.
    pub fn window_for_query(&self, pos: usize) -> Option<usize> {
        let w = self.sliding_window?;
        Some(if self.chunked_window { pos % w + 1 } else { w })
    }

    /// The window a batch of `batch_size` queries starting at
    /// `start_pos` takes, for the batched prefill body: one window for
    /// the blocked kernel, or one per query where a chunked layer's
    /// queries do not share a chunk start.
    pub fn batch_window(&self, start_pos: usize, batch_size: usize) -> BatchWindow {
        match self.sliding_window {
            None => BatchWindow::Uniform(None),
            Some(w) if !self.chunked_window => BatchWindow::Uniform(Some(w)),
            // Every query in the first chunk sees its whole causal
            // prefix: `pos / chunk == 0` for all of them
            // (`llama-hparams.h:419-425`), which is the full mask.
            Some(chunk) if start_pos + batch_size <= chunk => BatchWindow::Uniform(None),
            Some(_) => BatchWindow::PerQuery,
        }
    }
}

impl ModelConfig {
    /// Layer `il`'s [`LayerSpec`], built from the per-layer accessors.
    pub fn layer_spec(&self, il: usize) -> LayerSpec<'_> {
        LayerSpec {
            layer: il,
            dense_ffn: self.layer_is_dense(il),
            sliding_window: self.layer_sliding_window(il),
            chunked_window: self.swa_chunked,
            rope: self.layer_rope(il),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::test_dense_fixture;
    use crate::rope_layers::{NoRopePhase, RopeLayers};
    use crate::swa_layers::SwaLayers;

    /// Configs that reach every arm: no window, an alternating window,
    /// a chunked one, a per-layer RoPE gate, a leading dense prefix.
    fn configs() -> Vec<ModelConfig> {
        let mut base = test_dense_fixture();
        base.n_layers = 8;
        let mut out = vec![base.clone()];
        let mut swa = base.clone();
        swa.sliding_window = Some(4);
        swa.swa_layers = SwaLayers::Period {
            period: std::num::NonZeroUsize::new(2).expect("nonzero"),
            dense_first: false,
        };
        out.push(swa.clone());
        let mut chunked = swa.clone();
        chunked.swa_chunked = true;
        out.push(chunked);
        let mut gated = swa;
        gated.rope_layers = crate::rope_layers::default_no_rope_every(NoRopePhase::LastOfPeriod);
        gated.rope_theta_swa = Some(10_000.0);
        gated.n_dense_leading_layers = 1;
        out.push(gated);
        let mut never = base;
        never.rope_layers = RopeLayers::Never;
        out.push(never);
        out
    }

    /// The spec is the accessors, field by field, on every layer.
    #[test]
    fn the_spec_is_the_per_layer_accessors() {
        for c in configs() {
            for il in 0..c.n_layers {
                let s = c.layer_spec(il);
                assert_eq!(s.layer, il);
                assert_eq!(s.dense_ffn, c.layer_is_dense(il), "layer {il}");
                assert_eq!(s.sliding_window, c.layer_sliding_window(il), "layer {il}");
                assert_eq!(s.rope, c.layer_rope(il), "layer {il}");
                assert_eq!(s.rotates(), c.layer_rotates(il), "layer {il}");
                for pos in [0, 1, 3, 4, 5, 9] {
                    assert_eq!(
                        s.window_for_query(pos),
                        c.layer_window_for_query(il, pos),
                        "layer {il} pos {pos}"
                    );
                    for batch in [1, 3, 8] {
                        assert_eq!(
                            s.batch_window(pos, batch),
                            c.batch_window(il, pos, batch),
                            "layer {il} start {pos} batch {batch}"
                        );
                    }
                }
            }
        }
    }

    /// The windows, pinned by value rather than against the accessors
    /// (which answer through the spec): a 4-wide window on the even
    /// layers of an alternating model, chunked and not.
    #[test]
    fn the_windows_are_llama_cpp_s() {
        let cs = configs();
        let (plain, chunked) = (&cs[1], &cs[2]);
        assert_eq!(plain.layer_spec(1).sliding_window, None);
        assert_eq!(plain.layer_spec(0).window_for_query(5), Some(4));
        // `pos % chunk + 1`: position 5 is the second of its chunk.
        assert_eq!(chunked.layer_spec(0).window_for_query(5), Some(2));
        assert_eq!(chunked.layer_spec(0).window_for_query(3), Some(4));
        assert_eq!(
            plain.layer_spec(0).batch_window(6, 8),
            BatchWindow::Uniform(Some(4))
        );
        // A batch inside the first chunk sees the full mask.
        assert_eq!(
            chunked.layer_spec(0).batch_window(0, 4),
            BatchWindow::Uniform(None)
        );
        assert_eq!(
            chunked.layer_spec(0).batch_window(2, 4),
            BatchWindow::PerQuery
        );
        assert_eq!(
            chunked.layer_spec(1).batch_window(2, 4),
            BatchWindow::Uniform(None)
        );
    }

    /// The host bodies read a layer's choices from [`LayerSpec`], not
    /// from the accessors one at a time. The source is scanned rather
    /// than trusted.
    #[test]
    fn the_host_bodies_read_the_layer_spec() {
        let files = [
            ("decoder/rope.rs", include_str!("decoder/rope.rs")),
            ("decoder/qk_norm.rs", include_str!("decoder/qk_norm.rs")),
            (
                "decoder/attn_block.rs",
                include_str!("decoder/attn_block.rs"),
            ),
            ("decoder/batch.rs", include_str!("decoder/batch.rs")),
            ("decoder/construct.rs", include_str!("decoder/construct.rs")),
            // The Metal side (#403 step 14): eligibility, the fused
            // decode and prefill launches, the hybrid stack, the device
            // attention gate.
            (
                "decoder/metal_eligibility.rs",
                include_str!("decoder/metal_eligibility.rs"),
            ),
            (
                "decoder/metal_prefill.rs",
                include_str!("decoder/metal_prefill.rs"),
            ),
            (
                "decoder/metal_hybrid.rs",
                include_str!("decoder/metal_hybrid.rs"),
            ),
            (
                "decoder/device_attention.rs",
                include_str!("decoder/device_attention.rs"),
            ),
            (
                "decoder/forward_token.rs",
                include_str!("decoder/forward_token.rs"),
            ),
            // The Vulkan stack and the CUDA prefill stack, with the
            // fused-attention eligibility they share with Metal.
            (
                "decoder/vulkan_stack.rs",
                include_str!("decoder/vulkan_stack.rs"),
            ),
            (
                "decoder/cuda_prefill.rs",
                include_str!("decoder/cuda_prefill.rs"),
            ),
            (
                "decoder/fused_view.rs",
                include_str!("decoder/fused_view.rs"),
            ),
        ];
        // Any receiver (`self.config`, the Vulkan stack's `c`), except
        // `batch_window`, which `LayerSpec` spells too.
        let direct = [
            ".layer_is_dense(",
            ".layer_sliding_window(",
            ".layer_rope(",
            ".layer_rotates(",
            ".layer_window_for_query(",
            "config.batch_window(",
            ".layer_rope_theta(",
        ];
        for (name, src) in files {
            // Only the code, not the tests at the bottom of the file.
            let code = src.split("#[cfg(test)]").next().unwrap_or(src);
            for d in direct {
                let hits: Vec<&str> = code
                    .lines()
                    .filter(|l| l.contains(d) && !l.trim_start().starts_with("//"))
                    .collect();
                assert!(
                    hits.is_empty(),
                    "{name} calls `{d}` directly; read it from `layer_spec`: {hits:?}"
                );
            }
        }
    }
}
