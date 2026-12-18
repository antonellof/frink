//! **A SECOND HEAD WIDTH on the sliding layers**: llama.cpp's
//! `n_embd_head_k(il)` / `n_embd_head_v(il)`, which are
//! `is_swa(il) ? n_embd_head_k_swa : n_embd_head_k_full`
//! (`llama-hparams.cpp:140-154`).
//!
//! # What it is
//!
//! The base loader seeds both `_swa` widths from the full ones and lets
//! `attention.key_length_swa` / `attention.value_length_swa` override
//! them (`llama-model.cpp:1802-1811`). A graph that sizes and views its
//! heads through `n_embd_head_k(il)` then runs its sliding layers at
//! their own width: the Q/K/V and `wo` shapes, the Q/K norms, RoPE's
//! head, the `1/sqrt` of the score and the KV cache's rows
//! (`n_embd_k_gqa(il)`, `llama-hparams.cpp:156-166`).
//!
//! # Who reads it -- MEASURED
//!
//! `grep -n "n_embd_head_k(il)\|n_embd_head_k(i)" src/models/*.cpp` at
//! `752103e9`: `domyn-edge.cpp:42,87` among the generic-path graphs
//! (`gemma4` and `gemma4-assistant` read it too, on their own engine).
//! Every other generic-path graph reads layer 0's width through
//! `LLAMA_LOAD_LOCALS`, so a file whose `_swa` keys differ is refused
//! for it by name, as before ([`crate::swa_geometry::swa_geometry_refusal`]).
//! The row is `SwaFacts::second_head_width`.
//!
//! # What frink does with it
//!
//! [`crate::ModelConfig::head_dims_swa`] is the sliding layers' pair when
//! it differs from the full layers', and
//! [`crate::ModelConfig::layer_head_dims`] is THE accessor every host
//! body reads a layer's widths from: the cache geometry
//! (`ModelConfig::layer_cache_geometry`, so every `KvCache` and
//! `PagedKvStore` is sized per layer), the projections' checks, the Q/K
//! norms, the RoPE head, the attention kernels and the output tail. A
//! uniform model answers `head_dim` / `v_head_dim()` on every layer,
//! exactly as before.
//!
//! Every fused device stack carries ONE head width (the KV buffers, the
//! attention tile, the `wo` fold), so
//! `Decoder::fused_can_serve_scaled_layers` refuses a model whose widths
//! vary ([`crate::ModelConfig::head_dims_vary_by_layer`]), and the CUDA
//! resident KV and the slot file, which hold one geometry, ask
//! [`crate::ModelConfig::cache_geometry_uniform`].

use crate::swa_geometry::{swa_geometry_refusal, SwaGeometry};

/// One layer's K and V head widths.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HeadDims {
    /// `n_embd_head_k(il)`: every Q and K head, RoPE's head, and the
    /// `1/sqrt` of the score.
    pub k: usize,
    /// `n_embd_head_v(il)`: every V head and each head's output.
    pub v: usize,
}

/// The sliding layers' widths for a model with at least one sliding
/// layer: `Ok(Some)` when `arch` reads them per layer
/// (`second_head_width`, the llama.cpp lines) and they differ from the
/// full layers', `Ok(None)` when they restate the full ones (which
/// llama.cpp treats exactly as the keys being absent), and the refusal
/// otherwise.
///
/// `full` is the full layers' pair, `(head_dim, v_head_dim())`.
pub fn resolve_swa_head_dims(
    arch: &str,
    second_head_width: Option<&'static str>,
    g: SwaGeometry,
    full: HeadDims,
) -> Result<Option<HeadDims>, String> {
    let Some(lines) = second_head_width else {
        return match swa_geometry_refusal(arch, g) {
            Some(reason) => Err(reason),
            None => Ok(None),
        };
    };
    // `llama-model.cpp:1804-1807`: each `_swa` width seeded from its
    // full one, then the key.
    let swa = HeadDims {
        k: g.key_length_swa.map_or(full.k, |w| w as usize),
        v: g.value_length_swa.map_or(full.v, |w| w as usize),
    };
    if swa.k == 0 || swa.v == 0 {
        return Err(format!(
            "`{arch}.attention.key_length_swa` / `value_length_swa` resolve to {} / {}: a \
             zero-wide sliding head ({lines} sizes every sliding layer's heads by them)",
            swa.k, swa.v
        ));
    }
    Ok((swa != full).then_some(swa))
}

impl crate::ModelConfig {
    /// Layer `il`'s K and V head widths: the sliding layers' second pair
    /// ([`Self::head_dims_swa`]) on a sliding layer, the model's
    /// `head_dim` / `v_head_dim()` everywhere else. THE accessor: a
    /// layer body reads its widths here and nowhere else, as it reads
    /// its head counts through [`Self::layer_shape`].
    #[inline]
    pub fn layer_head_dims(&self, il: usize) -> HeadDims {
        match self.head_dims_swa {
            Some(swa) if self.layer_sliding_window(il).is_some() => swa,
            _ => HeadDims {
                k: self.head_dim,
                v: self.v_head_dim(),
            },
        }
    }

    /// True when two layers of this model carry different head widths:
    /// the whole-model fact every fused device stack refuses on, since
    /// each holds one width. Derived from [`Self::layer_head_dims`]
    /// rather than from the field, so a second pair on a model none of
    /// whose layers slides is not a difference.
    pub fn head_dims_vary_by_layer(&self) -> bool {
        let first = self.layer_head_dims(0);
        (1..self.n_layers).any(|il| self.layer_head_dims(il) != first)
    }

    /// The widest K and V widths over every layer: what a memory budget
    /// that prices a model by one geometry must charge, so that it
    /// over-counts rather than under-counts.
    pub fn max_layer_head_dims(&self) -> HeadDims {
        (0..self.n_layers).map(|il| self.layer_head_dims(il)).fold(
            HeadDims {
                k: self.head_dim,
                v: self.v_head_dim(),
            },
            |a, b| HeadDims {
                k: a.k.max(b.k),
                v: a.v.max(b.v),
            },
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn geometry(k: Option<u64>, v: Option<u64>) -> SwaGeometry {
        SwaGeometry {
            rope_dim_swa: None,
            key_length_swa: k,
            value_length_swa: v,
            rope_dim_full: 16,
            head_dim: 16,
        }
    }

    const FULL: HeadDims = HeadDims { k: 16, v: 16 };
    const LINES: Option<&str> = Some("domyn-edge.cpp:42,87");

    /// The reading row resolves the keys (each defaulting to its full
    /// width); a restatement is no second pair; every other architecture
    /// is refused naming the key, as before.
    #[test]
    fn only_the_reading_row_takes_a_second_width_and_a_restatement_is_none() {
        assert_eq!(
            resolve_swa_head_dims("domynedge", LINES, geometry(Some(8), Some(8)), FULL),
            Ok(Some(HeadDims { k: 8, v: 8 }))
        );
        assert_eq!(
            resolve_swa_head_dims("domynedge", LINES, geometry(Some(8), None), FULL),
            Ok(Some(HeadDims { k: 8, v: 16 })),
            "value_length_swa defaults to the FULL value width"
        );
        assert_eq!(
            resolve_swa_head_dims("domynedge", LINES, geometry(Some(16), None), FULL),
            Ok(None)
        );
        assert_eq!(
            resolve_swa_head_dims("domynedge", LINES, geometry(None, None), FULL),
            Ok(None)
        );
        let err = resolve_swa_head_dims("gemma3", None, geometry(Some(8), Some(8)), FULL)
            .expect_err("refused");
        assert!(
            err.contains("`gemma3.attention.key_length_swa` = 8"),
            "{err}"
        );
        assert_eq!(
            resolve_swa_head_dims("gemma3", None, geometry(Some(16), None), FULL),
            Ok(None)
        );
        let err = resolve_swa_head_dims("domynedge", LINES, geometry(Some(0), None), FULL)
            .expect_err("refused");
        assert!(err.contains("zero-wide"), "{err}");
    }

    /// The accessor gives a sliding layer the second pair and every
    /// other layer the model's, and a model with no window has one width.
    #[test]
    fn a_sliding_layer_takes_the_second_pair_and_a_full_one_the_models() {
        let mut c = crate::config::test_dense_fixture();
        c.head_dim = 16;
        c.n_layers = 4;
        c.head_dims_swa = Some(HeadDims { k: 8, v: 8 });
        assert!(!c.head_dims_vary_by_layer(), "no layer slides yet");
        assert_eq!(c.layer_head_dims(0), FULL);
        c.sliding_window = Some(3);
        c.swa_layers =
            crate::swa_layers::SwaLayers::PerLayer(vec![true, false, true, false].into());
        assert_eq!(c.layer_head_dims(0), HeadDims { k: 8, v: 8 });
        assert_eq!(c.layer_head_dims(1), FULL);
        assert!(c.head_dims_vary_by_layer());
        assert_eq!(c.max_layer_head_dims(), FULL);
        assert_eq!(c.layer_cache_geometry(0).1, 8, "the cache is the layer's");
        assert_eq!(c.layer_cache_geometry(1).1, 16);
        assert!(!c.cache_geometry_uniform());
        c.head_dims_swa = None;
        assert!(!c.head_dims_vary_by_layer());
        assert!(c.cache_geometry_uniform());
    }

    /// The memory budget holds one layout, so it prices every layer at
    /// the WIDEST pair: a sliding pair wider than the full one must be
    /// what it charges (an under-charge approves a context that does not
    /// fit), and a uniform model's price does not move.
    #[test]
    fn the_budget_prices_the_widest_layer_and_a_uniform_model_as_before() {
        use crate::kv_budget::{KvElem, KvLayout, KvShape};
        let mut c = crate::config::test_dense_fixture();
        c.head_dim = 16;
        c.n_layers = 4;
        let before = KvShape::from_config(&c, KvElem::F16);
        assert!(matches!(
            before.layout,
            KvLayout::Gqa {
                head_dim: 16,
                v_head_dim: 16,
                ..
            }
        ));
        c.sliding_window = Some(3);
        c.swa_layers =
            crate::swa_layers::SwaLayers::PerLayer(vec![true, false, true, false].into());
        c.head_dims_swa = Some(HeadDims { k: 24, v: 24 });
        assert_eq!(c.max_layer_head_dims(), HeadDims { k: 24, v: 24 });
        let wide = KvShape::from_config(&c, KvElem::F16);
        assert!(matches!(
            wide.layout,
            KvLayout::Gqa {
                head_dim: 24,
                v_head_dim: 24,
                ..
            }
        ));
        // Narrower sliding heads: the full layers' pair is the widest.
        c.head_dims_swa = Some(HeadDims { k: 8, v: 8 });
        assert_eq!(KvShape::from_config(&c, KvElem::F16), before);
    }
}
