//! Embedding rows as decoder input: an image's rows from an mmproj,
//! decoded in place of token ids, as `llama_decode` takes a batch of
//! `embd` (docs/plans/multimodal.md, step 4).
//!
//! # What upstream does with a row, at `752103e9`
//!
//! - **Input.** `build_inp_embd` takes the row as the layer-0 input
//!   (`llama-graph.cpp:2909`, `embd1`): no lookup, no scale, no norm. A
//!   row is `n_embd_inp` wide; the graph reads its first `n_embd`
//!   (`:3021-3023`).
//! - **Positions.** Four streams per row, `[t, y, x, z]`
//!   (`llama_batch_ext_set_pos`); for an image under
//!   `MTMD_POS_TYPE_MROPE`, row `i` of an `nx` by `ny` grid at `p0` is
//!   `[p0, p0 + i / nx, p0 + i % nx, 0]` (`mtmd.cpp:5437-5446`). They
//!   reach `ggml_rope_multi` as they are under the default section order
//!   (`llama-graph.cpp:270-278`); frink refuses the other at load
//!   (`crate::mrope::section_order_refusal`).
//! - **Mask.** Causal by `t` and, among cells of one `t`, by `(y, x)`
//!   (`llama-kv-cache.cpp:1840-1853`, `is_2d_gt`): row `j` of an image
//!   is visible to row `i` exactly when `j <= i` in raster order, and
//!   every earlier token has a smaller `t`. That is the KV cache's row
//!   order, which is what frink's causal kernels attend in.
//! - **Deepstack** (`qwen3vl.cpp:150-154`): slice `il + 1` of the row is
//!   added to the hidden state after layer `il`, for `il <
//!   n_deepstack_layers`.
//!
//! The batch body is [`Decoder::forward_hidden_batch_tapped`], the one
//! every prefill runs, with [`BatchRows::Embd`] in place of token ids.
//! The host rotates each row per stream (`Decoder::apply_rope_head_row`);
//! the Metal arms take the same streams as
//! [`frink_metal::attn::RopePositions::Streams`] (docs/plans/multimodal.md,
//! step 6). The rows land after the cache's rows whatever their
//! positions, on every body. CUDA, ROCm and Vulkan take no embedding
//! batch ([`BatchRows::carries_streams`]); their builds refuse an image
//! (`crate::mmproj::decode::image_backend_refusal`).

use super::Decoder;

/// The position of one row of a batch, as its RoPE reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum RowPos {
    /// A token at position `p`: under M-RoPE its streams are `[p, p, p,
    /// 0]` (`llama-batch.cpp:205-216`), which the folded divisors
    /// already rotate (`crate::mrope`).
    Token(usize),
    /// An embedding row's four streams, `[t, h, w, e]`.
    Streams([usize; 4]),
}

/// Embedding rows checked against the model ([`Decoder::embd_rows`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct EmbdRows<'a> {
    data: &'a [f32],
    pos: &'a [[usize; 4]],
    /// `n_embd_inp`.
    width: usize,
    n_deepstack_layers: usize,
    /// The model's band-to-stream table (`crate::mrope`), for a device
    /// body that rotates the rows itself; only Metal's does yet.
    #[cfg_attr(not(feature = "metal"), allow(dead_code))]
    band_stream: &'a [u8],
}

/// What one batch of the prefill body holds.
#[derive(Debug, Clone, Copy)]
pub(crate) enum BatchRows<'a> {
    /// Token ids, row `b` at position `start_pos + b`.
    Tokens { ids: &'a [usize], start_pos: usize },
    /// Embedding rows at their own positions.
    Embd(EmbdRows<'a>),
}

impl<'a> BatchRows<'a> {
    pub(crate) fn len(&self) -> usize {
        match self {
            Self::Tokens { ids, .. } => ids.len(),
            Self::Embd(e) => e.pos.len(),
        }
    }

    /// The token ids, empty for embedding rows (no feature that reads
    /// them is admitted with embedding rows: [`Decoder::embd_rows`]).
    pub(crate) fn ids(&self) -> &'a [usize] {
        match self {
            Self::Tokens { ids, .. } => ids,
            Self::Embd(_) => &[],
        }
    }

    /// The first row's position: what the device arms and the windows
    /// compare against. For embedding rows its `t`, which no device arm
    /// compares ([`Self::continues`]) and no window reads (refused).
    pub(crate) fn start_pos(&self) -> usize {
        match self {
            Self::Tokens { start_pos, .. } => *start_pos,
            Self::Embd(e) => e.pos.first().map_or(0, |p| p[0]),
        }
    }

    /// Whether the rows carry their own M-RoPE streams. Only the host
    /// and Metal bodies rotate such a row; the CUDA, ROCm and Vulkan
    /// arms rotate row `b` at `start_pos + b` and take no such batch
    /// (their builds refuse an image before one exists), nor do the
    /// Metal hybrid runs, whose models decode no embedding rows.
    pub(crate) fn carries_streams(&self) -> bool {
        matches!(self, Self::Embd(_))
    }

    /// Whether this batch continues `cache`'s sequence where a device
    /// mirror holding exactly the cache's slots can take it: a token
    /// batch at the position the cache's next row takes (its slots less
    /// the lag an image left, `KvCache::position_lag`), or embedding
    /// rows, whose positions are their own. The rows land after the
    /// slots either way. Only the Metal arms ask yet.
    #[cfg(feature = "metal")]
    pub(crate) fn continues(&self, cache: &frink_core::cache::KvCache) -> bool {
        match self {
            Self::Tokens { start_pos, .. } => start_pos + cache.position_lag() == cache.positions(),
            Self::Embd(_) => true,
        }
    }

    /// Where a fused run of layers from `l` must end, at the latest
    /// `run_end`: before the next layer a deepstack slice is added to
    /// (`qwen3vl.cpp:150-154`), since the add happens on the host between
    /// layers.
    #[cfg(feature = "metal")]
    pub(crate) fn run_end(&self, l: usize, run_end: usize) -> usize {
        match self {
            Self::Embd(e) if l < e.n_deepstack_layers => run_end.min(l + 1),
            _ => run_end,
        }
    }

    /// The rows' positions as the Metal launches take them.
    #[cfg(feature = "metal")]
    pub(crate) fn metal_positions(&self) -> frink_metal::attn::RopePositions<'a> {
        match self {
            Self::Tokens { start_pos, .. } => frink_metal::attn::RopePositions::Run(*start_pos),
            Self::Embd(e) => frink_metal::attn::RopePositions::Streams {
                pos: e.pos,
                band_stream: e.band_stream,
            },
        }
    }

    pub(crate) fn rope_pos(&self, b: usize) -> RowPos {
        match self {
            Self::Tokens { start_pos, .. } => RowPos::Token(start_pos + b),
            Self::Embd(e) => RowPos::Streams(e.pos[b]),
        }
    }
}

impl EmbdRows<'_> {
    /// Layer 0's input: the first `hidden` floats of every row.
    pub(crate) fn leading(&self, hidden: usize) -> Vec<f32> {
        self.data
            .chunks_exact(self.width)
            .flat_map(|row| &row[..hidden])
            .copied()
            .collect()
    }

    /// `qwen3vl.cpp:150-154`, applied as layer `layer` begins: slice
    /// `layer` of every row added to the hidden state the previous layer
    /// left, for `1 <= layer <= n_deepstack_layers`. `hidden_batch` is
    /// full-height here: the last layer is past every deepstack add
    /// (`n_deepstack_layers < n_layers`, `crate::models::qwen3vl`), and
    /// only the last layer's rows are ever cut.
    pub(crate) fn add_deepstack(&self, layer: usize, hidden_batch: &mut [f32], hidden: usize) {
        if layer == 0 || layer > self.n_deepstack_layers {
            return;
        }
        let slice = layer * hidden..(layer + 1) * hidden;
        for (h, row) in hidden_batch
            .chunks_exact_mut(hidden)
            .zip(self.data.chunks_exact(self.width))
        {
            for (v, d) in h.iter_mut().zip(&row[slice.clone()]) {
                *v += d;
            }
        }
    }
}

impl Decoder {
    /// The width of one embedding row this model decodes
    /// (`llama_model_n_embd_inp`): `n_embd * (1 + n_deepstack_layers)`,
    /// or why it decodes none.
    pub fn embedding_row_width(&self) -> Result<usize, String> {
        let name = self.config.name;
        let rows = self
            .config
            .mrope
            .as_ref()
            .and_then(|m| m.embedding_rows)
            .ok_or_else(|| {
                format!(
                    "model `{name}` decodes no embedding rows: image input is held to libmtmd for the \
                     Qwen-VL text towers (qwen2vl, qwen3vl) only (docs/plans/multimodal.md)"
                )
            })?;
        Ok(self.config.hidden_dim * (1 + rows.n_deepstack_layers))
    }

    /// `data` (rows of [`Self::embedding_row_width`]) and `pos` (one
    /// `[t, h, w, e]` per row) checked against this model, or the reason
    /// they cannot be decoded. What the token path does to a row that
    /// these rows would have to skip or emulate is refused by name: no
    /// such model is held to libmtmd.
    pub(crate) fn embd_rows<'a>(
        &'a self,
        data: &'a [f32],
        pos: &'a [[usize; 4]],
    ) -> Result<EmbdRows<'a>, String> {
        let width = self.embedding_row_width()?;
        if pos.is_empty() || data.len() != pos.len() * width {
            return Err(format!(
                "{} floats for {} positions: embedding rows are {width} wide",
                data.len(),
                pos.len()
            ));
        }
        let c = &self.config;
        let refused = [
            (c.adapter_switch.is_some(), "an adapter switch"),
            (c.embedding_scale.is_some(), "an embedding scale"),
            (self.position_embd.is_some(), "a learned position table"),
            (
                !matches!(self.embedding_norm, crate::norm::NormOp::None),
                "an embedding norm",
            ),
            (c.skip_stream, "a skip stream"),
            (self.value_embd.is_some(), "value embeddings"),
            (self.hrm_z_l_init.is_some(), "HRM streams"),
            (self.lora_attached(), "an attached LoRA adapter"),
            (c.attn_temperature.is_some(), "an attention temperature"),
            (c.sliding_window.is_some(), "a sliding window"),
        ];
        if let Some((_, what)) = refused.iter().find(|(on, _)| *on) {
            return Err(format!(
                "embedding rows through a model with {what} are not held to libmtmd"
            ));
        }
        let n_deepstack_layers = width / c.hidden_dim - 1;
        let band_stream: &[u8] = &c
            .mrope
            .as_ref()
            .expect("`embedding_row_width` admits M-RoPE models only")
            .band_stream;
        Ok(EmbdRows {
            data,
            pos,
            width,
            n_deepstack_layers,
            band_stream,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Slice `l` of each row lands after layer `l - 1`, on its own row,
    /// and nothing is added before layer 1 or past the deepstack.
    #[test]
    fn deepstack_slice_l_is_added_as_layer_l_begins() {
        // Two rows of width 3 * 2: [main | ds1 | ds2].
        let data = [
            1.0, 2.0, 10.0, 20.0, 100.0, 200.0, //
            3.0, 4.0, 30.0, 40.0, 300.0, 400.0,
        ];
        let pos = [[0; 4]; 2];
        let rows = EmbdRows {
            data: &data,
            pos: &pos,
            width: 6,
            n_deepstack_layers: 2,
            band_stream: &[],
        };
        assert_eq!(rows.leading(2), [1.0, 2.0, 3.0, 4.0]);
        let mut h = vec![0.5f32; 4];
        rows.add_deepstack(0, &mut h, 2);
        assert_eq!(h, [0.5; 4]);
        rows.add_deepstack(1, &mut h, 2);
        assert_eq!(h, [10.5, 20.5, 30.5, 40.5]);
        rows.add_deepstack(2, &mut h, 2);
        assert_eq!(h, [110.5, 220.5, 330.5, 440.5]);
        rows.add_deepstack(3, &mut h, 2);
        assert_eq!(h, [110.5, 220.5, 330.5, 440.5]);
    }

    /// A model without M-RoPE embedding rows refuses them by name, and a
    /// row of the wrong width is refused before anything runs.
    #[test]
    fn rows_are_refused_where_no_rule_admits_them() {
        let decoder = Decoder::new_random_small(crate::config::test_dense_fixture(), 1, 16);
        let err = decoder.embedding_row_width().unwrap_err();
        assert!(err.contains("decodes no embedding rows"), "{err}");

        let mut cfg = crate::config::test_dense_fixture();
        cfg.mrope = Some(crate::mrope::MropeRotation {
            mode: crate::mrope::MultiRope::Mrope,
            sections: [1, 1, 1, 0],
            band_stream: vec![0u8; cfg.head_dim / 2].into(),
            embedding_rows: Some(crate::mrope::EmbeddingRows {
                n_deepstack_layers: 1,
            }),
        });
        let hidden = cfg.hidden_dim;
        let decoder = Decoder::new_random_small(cfg, 1, 16);
        assert_eq!(decoder.embedding_row_width(), Ok(2 * hidden));
        let pos = [[0; 4]];
        let err = decoder.embd_rows(&vec![0.0; hidden], &pos).unwrap_err();
        assert!(err.contains("rows are"), "{err}");
        assert!(decoder.embd_rows(&vec![0.0; 2 * hidden], &pos).is_ok());
    }
}
