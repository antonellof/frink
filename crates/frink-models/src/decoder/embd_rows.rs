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
//! - **Positions.** Which layout is the TEXT model's
//!   (`mtmd.cpp:917-933`): an M-RoPE tower takes four streams per row,
//!   `[t, y, x, z]` (`llama_batch_ext_set_pos`); for an image under
//!   `MTMD_POS_TYPE_MROPE`, row `i` of an `nx` by `ny` grid at `p0` is
//!   `[p0, p0 + i / nx, p0 + i % nx, 0]` (`mtmd.cpp:5437-5446`). They
//!   reach `ggml_rope_multi` as they are under the default section order
//!   (`llama-graph.cpp:270-278`); frink refuses the other at load
//!   (`crate::mrope::section_order_refusal`). Any other rope is
//!   `MTMD_POS_TYPE_NORMAL`: row `i` at `p0 + i`, as a token there would
//!   be ([`EmbdPositions::Run`], `mtmd.cpp:5447-5453`), so the rows'
//!   positions are their cache rows and a sliding window reads them as
//!   it reads tokens.
//! - **Mask.** Causal by `t` and, among cells of one `t`, by `(y, x)`
//!   (`llama-kv-cache.cpp:1840-1853`, `is_2d_gt`): row `j` of an image
//!   is visible to row `i` exactly when `j <= i` in raster order, and
//!   every earlier token has a smaller `t`. That is the KV cache's row
//!   order, which is what frink's causal kernels attend in. Unless the
//!   projector is in `mtmd_decode_use_non_causal` (Gemma 3,
//!   `mtmd.cpp:4955-4975`): then `mtmd_helper_eval_chunks` turns causal
//!   attention off around the image (`mtmd-helper.cpp:88-104`), and every
//!   row of a batch sees every other and every row before it
//!   ([`RowAttention::NonCausal`]), a sliding window still hiding keys
//!   `n_swa` or more positions behind the query (`is_masked_swa`,
//!   `llama-hparams.h:573-585`).
//! - **Scale.** None: `build_inp_embd`'s token scale (Gemma's
//!   `sqrt(n_embd)`) multiplies the looked-up token rows only
//!   (`llama-graph.cpp:3021-3045`).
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
use crate::norm::NormOp;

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

/// Where a batch of embedding rows sits, in the layout the text model
/// takes ([`Decoder::embedding_rows`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EmbdPositions<'a> {
    /// One `[t, h, w, e]` per row: M-RoPE (`MTMD_POS_TYPE_MROPE`).
    Streams(&'a [[usize; 4]]),
    /// Row `b` at `start + b` (`MTMD_POS_TYPE_NORMAL`).
    Run(usize),
}

/// Which rows of the batch a row attends to, besides the cache's.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowAttention {
    /// Itself and the rows before it.
    Causal,
    /// Every row of the batch (`llama_set_causal_attn(false)`).
    NonCausal,
    /// Every row of the batch, and on a sliding layer those within half
    /// its window on either side (`LLAMA_SWA_TYPE_SYMMETRIC`,
    /// `llama-hparams.h:601-610`): Gemma's embedding models.
    Symmetric,
}

/// The rows `[lo, hi)` of `rows` that row `row` sees through a symmetric
/// window of `window`: `window / 2` on either side of it.
pub(crate) fn symmetric_keys(row: usize, rows: usize, window: usize) -> std::ops::Range<usize> {
    let half = window / 2;
    row.saturating_sub(half)..(row + half + 1).min(rows)
}

/// How a model places embedding rows ([`Decoder::embedding_rows`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RowLayout {
    /// Four M-RoPE streams a row ([`EmbdPositions::Streams`]).
    Mrope,
    /// One text position a row ([`EmbdPositions::Run`]).
    Text,
}

/// What [`Decoder::embedding_rows`] answers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EmbeddingRowSpec {
    /// `n_embd_inp`.
    pub width: usize,
    pub layout: RowLayout,
}

/// Embedding rows checked against the model ([`Decoder::embd_rows`]).
#[derive(Debug, Clone, Copy)]
pub(crate) struct EmbdRows<'a> {
    data: &'a [f32],
    pos: EmbdPositions<'a>,
    n_rows: usize,
    attention: RowAttention,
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
            Self::Embd(e) => e.n_rows,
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
    /// compare against. For rows at M-RoPE streams their `t`, which no
    /// device arm compares ([`Self::continues`]) and no window reads
    /// (refused); for rows at text positions the first, as a token's.
    pub(crate) fn start_pos(&self) -> usize {
        match self {
            Self::Tokens { start_pos, .. } => *start_pos,
            Self::Embd(e) => match e.pos {
                EmbdPositions::Streams(pos) => pos.first().map_or(0, |p| p[0]),
                EmbdPositions::Run(start) => start,
            },
        }
    }

    /// Whether a device run that knows only token batches must decline
    /// this one: rows carrying their own M-RoPE streams, or rows that
    /// see the rows after them. Only the host body and Metal's per-layer
    /// attention take every such batch; the CUDA, ROCm and Vulkan arms
    /// rotate row `b` at `start_pos + b` and attend causally (their
    /// builds refuse an image before one exists), the Metal hybrid and
    /// tail runs are token-only, and the fused Metal stack and layer
    /// take streams but attend causally ([`Self::non_causal`]).
    pub(crate) fn carries_streams(&self) -> bool {
        match self {
            Self::Tokens { .. } => false,
            Self::Embd(e) => matches!(e.pos, EmbdPositions::Streams(_)) || self.non_causal(),
        }
    }

    fn attention(&self) -> RowAttention {
        match self {
            Self::Tokens { .. } => RowAttention::Causal,
            Self::Embd(e) => e.attention,
        }
    }

    /// Whether a row sees the rows of the batch after it.
    pub(crate) fn non_causal(&self) -> bool {
        self.attention() != RowAttention::Causal
    }

    /// The keys query `b` reads from a cache of `base` rows before the
    /// batch's: the first `base + b + 1` rows, or every row of the batch
    /// when it is non-causal, the window (`window`, the layer's for the
    /// query's position) stretched by the rows ahead of the query, which
    /// a one-sided `is_masked_swa` never hides and a symmetric one does
    /// ([`symmetric_keys`]). Returns `(seq_len, window)` for
    /// `causal_gqa_attention_row`, which reads the last `window` of the
    /// first `seq_len` rows. Chunked windows take no non-causal batch
    /// ([`Decoder::embd_rows`]).
    pub(crate) fn keys_for_query(
        &self,
        b: usize,
        base: usize,
        window: Option<usize>,
    ) -> (usize, Option<usize>) {
        let rows = base + self.len();
        match (self.attention(), window) {
            (RowAttention::Causal, _) => (base + b + 1, window),
            (RowAttention::Symmetric, Some(w)) => {
                let keys = symmetric_keys(base + b, rows, w);
                (keys.end, Some(keys.len()))
            }
            _ => (rows, window.map(|w| w + self.len() - 1 - b)),
        }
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
            Self::Tokens { start_pos, .. }
            | Self::Embd(EmbdRows {
                pos: EmbdPositions::Run(start_pos),
                ..
            }) => start_pos + cache.position_lag() == cache.positions(),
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
            Self::Tokens { start_pos, .. }
            | Self::Embd(EmbdRows {
                pos: EmbdPositions::Run(start_pos),
                ..
            }) => frink_metal::attn::RopePositions::Run(*start_pos),
            Self::Embd(EmbdRows {
                pos: EmbdPositions::Streams(pos),
                band_stream,
                ..
            }) => frink_metal::attn::RopePositions::Streams { pos, band_stream },
        }
    }

    /// The keys `[lo, hi)` of [`Self::keys_for_query`] for every query of a
    /// batch that sees ahead, as Metal's per-layer attention takes them.
    #[cfg(feature = "metal")]
    pub(crate) fn metal_ranges(&self, base: usize, window: Option<usize>) -> Vec<(u32, u32)> {
        if !self.non_causal() {
            return Vec::new();
        }
        (0..self.len())
            .map(|b| {
                let (end, window) = self.keys_for_query(b, base, window);
                let start = window.map_or(0, |w| end.saturating_sub(w));
                (start as u32, end as u32)
            })
            .collect()
    }

    pub(crate) fn rope_pos(&self, b: usize) -> RowPos {
        match self {
            Self::Tokens { start_pos, .. }
            | Self::Embd(EmbdRows {
                pos: EmbdPositions::Run(start_pos),
                ..
            }) => RowPos::Token(start_pos + b),
            Self::Embd(EmbdRows {
                pos: EmbdPositions::Streams(pos),
                ..
            }) => RowPos::Streams(pos[b]),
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
    /// How this model decodes embedding rows: their width
    /// (`llama_model_n_embd_inp`, `n_embd * (1 + n_deepstack_layers)`)
    /// and their positions, or why it decodes none. An M-RoPE row of
    /// `crate::mrope::MROPE_READERS` that admits rows takes them at
    /// streams; a graph whose facts name rows at text positions
    /// (`TopologyFacts::text_position_embedding_rows`) at those.
    pub fn embedding_rows(&self) -> Result<EmbeddingRowSpec, String> {
        let c = &self.config;
        if let Some(rows) = c.mrope.as_ref().and_then(|m| m.embedding_rows) {
            return Ok(EmbeddingRowSpec {
                width: c.hidden_dim * (1 + rows.n_deepstack_layers),
                layout: RowLayout::Mrope,
            });
        }
        if c.text_position_embedding_rows && c.mrope.is_none() {
            return Ok(EmbeddingRowSpec {
                width: c.hidden_dim,
                layout: RowLayout::Text,
            });
        }
        Err(format!(
            "model `{}` decodes no embedding rows: image input is held to libmtmd for the \
             Qwen-VL text towers (qwen2vl, qwen3vl, qwen3vlmoe), gemma3, mistral3, llama, \
             qwen2, qwen3 and muse-glimmer only (docs/plans/multimodal.md)",
            c.name
        ))
    }

    /// The width of one embedding row ([`Self::embedding_rows`]).
    pub fn embedding_row_width(&self) -> Result<usize, String> {
        Ok(self.embedding_rows()?.width)
    }

    /// `data` (rows of [`Self::embedding_row_width`]) at `pos`, attending
    /// as `attention` says, checked against this model, or the reason
    /// they cannot be decoded. What the token path does to a row that
    /// these rows would have to skip or emulate is refused by name: no
    /// such model is held to libmtmd.
    pub(crate) fn embd_rows<'a>(
        &'a self,
        data: &'a [f32],
        pos: EmbdPositions<'a>,
        attention: RowAttention,
    ) -> Result<EmbdRows<'a>, String> {
        let EmbeddingRowSpec { width, layout } = self.embedding_rows()?;
        let n_rows = match (layout, pos) {
            (RowLayout::Mrope, EmbdPositions::Streams(p)) => p.len(),
            (RowLayout::Text, EmbdPositions::Run(_)) => data.len() / width,
            (RowLayout::Mrope, EmbdPositions::Run(_)) => {
                return Err("embedding rows at text positions for an M-RoPE model".into())
            }
            (RowLayout::Text, EmbdPositions::Streams(_)) => {
                return Err("embedding rows at M-RoPE streams for a model without M-RoPE".into())
            }
        };
        if n_rows == 0 || data.len() != n_rows * width {
            return Err(format!(
                "{} floats for {n_rows} positions: embedding rows are {width} wide",
                data.len(),
            ));
        }
        self.refuse_rows(layout, attention)?;
        let c = &self.config;
        let n_deepstack_layers = width / c.hidden_dim - 1;
        let band_stream: &[u8] = c.mrope.as_ref().map_or(&[], |m| &m.band_stream);
        Ok(EmbdRows {
            data,
            pos,
            n_rows,
            attention,
            width,
            n_deepstack_layers,
            band_stream,
        })
    }

    /// Rows that stand for tokens, `hidden_dim` wide and at token
    /// positions from `start_pos`: an MTP head's input (`crate::mtp`), or a
    /// text whose tokens see the ones after them ([`Self::hidden_rows`]).
    /// Images are another matter ([`Self::embedding_rows`]). Under M-RoPE too, whose text positions the folded divisors rotate.
    pub(crate) fn token_rows<'a>(
        &'a self,
        data: &'a [f32],
        start_pos: usize,
        attention: RowAttention,
    ) -> Result<EmbdRows<'a>, String> {
        self.refuse_rows(RowLayout::Text, attention)?;
        // These rows skip the graph's embedding, and its norm.
        if !matches!(self.embedding_norm, NormOp::None) {
            return Err("token rows through a model with an embedding norm".into());
        }
        let width = self.config.hidden_dim;
        debug_assert_eq!(data.len() % width, 0);
        Ok(EmbdRows {
            data,
            pos: EmbdPositions::Run(start_pos),
            n_rows: data.len() / width,
            attention,
            width,
            n_deepstack_layers: 0,
            band_stream: &[],
        })
    }

    /// Rows as layer 0 takes them: a graph that norms `build_inp_embd`'s
    /// output (`muse-glimmer.cpp:69`) norms an image's rows with the
    /// tokens', since both come out of it.
    pub(crate) fn normed_rows(&self, rows: Vec<f32>) -> Vec<f32> {
        if matches!(self.embedding_norm, NormOp::None) {
            return rows;
        }
        rows.chunks_exact(self.config.hidden_dim)
            .flat_map(|row| self.embedding_norm.apply(row, self.config.rms_norm_eps))
            .collect()
    }

    /// What the token path does to a row and no embedding row gets.
    fn refuse_rows(&self, layout: RowLayout, attention: RowAttention) -> Result<(), String> {
        let c = &self.config;
        let mrope = layout == RowLayout::Mrope;
        let non_causal = attention != RowAttention::Causal;
        let refused = [
            (c.adapter_switch.is_some(), "an adapter switch"),
            // A text-position row's graph scales token rows only (its
            // facts say where); an M-RoPE graph's scale is the file's.
            (mrope && c.embedding_scale.is_some(), "an embedding scale"),
            (self.position_embd.is_some(), "a learned position table"),
            (
                mrope && !matches!(self.embedding_norm, NormOp::None),
                "an embedding norm",
            ),
            (c.skip_stream, "a skip stream"),
            (self.value_embd.is_some(), "value embeddings"),
            (self.hrm_z_l_init.is_some(), "HRM streams"),
            (self.lora_attached(), "an attached LoRA adapter"),
            (c.attn_temperature.is_some(), "an attention temperature"),
            // At M-RoPE streams the rows' positions are not their cache
            // rows, which a window counts.
            (mrope && c.sliding_window.is_some(), "a sliding window"),
            (c.swa_chunked, "a chunked sliding window"),
            // ALiBi reads a query as the last cached position.
            (
                non_causal && self.alibi_slopes.is_some(),
                "ALiBi and non-causal attention",
            ),
        ];
        if let Some((_, what)) = refused.iter().find(|(on, _)| *on) {
            return Err(format!(
                "embedding rows through a model with {what} are not held to libmtmd"
            ));
        }
        Ok(())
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
            pos: EmbdPositions::Streams(&pos),
            n_rows: 2,
            attention: RowAttention::Causal,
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
        let streams = EmbdPositions::Streams(&pos);
        let causal = RowAttention::Causal;
        let err = decoder
            .embd_rows(&vec![0.0; hidden], streams, causal)
            .unwrap_err();
        assert!(err.contains("rows are"), "{err}");
        assert!(decoder
            .embd_rows(&vec![0.0; 2 * hidden], streams, causal)
            .is_ok());
        let err = decoder
            .embd_rows(&vec![0.0; 2 * hidden], EmbdPositions::Run(0), causal)
            .unwrap_err();
        assert!(err.contains("M-RoPE model"), "{err}");
    }

    /// A graph whose facts name rows at text positions takes them one
    /// position a row, its token scale and sliding window admitted (the
    /// scale is the token lookup's, and the rows' positions are their
    /// cache rows); the same scale or window at M-RoPE streams is
    /// refused.
    ///
    /// Sabotage: refuse `embedding_scale` whatever the layout; the
    /// second `is_ok` goes red.
    #[test]
    fn rows_at_text_positions_keep_the_token_scale_and_the_window() {
        let mut cfg = crate::config::test_dense_fixture();
        cfg.text_position_embedding_rows = true;
        cfg.embedding_scale = Some(4.0);
        cfg.sliding_window = Some(2);
        let hidden = cfg.hidden_dim;
        let decoder = Decoder::new_random_small(cfg, 1, 16);
        let spec = decoder.embedding_rows().unwrap();
        assert_eq!(
            spec,
            EmbeddingRowSpec {
                width: hidden,
                layout: RowLayout::Text
            }
        );
        let three = vec![0.0; 3 * hidden];
        let rows = decoder
            .embd_rows(&three, EmbdPositions::Run(5), RowAttention::NonCausal)
            .unwrap();
        let batch = BatchRows::Embd(rows);
        assert_eq!(batch.len(), 3);
        assert_eq!(batch.start_pos(), 5);
        assert_eq!(batch.rope_pos(2), RowPos::Token(7));
        assert!(decoder
            .embd_rows(
                &vec![0.0; hidden],
                EmbdPositions::Run(0),
                RowAttention::Causal
            )
            .is_ok());
        let pos = [[0; 4]];
        let err = decoder
            .embd_rows(
                &vec![0.0; hidden],
                EmbdPositions::Streams(&pos),
                RowAttention::Causal,
            )
            .unwrap_err();
        assert!(err.contains("without M-RoPE"), "{err}");
    }

    /// A non-causal batch of three rows after five cached ones: every
    /// query reads all eight rows, its window stretched by the rows
    /// ahead of it so `is_masked_swa`'s `p_q - p_k < n_swa` still hides
    /// the old ones and nothing hides the batch. A causal batch reads
    /// its prefix with the window as it is.
    ///
    /// Sabotage: the window not stretched (`window.map(|w| w)`); row 0's
    /// window reads 2 and the assertion goes red.
    #[test]
    fn a_non_causal_query_reads_the_whole_batch_within_its_window() {
        let data = [0.0f32; 3];
        let rows = |attention| {
            BatchRows::Embd(EmbdRows {
                data: &data,
                pos: EmbdPositions::Run(5),
                n_rows: 3,
                attention,
                width: 1,
                n_deepstack_layers: 0,
                band_stream: &[],
            })
        };
        let nc = rows(RowAttention::NonCausal);
        assert!(nc.non_causal() && nc.carries_streams());
        assert_eq!(nc.keys_for_query(0, 5, Some(2)), (8, Some(4)));
        assert_eq!(nc.keys_for_query(2, 5, Some(2)), (8, Some(2)));
        assert_eq!(nc.keys_for_query(1, 5, None), (8, None));
        #[cfg(feature = "metal")]
        {
            assert_eq!(nc.metal_ranges(5, None), [(0, 8), (0, 8), (0, 8)]);
            assert_eq!(nc.metal_ranges(5, Some(4)), [(2, 8), (3, 8), (4, 8)]);
        }
        // Half of 3 is 1 on either side, as half of 2 is.
        let s = rows(RowAttention::Symmetric);
        assert!(s.non_causal() && s.carries_streams());
        for window in [2, 3] {
            let seen = [0, 1, 2].map(|b| s.keys_for_query(b, 5, Some(window)));
            assert_eq!(seen, [(7, Some(3)), (8, Some(3)), (8, Some(2))]);
        }
        assert_eq!(s.keys_for_query(0, 0, Some(9)), (3, Some(3)));
        assert_eq!(s.keys_for_query(0, 5, None), (8, None));
        let c = rows(RowAttention::Causal);
        assert!(!c.non_causal() && !c.carries_streams());
        assert_eq!(c.keys_for_query(0, 5, Some(2)), (6, Some(2)));
        assert_eq!(c.keys_for_query(2, 5, None), (8, None));
    }
}
