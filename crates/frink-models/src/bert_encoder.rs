//! BERT: the encoder graph, transcribed from llama.cpp
//! `src/models/bert.cpp` (`llama_model_bert::graph::graph`).
//!
//! Loading lives next door in [`crate::bert_gguf_loader`]; pooling in
//! [`crate::pooling`]; the reason this is not an
//! [`crate::engine::Engine`] in [`crate::encoder`].
//!
//! # The graph, and the five places it is not a decoder
//!
//! ```text
//! h[i] = tok_embd[t[i]] + type_embd[seg[i]] + pos_embd[i] (1) (2)
//! h    = LayerNorm(h, token_embd_norm)                        (3)
//! for each layer:
//!     q,k,v = Wq h + bq,  Wk h + bk,  Wv h + bv
//!     a     = softmax(q·kᵀ / √head_dim) v                  (4)
//!     x     = LayerNorm(Wo a + bo + h,  attn_output_norm)      (3)
//!     f     = W_down · GELU(W_up x + b_up) + b_down        (5)
//!     h     = LayerNorm(f + x, layer_output_norm)              (3)
//! result = h                                              (6)
//! ```
//!
//! 1. **Learned position embeddings, added.** Not RoPE. `pos_embd` is a
//!    real `[n_ctx_train, n_embd]` table and position `i` is a row
//!    lookup. A learned table cannot be extrapolated, which is why
//!    [`crate::encoder::EncodeError::TooLong`] is an error and not a
//!    warning.
//! 2. **A token-type embedding, per position.** A single-sequence
//!    embedding pass is all "Sentence A" and uses row 0, which is what
//!    upstream hardcodes — `ggml_view_1d(ctx0, model.type_embd, n_embd,
//!    0)`, with the comment that token types are hardcoded to zero
//!    because `llama_batch` carries no segment ids. A cross-encoder
//!    PAIR is not that case: HuggingFace's `tokenizer(query, document)`
//!    emits `0…0 1…1` and `BertModel` adds row 1 to every position
//!    after the first `[SEP]`. Frink adds the row the caller names,
//!    which is row 0 for every embedding request and 0/1 for a rerank
//!    pair. Matching upstream here instead was measured, on
//!    `cross-encoder/ms-marco-MiniLM-L6-v2` against a NumPy transcription
//!    of `BertForSequenceClassification`, to put the RELEVANT document
//!    LAST in three of four rankings — see
//!    `tests/rerank_cross_encoder_ordering.rs`.
//! 3. **LayerNorm, not RMSNorm, at three sites per layer plus one on
//!    the input.** Mean-subtracting, and every one of them carries a
//!    `bias` tensor as well as a `weight`. Substituting RMSNorm here
//!    loads fine and produces a plausible-looking vector that is wrong.
//! 4. **No causal mask.** Row 0 attends to the last token. This is the
//!    single property that makes the whole model an encoder, and
//!    `attention_is_bidirectional_not_causal` below is the test that
//!    would go red if a mask ever appeared.
//! 5. **A plain GELU MLP, not a gated one.** Two matrices, not three,
//!    and both carry biases. `LLM_FFN_GELU, LLM_FFN_SEQ` upstream.
//! 6. **No output head and no logits.** The hidden states *are* the
//!    result (`res->t_embd`); this checkpoint has no `output.weight` at
//!    all.
//!
//! # What this module does not do
//!
//! The five places are `bert`'s. The other architectures on this graph
//! differ from it in the fields of [`BertHparams`] and the `Option`s of
//! [`BertLayer`], by the table in [`crate::bert_gguf_loader`]; what is
//! `modern-bert`'s and `nomic-bert-moe`'s alone is in
//! [`crate::models::modern_bert`] and [`crate::models::nomic_bert_moe`].

use frink_core::attention::ggml_fa::bidirectional::{bidirectional_attention, EncoderMask};
use frink_core::attention::per_width;
use frink_core::matmul::{layer_norm, rms_norm};
use frink_core::weight_matrix::WeightMatrix;

use crate::encoder::{EncodeError, PairSequence, TextEncoder};
use crate::models::modern_bert::SlidingLayers;
use crate::models::nomic_bert_moe::{ExpertFfn, ExpertLayers};
use crate::pooling::PoolingType;
use crate::text_specials::TextSpecials;

/// `bert.*` metadata, after the loader has checked it.
#[derive(Debug, Clone)]
pub struct BertHparams {
    pub arch: String,
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    /// Height of the learned position table.
    pub n_ctx_train: usize,
    pub n_token_types: usize,
    pub layer_norm_eps: f32,
    /// NEOX RoPE on Q and K instead of a learned position table:
    /// `Some(theta)` for the architectures `bert.cpp:126-133` rotates
    /// (`nomic-bert`, `nomic-bert-moe`, `jina-bert-v3`), `None` for
    /// `bert` itself, which adds `position_embd` at `:90` instead.
    ///
    /// One field for both facts on purpose: a file cannot have a
    /// position table AND a rotation here, because upstream decides
    /// both from the architecture and never reads the table for a
    /// rotating one -- measured, libllama's load log never names
    /// `position_embd` for `nomic-bert`.
    pub rope_theta: Option<f32>,
    /// How many of each head's channels rotate
    /// (`{arch}.rope.dimension_count`), `head_dim` when the key is
    /// absent. Only read when [`Self::rope_theta`] is `Some`.
    pub rope_dim: usize,
    /// The FFN this architecture runs (`bert.cpp:179-201`).
    pub ffn: BertFfn,
    /// Where this architecture's norms sit and what they are.
    pub topology: BertTopology,
    /// `true` for the NORM (interleaved-pair) rotation, `false` for
    /// NEOX (split-half). `llama_model_rope_type` answers NORM for
    /// `neo-bert` alone among the encoders here.
    pub rope_interleaved: bool,
    /// ALiBi slopes, one per head, for the architecture whose graph
    /// carries a positional bias instead of a table or a rotation.
    ///
    /// `jina-bert-v2.cpp:5` sets `f_max_alibi_bias = 8.0f` as a
    /// LITERAL and `bert.cpp:78-80` builds no `inp_pos` for it at all,
    /// so this is the only place position enters that model. The bias
    /// is SYMMETRIC here -- `llama-graph.cpp:442` fills the mask with
    /// `-|p0 - p1|` for a non-causal model, where the decoder's is
    /// `p_key - p_query` -- which is why the encoder computes its own
    /// rather than calling the decoder's row helper.
    pub alibi_slopes: Option<Vec<f32>>,
    /// The layers with a window and their rotation, for a `modern-bert`
    /// file that has one.
    pub sliding: Option<SlidingLayers>,
    /// The layers with experts, for `nomic-bert-moe`.
    pub expert_layers: Option<ExpertLayers>,
    pub pooling: PoolingType,
    /// What the vocabulary puts around a text and between the two of a
    /// pair.
    pub specials: TextSpecials,
}

impl BertHparams {
    pub fn head_dim(&self) -> usize {
        self.n_embd / self.n_head
    }
}

/// One transformer block's weights. Biases that llama.cpp marks
/// `TENSOR_NOT_REQUIRED` are `Option`, so a checkpoint without them is
/// run without them rather than with a silently fabricated zero vector.
/// Where an encoder layer's norms sit, and which function they are.
///
/// `bert.cpp`'s graph is POST-norm with LayerNorm: attention, residual,
/// norm, FFN, residual, norm. `neo-bert.cpp:59-118` and
/// `eurobert.cpp:55-114` are the other shape -- RMSNorm BEFORE each
/// block and a bare residual after it, with one final norm at the end
/// -- and they are one topology with four table columns between them,
/// not two graphs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BertTopology {
    /// `bert.cpp`: LayerNorm with biases, after each residual.
    PostNormLayerNorm,
    /// `neo-bert` / `eurobert`: RMSNorm with a weight and no bias,
    /// before each block, and one final norm.
    PreNormRms,
    /// `modern-bert`: the same places, with a LayerNorm that has no bias,
    /// a norm on the embeddings, and none before layer 0 where the file
    /// has none (`modern-bert.cpp:64-73,143-222`).
    PreNormLayerNorm,
}

/// The two FFN shapes `bert.cpp` builds on this graph for the
/// architectures frink serves.
///
/// `bert` and `nomic-bert-moe`'s dense layers take the ungated GELU
/// with both biases (`:179-187`); `nomic-bert` takes the gated SiLU
/// with none (`:195-201`, the final `else`). The variant is the
/// architecture's, read once at load, so a layer body cannot ask
/// "is there a gate tensor" and answer differently on two files.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BertFfn {
    /// `down(gelu(up(x)))`, biases where the file has them.
    GeluSeq,
    /// `down(silu(gate(x)) * up(x))`, no biases.
    SwigluPar,
    /// `down(gelu(gate(x)) * up(x))`: `jina-bert-v2` with a separate
    /// `ffn_gate` (`bert.cpp:188-194` picks `LLM_FFN_GELU` under
    /// `LLM_FFN_PAR`, which `build_ffn` turns into `ggml_geglu_split`).
    GegluPar,
    /// The same function with the gate FUSED into `ffn_up`: the matrix
    /// is `2 * n_ff` rows and `ggml_geglu` splits it, the FIRST half
    /// being the gate (`bert.cpp:189`, `up_contains_gate`).
    GegluFusedUp,
    /// SwiGLU with the gate fused into `ffn_up` the same way:
    /// `neo-bert.cpp:35,110-115` creates a `2 * n_ff`-wide matrix and
    /// passes `LLM_FFN_SWIGLU` under `LLM_FFN_SEQ`, which is
    /// `ggml_swiglu` over the doubled row.
    SwigluFusedUp,
    /// `modern-bert`'s own: the fused form with the exact GELU
    /// (`LLM_FFN_GEGLU_ERF`).
    GegluErfFusedUp,
    /// The fused form with ReLU, which a `modern-bert` file can name.
    RegluFusedUp,
}

/// One layer's Q/K LayerNorm pair, weights and biases.
#[derive(Debug, Clone)]
pub struct QkLayerNorm {
    pub q_w: Vec<f32>,
    pub q_b: Vec<f32>,
    pub k_w: Vec<f32>,
    pub k_b: Vec<f32>,
}

pub struct BertLayer {
    pub wq: WeightMatrix,
    pub bq: Option<Vec<f32>>,
    pub wk: WeightMatrix,
    pub bk: Option<Vec<f32>>,
    pub wv: WeightMatrix,
    pub bv: Option<Vec<f32>>,
    pub wo: WeightMatrix,
    pub bo: Option<Vec<f32>>,
    /// A LayerNorm over the WHOLE Q / K projection, with biases, when
    /// the file carries one (`bert.cpp:109-123`; `jina-bert-v2.cpp:
    /// 30-35` creates the pair optional). Not per head: the reshape at
    /// `:110` is `n_embd_head * n_head` wide, so one norm covers every
    /// head's channels together.
    pub qk_norm: Option<QkLayerNorm>,
    /// `attn_norm` / `ffn_norm`: the PRE-norm weights, `Some` exactly
    /// for the pre-norm topologies, but for `modern-bert`'s layer 0.
    pub pre_attn_norm: Option<Vec<f32>>,
    pub pre_ffn_norm: Option<Vec<f32>>,
    /// `attn_output_norm`, applied after the attention residual.
    /// `Some` exactly for [`BertTopology::PostNormLayerNorm`].
    pub attn_out_norm_w: Option<Vec<f32>>,
    pub attn_out_norm_b: Option<Vec<f32>>,
    /// `attn_norm_2`, `jina-bert-v2`'s second attention norm
    /// (`bert.cpp:156-159`): the LAYER INPUT is re-added and normed a
    /// second time before the FFN reads it.
    pub attn_norm_2: Option<(Vec<f32>, Vec<f32>)>,
    pub ffn: LayerFfn,
    /// `layer_output_norm`, applied after the FFN residual. `Some`
    /// exactly for [`BertTopology::PostNormLayerNorm`].
    pub layer_out_norm_w: Option<Vec<f32>>,
    pub layer_out_norm_b: Option<Vec<f32>>,
}

/// What a layer runs between its two residuals.
pub enum LayerFfn {
    /// The architecture's [`BertFfn`].
    Dense(DenseFfn),
    /// `nomic-bert-moe`'s expert layers.
    Experts(ExpertFfn),
}

/// The matrices of a [`BertFfn`].
pub struct DenseFfn {
    pub up: WeightMatrix,
    pub up_b: Option<Vec<f32>>,
    /// `ffn_gate`, present exactly when [`BertFfn::has_gate`].
    pub gate: Option<WeightMatrix>,
    pub down: WeightMatrix,
    pub down_b: Option<Vec<f32>>,
}

impl DenseFfn {
    /// The FFN over `n` rows.
    fn forward(&self, form: BertFfn, n_ff: usize, x: &[f32], n: usize) -> Vec<f32> {
        let mut up = self.up.apply_batch(x, n);
        add_bias_rows(&mut up, self.up.rows(), self.up_b.as_ref());
        let gate = self.gate.as_ref().map(|gate| gate.apply_batch(x, n));
        let up = form.activate(up, gate.as_deref(), n_ff);
        let mut down = self.down.apply_batch(&up, n);
        add_bias_rows(&mut down, self.down.rows(), self.down_b.as_ref());
        down
    }
}

pub struct BertEncoder {
    pub hp: BertHparams,
    pub tok_embd: WeightMatrix,
    /// `token_types.weight`, **every** row: `[n_token_types, n_embd]`.
    /// Row 0 is "Sentence A" and row 1 "Sentence B". `None` when the
    /// checkpoint carries no table at all, which upstream allows
    /// (`TENSOR_NOT_REQUIRED`) and which means no segment embedding is
    /// added anywhere. Loading only row 0 — what this held before — is
    /// what made a rerank pair score both halves as Sentence A.
    pub type_embd: Option<Vec<Vec<f32>>>,
    /// The learned position table, `None` for a rotating architecture
    /// (see [`BertHparams::rope_theta`]).
    pub pos_embd: Option<WeightMatrix>,
    /// The embedding LayerNorm, `None` exactly for
    /// [`BertTopology::PreNormRms`], which feeds the raw embeddings into
    /// layer 0. Its bias is [`BertTopology::PostNormLayerNorm`]'s alone.
    pub tok_norm_w: Option<Vec<f32>>,
    pub tok_norm_b: Option<Vec<f32>>,
    /// The final norm's weight, `Some` exactly for the pre-norm
    /// topologies (`enc.output_norm` for `neo-bert`, `output_norm` for
    /// `eurobert` and `modern-bert`).
    pub final_norm: Option<Vec<f32>>,
    pub layers: Vec<BertLayer>,
}

/// Adds `bias` to every `width`-wide row of `rows`, when there is one.
fn add_bias_rows(rows: &mut [f32], width: usize, bias: Option<&Vec<f32>>) {
    let Some(b) = bias else { return };
    debug_assert_eq!(b.len(), width);
    for row in rows.chunks_exact_mut(width) {
        for (x, bv) in row.iter_mut().zip(b.iter()) {
            *x += bv;
        }
    }
}

/// LayerNorm applied independently to each `width`-wide row, in place.
fn layer_norm_rows(rows: &mut [f32], width: usize, weight: &[f32], bias: &[f32], eps: f32) {
    for row in rows.chunks_exact_mut(width) {
        let normed = layer_norm(row, weight, bias, eps);
        row.copy_from_slice(&normed);
    }
}

impl BertEncoder {
    pub fn vocab_size(&self) -> usize {
        self.tok_embd.rows()
    }

    /// A pre-norm topology's norm over each row, in a new buffer: the
    /// residual keeps the rows as they were.
    fn pre_norm(&self, rows: &[f32], weight: &[f32]) -> Vec<f32> {
        let (d, eps) = (self.hp.n_embd, self.hp.layer_norm_eps);
        let rows = rows.chunks_exact(d);
        match self.hp.topology {
            BertTopology::PreNormRms => rows.flat_map(|r| rms_norm(r, weight, eps)).collect(),
            BertTopology::PreNormLayerNorm | BertTopology::PostNormLayerNorm => {
                let none = vec![0.0; d];
                rows.flat_map(|r| layer_norm(r, weight, &none, eps))
                    .collect()
            }
        }
    }
}

impl TextEncoder for BertEncoder {
    fn bert_hparams(&self) -> Option<&BertHparams> {
        Some(&self.hp)
    }

    fn n_embd(&self) -> usize {
        self.hp.n_embd
    }

    fn n_ctx_train(&self) -> usize {
        self.hp.n_ctx_train
    }

    fn pooling_type(&self) -> PoolingType {
        self.hp.pooling
    }

    fn wrap_special(&self, pieces: &[u32]) -> Vec<u32> {
        self.hp.specials.text(pieces)
    }

    /// The height of `token_types.weight`, or 1 when the checkpoint
    /// carries no table (nothing is added at any position, which is
    /// what a one-row table would do anyway).
    fn n_segments(&self) -> usize {
        self.type_embd.as_ref().map(Vec::len).unwrap_or(1)
    }

    fn wrap_special_pair(&self, a: &[u32], b: &[u32]) -> Option<PairSequence> {
        self.hp.specials.pair(a, b)
    }

    fn encode_on_worker(
        &self,
        tokens: &[u32],
        segments: Option<&[u32]>,
    ) -> Result<Vec<f32>, EncodeError> {
        let n = tokens.len();
        if n == 0 {
            return Err(EncodeError::EmptySequence);
        }
        if let Some(seg) = segments {
            if seg.len() != n {
                return Err(EncodeError::RaggedSegments {
                    tokens: n,
                    segments: seg.len(),
                });
            }
        }
        if n > self.hp.n_ctx_train {
            return Err(EncodeError::TooLong {
                got: n,
                max: self.hp.n_ctx_train,
                arch: self.hp.arch.clone(),
            });
        }
        let d = self.hp.n_embd;
        let vocab_size = self.vocab_size();

        // (1)(2) token + type + position, then the input LayerNorm.
        let mut h = vec![0.0f32; n * d];
        for (i, &t) in tokens.iter().enumerate() {
            if t as usize >= vocab_size {
                return Err(EncodeError::TokenOutOfRange { id: t, vocab_size });
            }
            let tok = self.tok_embd.dequant_row(t as usize);
            let row = &mut h[i * d..(i + 1) * d];
            row.copy_from_slice(&tok);
            if let Some(table) = &self.type_embd {
                let seg = segments.map(|s| s[i]).unwrap_or(0);
                let ty = table
                    .get(seg as usize)
                    .ok_or(EncodeError::SegmentOutOfRange {
                        id: seg,
                        pos: i,
                        n_segments: table.len(),
                    })?;
                for (slot, tv) in row.iter_mut().zip(ty.iter()) {
                    *slot += tv;
                }
            }
            // After the type row, as the graph adds it. A rotating
            // architecture has no table here: `bert.cpp:90` is gated on
            // `arch == LLM_ARCH_BERT`.
            if let Some(table) = &self.pos_embd {
                for (slot, pv) in row.iter_mut().zip(table.dequant_row(i)) {
                    *slot += pv;
                }
            }
        }
        match (&self.tok_norm_w, &self.tok_norm_b) {
            (Some(w), Some(b)) => layer_norm_rows(&mut h, d, w, b, self.hp.layer_norm_eps),
            (Some(w), None) => h = self.pre_norm(&h, w),
            (None, _) => {}
        }

        let head_dim = self.hp.head_dim();
        for (il, layer) in self.layers.iter().enumerate() {
            // The window's reach and the rotation, both the layer's own.
            let near = self.hp.sliding.as_ref().filter(|s| s.layers.slides(il));
            let rope_theta = near.map(|s| s.rope_theta).or(self.hp.rope_theta);
            // A pre-norm layer normalises what the block reads and
            // leaves the residual alone; a post-norm one reads the
            // residual directly and norms after each add.
            // `neo-bert.cpp:62-65` against `bert.cpp:103`.
            let block_in = match &layer.pre_attn_norm {
                None => h.clone(),
                Some(w) => self.pre_norm(&h, w),
            };
            let mut q = layer.wq.apply_batch(&block_in, n);
            let mut k = layer.wk.apply_batch(&block_in, n);
            let mut v = layer.wv.apply_batch(&block_in, n);
            add_bias_rows(&mut q, self.hp.n_head * head_dim, layer.bq.as_ref());
            add_bias_rows(&mut k, self.hp.n_head_kv * head_dim, layer.bk.as_ref());
            add_bias_rows(&mut v, self.hp.n_head_kv * head_dim, layer.bv.as_ref());

            if let Some(qk) = &layer.qk_norm {
                // `bert.cpp:109-123`: a LayerNorm over the whole
                // projection, BEFORE the rotation below, which is the
                // order the graph builds them in.
                layer_norm_rows(
                    &mut q,
                    self.hp.n_head * head_dim,
                    &qk.q_w,
                    &qk.q_b,
                    self.hp.layer_norm_eps,
                );
                layer_norm_rows(
                    &mut k,
                    self.hp.n_head_kv * head_dim,
                    &qk.k_w,
                    &qk.k_b,
                    self.hp.layer_norm_eps,
                );
            }

            if let Some(theta) = rope_theta {
                // `bert.cpp:126-133`, NEOX (`llama_model_rope_type`),
                // over the first `rope_dim` channels of every head and
                // at the row's own position -- the same rotation the
                // decoder path applies, on both Q and K.
                let rot = self.hp.rope_dim.min(head_dim);
                // NORM (interleaved pairs) for `neo-bert`, NEOX
                // (split-half) for the others: `llama_model_rope_type`
                // is the table and `BertHparams::rope_interleaved`
                // carries its answer.
                let rotate: fn(&mut [f32], usize, f32) = if self.hp.rope_interleaved {
                    frink_core::attention::apply_rope_interleaved
                } else {
                    frink_core::attention::apply_rope
                };
                for (pos, row) in q.chunks_exact_mut(self.hp.n_head * head_dim).enumerate() {
                    for head in row.chunks_exact_mut(head_dim) {
                        rotate(&mut head[..rot], pos, theta);
                    }
                }
                for (pos, row) in k.chunks_exact_mut(self.hp.n_head_kv * head_dim).enumerate() {
                    for head in row.chunks_exact_mut(head_dim) {
                        rotate(&mut head[..rot], pos, theta);
                    }
                }
            }

            let attn = bidirectional_attention(
                &q,
                &k,
                &v,
                (self.hp.n_head, self.hp.n_head_kv),
                head_dim,
                (n, n),
                per_width(head_dim),
                match (&self.hp.alibi_slopes, near) {
                    (Some(slopes), _) => EncoderMask::Alibi(slopes),
                    (None, Some(near)) => EncoderMask::Near(near.window / 2),
                    (None, None) => EncoderMask::None,
                },
            );

            let mut x = layer.wo.apply_batch(&attn, n);
            add_bias_rows(&mut x, d, layer.bo.as_ref());
            // Residual over the *layer input*; the post-norm shape
            // then norms it, the pre-norm shape does not.
            for (xv, hv) in x.iter_mut().zip(h.iter()) {
                *xv += hv;
            }
            if let (Some(w), Some(b)) = (&layer.attn_out_norm_w, &layer.attn_out_norm_b) {
                layer_norm_rows(&mut x, d, w, b, self.hp.layer_norm_eps);
            }

            // `bert.cpp:156-159`: the layer INPUT is re-added and
            // normed a second time. Only `jina-bert-v2` carries the
            // tensor, and only on the layers that have it.
            if let Some((w, b)) = &layer.attn_norm_2 {
                for (xv, hv) in x.iter_mut().zip(h.iter()) {
                    *xv += hv;
                }
                layer_norm_rows(&mut x, d, w, b, self.hp.layer_norm_eps);
            }

            // (5) the architecture's MLP; the FFN residual is over
            // `x`, i.e. over the post-norm value, not over the layer
            // input.
            let ffn_in = match &layer.pre_ffn_norm {
                None => x.clone(),
                Some(w) => self.pre_norm(&x, w),
            };
            let mut down = match &layer.ffn {
                LayerFfn::Dense(ffn) => ffn.forward(self.hp.ffn, self.hp.n_ff, &ffn_in, n),
                LayerFfn::Experts(ffn) => ffn.forward(&ffn_in, n),
            };
            for (dv, xv) in down.iter_mut().zip(x.iter()) {
                *dv += xv;
            }
            if let (Some(w), Some(b)) = (&layer.layer_out_norm_w, &layer.layer_out_norm_b) {
                layer_norm_rows(&mut down, d, w, b, self.hp.layer_norm_eps);
            }
            h = down;
        }
        // One final norm for the pre-norm shape, which has normed
        // nothing since the last block read its input
        // (`neo-bert.cpp:122-125`, `eurobert.cpp:116-119`).
        if let Some(w) = &self.final_norm {
            h = self.pre_norm(&h, w);
        }
        Ok(h)
    }
}

#[cfg(test)]
#[path = "bert_encoder_tests.rs"]
mod tests;
