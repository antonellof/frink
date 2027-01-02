//! Token embedding (the one site the position table, the embedding norm
//! and the scale are applied) and the hidden-to-logits helpers.

use crate::norm::NormOp;
use rayon::prelude::*;

use super::lm_head::Logits;
use super::Decoder;

/// Rows the output head takes at a time in [`Decoder::logits_into`]: a
/// multiple of every kernel's tile.
const HEAD_PART: usize = 64;

impl Decoder {
    /// One token's embedding row, scaled if this checkpoint scales it.
    ///
    /// `embedding_scale` is `sqrt(hidden_dim)` on the Gemma family and
    /// `None` everywhere else, so a path that dequantizes the row and
    /// forgets the multiply is wrong on exactly one family and right on
    /// every other -- which is why it survived as a drift for as long as
    /// it did. The lookup and the scale live in one function so a caller
    /// cannot obtain the row without it.
    /// The embedding row, scaled by `embedding_scale` where the
    /// architecture has one, and -- for a skip-stream model
    /// (`crate::skip_stream`) -- RMS-normed without a weight, as
    /// `talkie.cpp:50` norms `inpL` before layer 0. The ONE embedding
    /// site; what it returns is both layer 0's input and the skip
    /// source.
    ///
    /// `pos` is the token's position, which a learned position table
    /// (`crate::position_embd`) indexes: `gpt2.cpp:74-77` add row `pos`
    /// after `build_inp_embd`'s scale and before anything else.
    ///
    /// An adapter switch's activation token is embedded as its
    /// substitute, straight from `tok_embd` (`granite-switch.cpp:250-253`
    /// gathers the rows itself rather than through `build_inp_embd`, so a
    /// runtime LoRA on `token_embd` is not applied there either).
    pub(super) fn embed_token(&self, token_id: usize, pos: usize) -> Vec<f32> {
        let mut row = match &self.config.adapter_switch {
            None => self.embedding.dequant_row(token_id),
            Some(switch) => {
                let row_id = switch.substitute(token_id);
                match &self.embedding {
                    frink_core::weight_matrix::WeightMatrix::Adapted { base, .. } => {
                        base.dequant_row(row_id)
                    }
                    plain => plain.dequant_row(row_id),
                }
            }
        };
        if let Some(scale) = self.config.embedding_scale {
            for v in row.iter_mut() {
                *v *= scale;
            }
        }
        if let Some(table) = &self.position_embd {
            assert!(
                pos < table.rows(),
                "position {pos} is past the {}-row learned position table \
                 (`position_embd.weight`); the trained context is the model's limit",
                table.rows()
            );
            for (v, p) in row.iter_mut().zip(table.dequant_row(pos)) {
                *v += p;
            }
        }
        // `bloom.cpp:77-80`: the embedding normed before layer 0. No
        // graph has both a position table and this norm, so their
        // order is not a graph's; it is the order the two arrived in.
        if !matches!(self.embedding_norm, NormOp::None) {
            row = self.embedding_norm.apply(&row, self.config.rms_norm_eps);
        }
        if self.config.skip_stream {
            row = crate::norm::rms_norm_no_params(&row, self.config.rms_norm_eps);
        }
        row
    }

    /// [`Self::embed_token`] for a whole batch: `[batch, hidden]`,
    /// flattened row-major, row `b` at `position(b)`.
    pub(super) fn embed_tokens(
        &self,
        tokens: &[usize],
        position: impl Fn(usize) -> usize + Sync,
    ) -> Vec<f32> {
        // Row by row on the rayon pool: a 512-token prompt's dequant
        // cost about 1.5 ms of a Metal prefill on one thread.
        let hidden = self.config.hidden_dim;
        let mut out = vec![0f32; tokens.len() * hidden];
        out.par_chunks_mut(hidden)
            .zip(tokens.par_iter())
            .enumerate()
            .for_each(|(b, (dst, &t))| dst.copy_from_slice(&self.embed_token(t, position(b))));
        out
    }

    /// The `output_head` half of a single-position forward: project the
    /// final-normed hidden state and softcap the result if this
    /// checkpoint softcaps it.
    ///
    /// The counterpart to [`Self::logits_from_flat_hidden`] for the
    /// one-row case, and held here for the same reason: Gemma-2 caps its
    /// final logits at 30.0, so a path that projects and returns without
    /// capping produces a different distribution -- not an error, just a
    /// quietly wrong one.
    pub(super) fn logits_from_normed(&self, final_normed: &[f32]) -> Vec<f32> {
        Logits::project(
            &self.output_head,
            final_normed,
            self.output_bias.as_deref(),
            self.config.final_logit_softcap,
            self.config.logit_multiplier,
            self.output_pad,
        )
        .into_vec()
    }

    /// The `output_head` half of [`Self::forward_batch`], split out so
    /// the hidden-state-returning variant cannot drift from it (a
    /// second copy of the softcap would be a silent quality bug).
    pub(super) fn logits_from_flat_hidden(
        &self,
        flat: Vec<f32>,
        batch_size: usize,
    ) -> Vec<Vec<f32>> {
        self.head_batch(&flat, batch_size)
            .as_slice()
            .chunks(self.logit_width())
            .map(|c| c.to_vec())
            .collect()
    }

    /// The logits of `flat`'s rows, end to end in `out`, which keeps its
    /// allocation from one call to the next. The head runs over
    /// [`HEAD_PART`] rows at a time, so a long text's logits are never
    /// held twice.
    pub(super) fn logits_into(&self, flat: &[f32], out: &mut Vec<f32>) {
        let hidden = self.config.hidden_dim;
        let mut left = flat.len() / hidden;
        out.clear();
        out.reserve_exact(left * self.logit_width());
        let mut flat = flat;
        while left > 0 {
            // The last part takes the rest: some products pick their
            // kernel by the row count, and a part is never a few rows of a
            // text that has more.
            let n = if left < 2 * HEAD_PART {
                left
            } else {
                HEAD_PART
            };
            let (part, rest) = flat.split_at(n * hidden);
            out.extend_from_slice(self.head_batch(part, n).as_slice());
            (flat, left) = (rest, left - n);
        }
    }

    fn logit_width(&self) -> usize {
        self.output_pad
            .map_or(self.output_head.rows(), |p| p.n_vocab)
    }

    fn head_batch(&self, flat: &[f32], batch_size: usize) -> Logits {
        Logits::from_output_head(
            self.output_head.apply_batch(flat, batch_size),
            self.output_bias.as_deref(),
            self.config.final_logit_softcap,
            self.config.logit_multiplier,
            self.output_pad,
        )
    }
}
