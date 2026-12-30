//! Images: a projector's rows decoded in place of tokens
//! (`mtmd_helper_decode_image_chunk`).
//!
//! The projector is Qwen3-VL's without its deepstack
//! (`conversion/qwen4exp.py`, `Qwen4ExpVisionModel`), so a row is one
//! embedding, and like a token's it starts every residual stream. Four
//! things tell the rows from tokens: their positions ([`super::placed`]),
//! what the n-gram table is asked for them ([`super::ple::Fed`]), that
//! none has logits, and that upstream cuts them where it cuts a prompt, at
//! `n_ubatch` rows, which the n-gram hash sees.

use super::graph::{Input, Rows, Want};
use super::{Qwen4expEngine, Qwen4expState};
use crate::decoder::{EmbdPositions, EmbeddingRowSpec, RowAttention, RowLayout};
use crate::engine::Engine;
use crate::mmproj::target::{EvalError, ImageTarget};
use crate::models::deepseek4::graph::N_UBATCH;

/// One sequence of the engine as a prompt with images fills it.
pub(super) struct Images<'a> {
    pub engine: &'a Qwen4expEngine,
    pub state: &'a mut Qwen4expState,
}

impl ImageTarget for Images<'_> {
    fn embedding_rows(&self) -> Result<EmbeddingRowSpec, String> {
        Ok(self.engine.embedding_rows())
    }

    fn text(&mut self, ids: &[usize], pos: usize) -> Result<Vec<f32>, EvalError> {
        Ok(self.engine.try_prefill(ids, pos, self.state)?)
    }

    fn image(
        &mut self,
        rows: &[f32],
        pos: EmbdPositions<'_>,
        attention: RowAttention,
    ) -> Result<(), EvalError> {
        let (EmbdPositions::Streams(pos), RowAttention::Causal) = (pos, attention) else {
            return Err("Qwen4 takes an image's rows causally and at M-RoPE positions".into());
        };
        let want = Want {
            logits: Rows::None,
            streams: false,
        };
        let batches = rows.chunks(N_UBATCH * self.engine.hp.n_embd);
        for (rows, pos) in batches.zip(pos.chunks(N_UBATCH)) {
            let start = self.state.placed.next();
            let input = Input::Image(rows, pos);
            self.engine.batch(input, start, self.state, want);
            if let Some(why) = &self.state.failed {
                return Err(why.clone().into());
            }
        }
        Ok(())
    }

    fn resume_at(&mut self, pos: usize) {
        self.state.placed.resume_at(pos);
    }
}

impl Qwen4expEngine {
    /// What a projector for this model writes: rows of the embedding's
    /// width. `n_embd_inp` is `n_embd`, so a file with deepstack is not one.
    pub fn embedding_rows(&self) -> EmbeddingRowSpec {
        EmbeddingRowSpec {
            width: self.hp.n_embd,
            layout: RowLayout::Mrope,
        }
    }
}
