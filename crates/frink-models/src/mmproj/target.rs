//! The text model a prompt of text and images is decoded through.

use frink_core::cache::KvCache;

use crate::decoder::{EmbdPositions, EmbeddingRowSpec, RowAttention, StepFailed};
use crate::Decoder;

/// Why a prompt with images has no answer.
#[derive(Debug, Clone, PartialEq)]
pub enum EvalError {
    /// The model does not take it.
    Refused(String),
    /// A batch failed on the device, and the sequence with it.
    Failed(StepFailed),
}

impl std::fmt::Display for EvalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            EvalError::Refused(why) => f.write_str(why),
            EvalError::Failed(why) => why.fmt(f),
        }
    }
}

impl std::error::Error for EvalError {}

impl From<String> for EvalError {
    fn from(why: String) -> Self {
        EvalError::Refused(why)
    }
}

impl From<&str> for EvalError {
    fn from(why: &str) -> Self {
        EvalError::Refused(why.into())
    }
}

impl From<StepFailed> for EvalError {
    fn from(why: StepFailed) -> Self {
        EvalError::Failed(why)
    }
}

/// One sequence of a text model, filled chunk by chunk
/// ([`super::cursor::ChunkRun`]).
pub trait ImageTarget {
    /// What an image's rows have to be, or why the model takes none.
    fn embedding_rows(&self) -> Result<EmbeddingRowSpec, String>;

    /// Decodes `ids` from position `pos` on, and returns the last one's
    /// logits.
    fn text(&mut self, ids: &[usize], pos: usize) -> Result<Vec<f32>, EvalError>;

    /// Decodes rows of one image, whole or in order.
    fn image(
        &mut self,
        rows: &[f32],
        pos: EmbdPositions<'_>,
        attention: RowAttention,
    ) -> Result<(), EvalError>;

    /// Told after an image's last row where the text goes on.
    fn resume_at(&mut self, pos: usize);
}

/// The generic decoder over caches the caller keeps.
pub struct CachedDecoder<'a> {
    pub decoder: &'a Decoder,
    pub caches: &'a mut [KvCache],
    /// Leaves real rows in the host caches on a Metal build, as
    /// [`Decoder::forward_batch_last_host_kv`] does, for a caller that
    /// attends on the host afterwards.
    pub host_kv: bool,
}

impl ImageTarget for CachedDecoder<'_> {
    fn embedding_rows(&self) -> Result<EmbeddingRowSpec, String> {
        self.decoder.embedding_rows()
    }

    fn text(&mut self, ids: &[usize], pos: usize) -> Result<Vec<f32>, EvalError> {
        Ok(match self.host_kv {
            true => self
                .decoder
                .forward_batch_last_host_kv(ids, pos, self.caches),
            false => self.decoder.forward_batch_last(ids, pos, self.caches),
        })
    }

    fn image(
        &mut self,
        rows: &[f32],
        pos: EmbdPositions<'_>,
        attention: RowAttention,
    ) -> Result<(), EvalError> {
        Ok(match self.host_kv {
            true => self
                .decoder
                .forward_embd_batch_host_kv(rows, pos, attention, self.caches),
            false => self
                .decoder
                .forward_embd_batch(rows, pos, attention, self.caches),
        }?)
    }

    /// Sets each cache's lag of positions behind rows
    /// ([`KvCache::resume_at`]).
    fn resume_at(&mut self, pos: usize) {
        for cache in self.caches.iter_mut() {
            cache.resume_at(pos);
        }
    }
}
