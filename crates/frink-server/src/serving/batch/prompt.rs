//! The prompt of a batched request: text, or text and images.
//!
//! An image's rows are in the KV and in what the request is billed for,
//! but they are not tokens: the repetition penalties, the stop machinery
//! and the radix tree read ids. So the two questions are asked by name,
//! [`BatchPrompt::ids`] and [`BatchPrompt::rows`], and there is no length
//! to take by mistake.

use std::sync::Arc;

use frink_models::mmproj::cursor::CacheRows;
use frink_models::mmproj::decode::{prompt_rows, text_tokens, Chunk};

#[derive(Clone, Debug)]
pub struct BatchPrompt {
    ids: Vec<usize>,
    /// The chunks, encoded, when the prompt holds an image. Shared with
    /// the request's own thread, which keeps them until it is answered.
    media: Option<Arc<[Chunk]>>,
}

impl From<Vec<usize>> for BatchPrompt {
    fn from(ids: Vec<usize>) -> Self {
        BatchPrompt { ids, media: None }
    }
}

impl From<Arc<[Chunk]>> for BatchPrompt {
    fn from(chunks: Arc<[Chunk]>) -> Self {
        BatchPrompt {
            ids: text_tokens(&chunks),
            media: Some(chunks),
        }
    }
}

impl BatchPrompt {
    /// Its text tokens, in order.
    pub(super) fn ids(&self) -> &[usize] {
        &self.ids
    }

    /// The cache rows it writes, every image's included.
    pub(crate) fn rows(&self) -> CacheRows {
        CacheRows(match &self.media {
            Some(chunks) => prompt_rows(chunks),
            None => self.ids.len(),
        })
    }

    /// The prompt of a resumed row, which ran it followed by everything
    /// it had `generated`.
    pub(super) fn before(mut self, generated: &[usize]) -> Self {
        debug_assert!(self.recomputable(), "an image row is never resumed");
        debug_assert!(
            self.ids.ends_with(generated),
            "a resumed prefill must end with the tokens its row generated"
        );
        self.ids.truncate(self.ids.len() - generated.len());
        self
    }

    pub(super) fn media(&self) -> Option<&Arc<[Chunk]>> {
        self.media.as_ref()
    }

    /// Whether a row of this prompt may be evicted and computed again.
    ///
    /// A recompute runs `ids ++ generated`, which says nothing of an
    /// image. So a row holding one is never evicted, and because nothing
    /// could then relieve a block fault of its own, it is admitted with
    /// its whole answer reserved and never has one (`super::growth`).
    pub(super) fn recomputable(&self) -> bool {
        self.media.is_none()
    }
}
