//! The prompt of a batched request: text, or text and images.
//!
//! An image's rows are in the KV and in what the request is billed for,
//! but they are not tokens: the repetition penalties and the stop
//! machinery read ids, the prefix tree reads rows. So each question is
//! asked by name, [`BatchPrompt::ids`], [`BatchPrompt::rows`] and
//! [`BatchPrompt::stored_as`], and there is no length to take by mistake.

use std::sync::Arc;

use frink_models::mmproj::cursor::{CacheRows, Cursor};
use frink_models::mmproj::decode::Chunk;
use frink_models::PromptKey;

use crate::media::MediaPrompt;
use crate::policy::radix::rows::Rows;

#[derive(Clone, Debug)]
pub struct BatchPrompt {
    ids: Vec<usize>,
    /// Set when the prompt holds an image.
    media: Option<Arc<MediaRows>>,
}

/// An image prompt's cache rows: what each is, and the ones to run.
#[derive(Debug)]
pub(super) struct MediaRows {
    /// What its KV is stored under.
    pub(super) key: PromptKey,
    /// Where `chunks` starts. What is before it was stored when the
    /// prompt was looked up, and was not encoded.
    pub(super) start: Cursor,
    /// Shared with the request's own thread, which keeps them until it is
    /// answered.
    pub(super) chunks: Arc<[Chunk]>,
}

impl From<Vec<usize>> for BatchPrompt {
    fn from(ids: Vec<usize>) -> Self {
        BatchPrompt { ids, media: None }
    }
}

impl From<&MediaPrompt> for BatchPrompt {
    fn from(prompt: &MediaPrompt) -> Self {
        BatchPrompt {
            ids: prompt.ids.clone(),
            media: Some(Arc::new(MediaRows {
                key: prompt.key.clone(),
                start: prompt.start,
                chunks: Arc::clone(&prompt.chunks),
            })),
        }
    }
}

/// Encoded chunks with no file behind them: an image is known by its rows.
#[cfg(test)]
impl From<Arc<[Chunk]>> for BatchPrompt {
    fn from(chunks: Arc<[Chunk]>) -> Self {
        let mut key = PromptKey::default();
        for chunk in chunks.iter() {
            match chunk {
                Chunk::Text(ids) => key.push_tokens(ids.clone()),
                Chunk::Image(image) => {
                    let mut id = [0; 32];
                    for (b, v) in id.as_chunks_mut().0.iter_mut().zip(&image.data) {
                        *b = v.to_le_bytes();
                    }
                    key.push_image(frink_models::prefix_cache::ImageKey {
                        id: frink_models::ImageId(id),
                        part: 0,
                        nx: image.nx,
                        ny: image.ny,
                    });
                }
            }
        }
        BatchPrompt {
            ids: frink_models::mmproj::decode::text_tokens(&chunks),
            media: Some(Arc::new(MediaRows {
                key,
                start: Cursor::default(),
                chunks,
            })),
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
        match &self.media {
            Some(media) => media.key.rows(),
            None => CacheRows(self.ids.len()),
        }
    }

    /// Those rows as the prefix tree spells them.
    pub(super) fn stored_as(&self) -> Rows {
        match &self.media {
            Some(media) => Rows::from(&media.key),
            None => Rows::from(&self.ids),
        }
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

    pub(super) fn media(&self) -> Option<&Arc<MediaRows>> {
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
