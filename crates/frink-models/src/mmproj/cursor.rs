//! How far a prompt of text and images has got: the one cursor every
//! prefill of chunks moves, whether it runs to the end at once
//! ([`super::decode::eval_chunks`]) or a slice per scheduler tick
//! (`frink-server`'s batch scheduler).
//!
//! A token writes one cache row and takes one RoPE position. An image
//! does not: under M-RoPE its `nx * ny` rows advance the position by
//! `max(nx, ny)`. So the two counts are two types here
//! ([`CacheRows`], [`RopePos`]), and a cursor that has passed an image
//! cannot have one read where the other is meant without saying so.
//!
//! **Splitting.** Text and a causal image may be cut at any row: each
//! row attends to the rows before it, which are in the cache either way.
//! The rows of a [`RowAttention::NonCausal`] image attend to each other,
//! so cutting one changes what its early rows see. Such an image is cut
//! only where upstream cuts it, at `n_batch`
//! (`mtmd_helper_decode_image_chunk`), and never at a caller's budget.

use frink_core::cache::KvCache;

use super::decode::{image_backend_refusal, Chunk, ImageRows};
use crate::decoder::{EmbdPositions, RowAttention, RowLayout};
use crate::Decoder;

/// Rows of KV: what a cache holds, what a reservation covers, what a
/// truncation cuts to, and what a request is billed for.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct CacheRows(pub usize);

/// The RoPE position a row is rotated at. Never a count of rows.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord)]
pub struct RopePos(pub usize);

/// Where a sequence has got to: the rows it has written, and the
/// position its next token takes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Cursor {
    pub rows: CacheRows,
    pub next: RopePos,
}

impl Cursor {
    /// After `n` tokens and nothing else, where the two counts agree.
    pub fn after_text(n: usize) -> Self {
        Cursor {
            rows: CacheRows(n),
            next: RopePos(n),
        }
    }

    /// `n` more tokens: the one step that moves both counts alike.
    pub fn advance_tokens(&mut self, n: usize) {
        self.rows.0 += n;
        self.next.0 += n;
    }
}

/// What one forward of a prefill runs.
#[derive(Debug, PartialEq)]
pub enum Batch<'a> {
    /// Token ids, at [`Cursor::next`] on.
    Text(&'a [usize]),
    /// Rows of an image, for [`ChunkRun::decode_image`].
    Image(ImageSlice<'a>),
}

/// `len` rows of `image` from row `from`.
#[derive(Debug, PartialEq)]
pub struct ImageSlice<'a> {
    image: &'a ImageRows,
    from: usize,
    len: usize,
}

impl ImageSlice<'_> {
    pub fn rows(&self) -> usize {
        self.len
    }
}

/// A prefill of chunks in progress.
#[derive(Clone, Debug)]
pub struct ChunkRun {
    /// The chunk being run, and how many of its rows have been.
    chunk: usize,
    offset: usize,
    at: Cursor,
}

impl ChunkRun {
    /// From the first chunk, into caches standing at `at`.
    pub fn from_start(at: Cursor) -> Self {
        ChunkRun {
            chunk: 0,
            offset: 0,
            at,
        }
    }

    /// Past the rows the caches already hold, which stand at `at`: what a
    /// cached prefix leaves to run. `from` is where `chunks` starts, and
    /// not after it.
    pub fn past(chunks: &[Chunk], from: Cursor, at: Cursor) -> Self {
        let mut run = ChunkRun::from_start(at);
        run.offset = at.rows.0 - from.rows.0;
        while let Some(rows) = chunks.get(run.chunk).map(chunk_rows) {
            if run.offset < rows {
                break;
            }
            run.offset -= rows;
            run.chunk += 1;
        }
        run
    }

    /// Where the sequence stands. Inside an image, `next` is still the
    /// position the image starts at: no token goes there before it ends.
    pub fn at(&self) -> Cursor {
        self.at
    }

    /// The next forward: at most `budget` rows, except that a non-causal
    /// image gives whatever it has up to `n_batch` (the module note).
    /// `None` once every chunk has run.
    pub fn next<'a>(
        &self,
        chunks: &'a [Chunk],
        budget: usize,
        n_batch: usize,
    ) -> Option<Batch<'a>> {
        let mut from = self.offset;
        for chunk in &chunks[self.chunk.min(chunks.len())..] {
            match chunk {
                Chunk::Text(ids) if from < ids.len() => {
                    let end = ids.len().min(from.saturating_add(budget));
                    return Some(Batch::Text(&ids[from..end]));
                }
                Chunk::Image(image) if from < image.nx * image.ny => {
                    let most = match image.attention {
                        RowAttention::Causal => budget,
                        RowAttention::NonCausal => n_batch,
                    };
                    let len = most.min(image.nx * image.ny - from);
                    return Some(Batch::Image(ImageSlice { image, from, len }));
                }
                Chunk::Text(_) | Chunk::Image(_) => from = 0,
            }
        }
        None
    }

    /// Moves past `rows` rows of `chunks`, and any chunk that ends there.
    fn pass(&mut self, chunks: &[Chunk], rows: usize) {
        // An empty chunk gave no batch, so the one that did is after it.
        while chunk_rows(&chunks[self.chunk]) <= self.offset {
            self.chunk += 1;
            self.offset = 0;
        }
        self.offset += rows;
    }

    /// Records that the [`Batch::Text`] of `n` tokens has been decoded.
    pub fn text_decoded(&mut self, chunks: &[Chunk], n: usize) {
        self.pass(chunks, n);
        self.at.advance_tokens(n);
    }

    /// Decodes `slice` into `kv_caches` and moves past it: the one image
    /// step, `mtmd_helper_decode_image_chunk`'s body. Once the image's
    /// last row is in, the caches are told where the text resumes
    /// ([`KvCache::resume_at`]).
    ///
    /// `host_kv` leaves real rows in the host caches on a Metal build, as
    /// [`Decoder::forward_batch_last_host_kv`] does, for a caller that
    /// attends on the host afterwards.
    ///
    /// Refused on a build with the CUDA, ROCm or Vulkan backend compiled
    /// in ([`image_backend_refusal`]), and for rows that are not this
    /// model's width.
    pub fn decode_image(
        &mut self,
        decoder: &Decoder,
        chunks: &[Chunk],
        slice: ImageSlice<'_>,
        host_kv: bool,
        kv_caches: &mut [KvCache],
    ) -> Result<(), String> {
        if let Some(why) = image_backend_refusal() {
            return Err(why.into());
        }
        let ImageSlice { image, from, len } = slice;
        let n_rows = image.nx * image.ny;
        let spec = decoder.embedding_rows()?;
        let width = spec.width;
        if image.width != width || image.data.len() != n_rows * width {
            return Err(format!(
                "image rows of {} floats each ({} in all) for a text model whose embedding rows \
                 are {width} wide: the mmproj is not this model's",
                image.width,
                image.data.len()
            ));
        }
        let RopePos(p0) = self.at.next;
        let streams;
        let pos = match spec.layout {
            RowLayout::Mrope => {
                streams = image.positions(p0);
                EmbdPositions::Streams(&streams[from..from + len])
            }
            RowLayout::Text => EmbdPositions::Run(p0 + from),
        };
        let data = &image.data[from * width..(from + len) * width];
        if host_kv {
            decoder.forward_embd_batch_host_kv(data, pos, image.attention, kv_caches)?;
        } else {
            decoder.forward_embd_batch(data, pos, image.attention, kv_caches)?;
        }
        self.pass(chunks, len);
        self.at.rows.0 += len;
        if from + len == n_rows {
            self.at.next.0 += image.n_pos(spec.layout);
            for cache in kv_caches.iter_mut() {
                cache.resume_at(self.at.next.0);
            }
        }
        Ok(())
    }
}

fn chunk_rows(chunk: &Chunk) -> usize {
    match chunk {
        Chunk::Text(ids) => ids.len(),
        Chunk::Image(image) => image.nx * image.ny,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn image(attention: RowAttention) -> Chunk {
        Chunk::Image(ImageRows {
            data: vec![0.0; 12],
            width: 1,
            nx: 4,
            ny: 3,
            attention,
        })
    }

    /// The rows of every batch of `chunks`, moving the cursor by hand.
    fn batches(chunks: &[Chunk], budget: usize, n_batch: usize) -> Vec<(bool, usize)> {
        let mut run = ChunkRun::from_start(Cursor::default());
        let mut out = Vec::new();
        while let Some(batch) = run.next(chunks, budget, n_batch) {
            let (is_image, rows) = match batch {
                Batch::Text(ids) => (false, ids.len()),
                Batch::Image(slice) => (true, slice.rows()),
            };
            run.pass(chunks, rows);
            out.push((is_image, rows));
        }
        out
    }

    /// A causal image is cut at the budget and a non-causal one is not;
    /// no batch crosses from one chunk into the next, and an empty chunk
    /// gives none.
    ///
    /// Sabotage: give `NonCausal` the budget too; the second case splits.
    #[test]
    fn only_a_causal_image_is_cut_at_the_budget() {
        let text = |n: usize| Chunk::Text(vec![7; n]);
        let around = |attention| vec![text(0), text(3), image(attention), text(0), text(6)];
        assert_eq!(
            batches(&around(RowAttention::Causal), 5, 64),
            [
                (false, 3),
                (true, 5),
                (true, 5),
                (true, 2),
                (false, 5),
                (false, 1)
            ]
        );
        assert_eq!(
            batches(&around(RowAttention::NonCausal), 5, 64),
            [(false, 3), (true, 12), (false, 5), (false, 1)]
        );
        // Upstream's own cut still applies to it.
        assert_eq!(
            batches(&around(RowAttention::NonCausal), 5, 8)[1..3],
            [(true, 8), (true, 4)]
        );
    }

    #[test]
    fn a_cached_text_prefix_is_not_run_again() {
        let chunks = [Chunk::Text(vec![1, 2, 3, 4])];
        let run = ChunkRun::past(&chunks, Cursor::default(), Cursor::after_text(3));
        assert_eq!(run.at(), Cursor::after_text(3));
        assert_eq!(run.next(&chunks, 8, 8), Some(Batch::Text(&[4])));
    }

    /// A prefix may end at an image or past several chunks, and the run
    /// goes on from there at the position the caller names.
    ///
    /// Sabotage: leave `run.chunk` at 0 in `past`; red.
    #[test]
    fn a_cached_prefix_may_hold_images() {
        let chunks = [
            Chunk::Text(vec![1, 2, 3]),
            image(RowAttention::Causal),
            Chunk::Text(vec![4, 5]),
        ];
        let at = |rows| Cursor {
            rows: CacheRows(rows),
            next: RopePos(rows.min(7)),
        };
        let mut run = ChunkRun::past(&chunks, Cursor::default(), at(3));
        assert!(matches!(run.next(&chunks, 64, 64), Some(Batch::Image(s)) if s.rows() == 12));
        run.pass(&chunks, 12);
        assert_eq!(run.next(&chunks, 64, 64), Some(Batch::Text(&[4, 5])));
        let run = ChunkRun::past(&chunks, Cursor::default(), at(16));
        assert_eq!(run.at(), at(16));
        assert_eq!(run.next(&chunks, 64, 64), Some(Batch::Text(&[5])));
        assert_eq!(
            ChunkRun::past(&chunks, Cursor::default(), at(17)).next(&chunks, 64, 64),
            None
        );
        // The same place in the chunks after the image.
        let run = ChunkRun::past(&chunks[2..], at(15), at(16));
        assert_eq!(run.next(&chunks[2..], 64, 64), Some(Batch::Text(&[5])));
    }
}
