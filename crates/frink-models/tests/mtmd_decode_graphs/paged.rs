//! The same goldens on the paged KV store: each batch of the prompt, an
//! image's too, through a contiguous copy of the pages
//! (`Decoder::on_contiguous_copy`), then the 32 tokens through the paged
//! row body, as `frink-server`'s batch scheduler runs them.

use super::*;
use frink_core::cache::{PagedKvCache, SharedPagedKv};
use frink_models::mmproj::cursor::{Batch, ChunkRun, Cursor};
use frink_models::mmproj::target::CachedDecoder;

/// No image of the goldens is a whole number of these.
const BLOCK: usize = 5;

pub struct Pages {
    store: SharedPagedKv,
    caches: Vec<PagedKvCache>,
}

impl Pages {
    pub fn new(decoder: &Decoder) -> Self {
        Pages {
            store: decoder.config.new_paged_kv(BLOCK, 256),
            caches: vec![PagedKvCache::new(); decoder.config.kv_layer_count()],
        }
    }

    pub fn eval(&mut self, decoder: &Decoder, chunks: &[Chunk], n_batch: usize) -> Evaluated {
        let mut run = ChunkRun::from_start(Cursor::default());
        let mut logits = Vec::new();
        while let Some(batch) = run.next(chunks, n_batch, n_batch) {
            match batch {
                Batch::Text(ids) => {
                    let pos = run.at().next.0;
                    logits = decoder
                        .forward_batch_last_paged(ids, pos, &mut self.caches, &self.store)
                        .unwrap();
                    run.text_decoded(chunks, ids.len());
                }
                Batch::Image(slice) => decoder
                    .on_contiguous_copy(slice.rows(), &mut self.caches, &self.store, |copy| {
                        let mut target = CachedDecoder {
                            decoder,
                            caches: copy,
                            host_kv: true,
                        };
                        run.decode_image(&mut target, chunks, slice)
                            .map_err(|e| Failed(e.to_string()))
                    })
                    .unwrap(),
            }
        }
        let at = run.at();
        for cache in &self.caches {
            assert_eq!(cache.seq_len(), at.rows.0);
            assert_eq!(cache.position_lag(), at.rows.0 - at.next.0);
        }
        Evaluated {
            logits,
            n_past: at.next.0,
        }
    }

    pub fn step(&mut self, decoder: &Decoder, token: usize, pos: usize) -> Vec<f32> {
        decoder
            .forward_token_paged(token, pos, &mut self.caches, &self.store)
            .unwrap()
    }
}

#[derive(Debug)]
struct Failed(#[allow(dead_code)] String);

impl From<frink_core::cache::PagedStoreExhausted> for Failed {
    fn from(e: frink_core::cache::PagedStoreExhausted) -> Self {
        Failed(e.to_string())
    }
}

/// Sabotage: scatter one row fewer in `PagedKvCache::append_from`, or
/// leave its `lag` behind; red.
#[test]
fn every_golden_decodes_the_same_on_pages() {
    let pages = Serve {
        decode: Decode::Paged,
        ..HOST
    };
    for (name, mmproj, text, images) in GOLDENS {
        check_run(name, mmproj, text, images, TOL, pages);
    }
}
