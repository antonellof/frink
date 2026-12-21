//! Admission on the KV block pool (`FRINK_KV_POOL_BLOCKS`): what one
//! request reserves, the refusal for one no pool size could hold, and
//! the bounded wait for blocks another request still holds.
//!
//! **A windowed layer reserves its window, not the sequence (#61).** A
//! pooled cache never grows mid-forward without asking the pool, and
//! `Decoder::forward_token` / `forward_batch` treat `KvCache::push` as
//! infallible, so every block a request will use is taken here, before
//! its first forward. A layer that keeps every row needs the whole
//! sequence. A layer that evicts behind its sliding window
//! (`FRINK_KV_WINDOW`, on by default) never holds more than
//! `KvWindow::peak_rows`: the prompt it is prefilled with, or the
//! window's drain cycle plus one speculative block, whichever is
//! larger. So that is what it reserves, and its blocks stop growing
//! with the answer, as llama.cpp's SWA cache is sized at the window
//! plus one batch rather than at the context
//! (`llama-kv-cache-iswa.cpp`). The numbers come from
//! `KvWindowPolicy::pooled_kv_rows`, which asks the same per-layer
//! predicate the decoder evicts by.
//!
//! Still the whole prompt: the private path forwards a prompt as one
//! batch and a layer evicts only after it, so a prompt longer than the
//! window is resident in full while it is attended over (#61's prompt
//! region).

use std::time::{Duration, Instant};

use frink_core::cache::{KvCache, KvPoolExhausted as CacheKvPoolExhausted};
use frink_models::{Ceiling, Decoder, KvShape};

use super::{DecodeError, KvPoolConfig, PagedKvConfig, PagedRoom};
use crate::budget::ContextCeiling;

/// Positions each layer cache of `decoder` reserves from the pool for
/// a request of `prompt` tokens that may run to `max_seq_len`.
pub(super) fn pooled_rows(decoder: &Decoder, prompt: usize, max_seq_len: usize) -> Vec<usize> {
    decoder
        .kv_window
        .pooled_kv_rows(&decoder.config, prompt, max_seq_len)
}

/// Pool blocks `rows` take: whole blocks per cache, and at least one,
/// as `KvCache::with_pool` acquires them.
fn blocks_for(rows: &[usize], block_size: usize) -> usize {
    rows.iter()
        .map(|r| r.div_ceil(block_size).max(1))
        .fold(0usize, usize::saturating_add)
}

/// Bytes the reservation `rows` stands for, priced at `shape`: every
/// position of `max_seq_len`, less what each evicting layer does not
/// reserve. Equal to `shape.kv_bytes_for_tokens(max_seq_len)` when no
/// layer evicts.
///
/// A difference rather than a sum over `rows`, because `rows` has one
/// entry per layer CACHE and `shape` charges only the layers that keep
/// rows (`KvShape::kv_layers`): a recurrent layer's cache reserves
/// blocks it never fills and costs no row bytes.
fn reserved_bytes(shape: &KvShape, rows: &[usize], max_seq_len: usize) -> u64 {
    let per_layer = shape.layout.elems_per_token_per_layer();
    let unreserved = rows
        .iter()
        .map(|&r| {
            let skipped = max_seq_len.saturating_sub(r) as u64;
            shape.elem.bytes_for(per_layer.saturating_mul(skipped))
        })
        .fold(0u64, u64::saturating_add);
    shape
        .kv_bytes_for_tokens(max_seq_len)
        .saturating_sub(unreserved)
}

/// What an idle server would say to a prompt of `prompt` cache rows: the
/// `max_tokens` the context ceiling leaves it, or why no wait would serve
/// it. Asked by `generate`, and for an image prompt before its images are
/// encoded too.
pub(crate) fn fitted_max_tokens(
    decoder: &Decoder,
    ceiling: Option<&ContextCeiling>,
    (pool, paged): (Option<&KvPoolConfig>, Option<&PagedKvConfig>),
    prompt: usize,
    max_tokens: usize,
) -> Result<usize, DecodeError> {
    let fitted = match ceiling {
        // `ContextCeiling::fit` is shared with the continuous batcher's
        // admission, so the two decode paths cannot answer the same
        // request differently.
        Some(ceiling) => ceiling.fit(prompt, max_tokens)?,
        None => max_tokens,
    };
    // Cannot exceed the ceiling when one exists. `checked_add` covers the
    // case where none does: an unbounded deployment must still not wrap
    // into a small number and pass every check below it.
    let Some(max_seq_len) = prompt.checked_add(fitted) else {
        return Err(DecodeError::KvBudgetExceeded {
            binding: Ceiling::ContextLength.code(),
            estimated_bytes: 0,
            limit_bytes: 0,
            positions: usize::MAX,
            positions_limit: usize::MAX,
            detail: format!(
                "prompt of {prompt} tokens plus max_tokens of {fitted} overflows the position \
                 counter, so this request cannot be served by any deployment"
            ),
        });
    };
    // A request whose worst case exceeds the *whole* pool is not a
    // request to retry: no amount of waiting frees blocks that do not
    // exist. Separated from `KvPoolExhausted` (503) for exactly the
    // reason the batch scheduler separates `kv_rejected_too_large` from
    // `queue_rejected` -- one says "come back later", the other says
    // "this will never work", and an operator sent to the wrong one
    // tunes the wrong knob.
    let refusal = pool
        .and_then(|p| pool_immovable_refusal(decoder, p, prompt, max_seq_len))
        .or_else(|| PagedRoom::of(decoder, paged?).refusal(prompt, max_seq_len, 1));
    match refusal {
        Some(refusal) => Err(refusal),
        None => Ok(fitted),
    }
}

/// The typed refusal for a request the KV pool can *never* satisfy, or
/// `None` when the pool could serve it once enough blocks come back.
///
/// A request holds one `KvCache` per layer and each reserves its
/// [`pooled_rows`] up front (see [`acquire_pooled_caches`]), rounded to
/// whole blocks. When their sum exceeds `KvBlockPool::total_blocks` the
/// request is refused by arithmetic rather than by exhaustion: an
/// *empty* pool would refuse it identically, which is precisely the
/// test for whether "retry shortly" is a true statement. Before this
/// existed, such a request slept through
/// `FRINK_KV_POOL_QUEUE_TIMEOUT_MS` and then got a 503 with a
/// `Retry-After` that could never come good.
///
/// Positions, not bytes, decide it: the pool's own ledger is in
/// positions and this must agree with the acquisition it is
/// predicting. The bytes in the refusal are that same reservation's
/// ([`reserved_bytes`]), so a window the pool does not reserve is not
/// charged either.
pub(super) fn pool_immovable_refusal(
    decoder: &Decoder,
    config: &KvPoolConfig,
    prompt: usize,
    max_seq_len: usize,
) -> Option<DecodeError> {
    let (block_size, total_blocks) = {
        let pool = config.pool.lock().unwrap_or_else(|p| p.into_inner());
        (pool.block_size(), pool.total_blocks())
    };
    // One cache per LAYER CACHE, the adapter switch's router layer
    // included (`ModelConfig::kv_layer_count`): what
    // `new_kv_caches_with_pool` leases.
    let n_caches = decoder.config.kv_layer_count();
    if block_size == 0 || n_caches == 0 {
        return None;
    }
    let rows_at = |len: usize| pooled_rows(decoder, prompt.min(len), len);
    let rows = rows_at(max_seq_len);
    let needed = blocks_for(&rows, block_size);
    if needed <= total_blocks {
        return None;
    }
    // The longest sequence the whole pool could ever reserve for, which
    // a window makes a search rather than a division: an evicting
    // layer's reservation stops growing at its peak. Non-decreasing in
    // the length, so a bisection finds it. Zero for a pool too small
    // for even one block per layer, which is an honest answer: such a
    // pool serves nothing.
    let (mut lo, mut hi) = (0usize, max_seq_len);
    while lo < hi {
        let mid = lo + (hi - lo).div_ceil(2);
        if blocks_for(&rows_at(mid), block_size) <= total_blocks {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let positions_limit = if blocks_for(&rows_at(lo), block_size) <= total_blocks {
        lo
    } else {
        0
    };
    let shape = KvShape::host(&decoder.config);
    Some(DecodeError::KvBudgetExceeded {
        binding: Ceiling::DeviceMemory.code(),
        estimated_bytes: reserved_bytes(&shape, &rows, max_seq_len),
        limit_bytes: reserved_bytes(&shape, &rows_at(positions_limit), positions_limit),
        positions: max_seq_len,
        positions_limit,
        detail: format!(
            "request needs {needed} KV pool blocks ({max_seq_len} token positions at \
             {block_size} per block, across {n_caches} layers) but the whole pool is \
             {total_blocks} blocks; an idle server would refuse it identically"
        ),
    })
}

/// Retries acquiring one `KvCache` per layer from `config.pool` until
/// either all of them succeed or `config.queue_wait` has elapsed since
/// the first attempt. Sleeping between attempts happens on whichever
/// thread calls this -- fine here since generation already runs on
/// tokio's blocking-thread pool (`spawn_blocking`), not an async
/// reactor thread that a `std::thread::sleep` would otherwise stall.
///
/// Each layer reserves its [`pooled_rows`] up front rather than growing
/// mid-decode. This isn't just an optimization:
/// `Decoder::forward_token`/`forward_batch` treat `KvCache::push` as
/// infallible, so a pooled cache that under-reserves at construction
/// and then fails to acquire another block later (because some other
/// request took the pool's remaining capacity in the meantime) would
/// panic mid-decode instead of failing this request cleanly at
/// admission time -- caught by a real panic during live testing before
/// this fix. That is also why a windowed layer reserves its PEAK, the
/// rows between a forward's pushes and its eviction, and not the rows
/// it rests at.
pub(super) fn acquire_pooled_caches(
    decoder: &Decoder,
    config: &KvPoolConfig,
    prompt: usize,
    max_seq_len: usize,
) -> Result<Vec<KvCache>, CacheKvPoolExhausted> {
    let rows = pooled_rows(decoder, prompt, max_seq_len);
    let deadline = Instant::now() + config.queue_wait;
    loop {
        let attempt = decoder.config.new_kv_caches_with_pool(&config.pool, &rows);
        let now = Instant::now();
        if attempt.is_ok() || now >= deadline {
            return attempt;
        }
        std::thread::sleep(Duration::from_millis(10).min(deadline - now));
    }
}

#[cfg(test)]
mod tests;
