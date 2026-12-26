//! GQA attention over a [`PagedKvStore`] block table.

use super::*;
use crate::cache::PagedKvStore;
use head_runs::PagedRows;

/// Same math as `causal_gqa_attention`, but K/V positions are read
/// through a `PagedKvStore` block table instead of one contiguous
/// slice: position `t` lives in block `block_table[t / block_size]`
/// at offset `t % block_size`, so blocks need not be physically
/// adjacent or in order. Must match `causal_gqa_attention` given the
/// same logical K/V contents (float noise only) — the block table is a
/// storage-layout detail, not a math change.
pub fn causal_gqa_attention_paged(
    q: &[f32],
    store: &PagedKvStore,
    block_table: &[usize],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
) -> Vec<f32> {
    causal_gqa_attention_paged_sinks(
        q,
        store,
        block_table,
        n_heads,
        n_kv_heads,
        head_dim,
        seq_len,
        None,
        None,
        Score::per_head_width(None),
        None,
        AttnGraph::Flash,
    )
}

/// [`causal_gqa_attention_paged`] with per-head attention sinks and an
/// optional sliding window: the paged twin of
/// [`causal_gqa_attention_sinks`].
///
/// # Why this had to exist before the paged path could serve anything
///
/// `causal_gqa_attention_paged` had neither term, and
/// `Decoder::forward_token_paged` therefore refused gpt-oss with an
/// assert rather than answer it differently from the contiguous path.
/// That assert was the right call and a dead end: a sliding-window or
/// sink-carrying model could never move onto paged KV, and paged KV is
/// what a radix prefix cache hands back page indices for. So this is a
/// correctness item before it is a caching one.
///
/// # Bit-identity is by construction, not by tolerance
///
/// Both this and the contiguous kernel funnel the same `(k, v)` rows,
/// in the same order, through the same [`attend_in_head_runs`] with
/// the same scale and the same sink. Nothing is re-associated and no
/// sum is reordered, so the results are bit-identical rather than
/// close -- which is the only useful bar here, since the whole point is
/// that moving a model onto paged KV must not change its distribution.
/// The tests assert exact equality.
///
/// `sinks` is `None` for a model that ships none, which is the ordinary
/// case; `window` is `Some(w)` for a sliding-window layer and `None`
/// for full causal. `attn_softcap` is carried too, so this one entry
/// point can mirror every arm of the contiguous dispatch: a softcapped
/// model moved onto paged KV without it would differ silently, which is
/// the same class of bug this function exists to close.
#[allow(clippy::too_many_arguments)]
pub fn causal_gqa_attention_paged_sinks(
    q: &[f32],
    store: &PagedKvStore,
    block_table: &[usize],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    window: Option<usize>,
    sinks: Option<&[f32]>,
    score: Score,
    alibi: Option<&[f32]>,
    graph: AttnGraph,
) -> Vec<f32> {
    let group_size = (n_heads / n_kv_heads.max(1)).max(1);
    paged_sinks_in_runs(
        q,
        store,
        block_table,
        n_heads,
        n_kv_heads,
        head_dim,
        seq_len,
        window,
        sinks,
        score,
        alibi,
        // The whole group per run, one read of each row for all of it,
        // on this thread: see `Spread::ThisThread`.
        group_size,
        graph,
    )
}

/// [`causal_gqa_attention_paged_sinks`] with the run length explicit:
/// each task attends `per_task` query heads (a divisor of the GQA group
/// size) off one read of each K/V row. Split out so the tests can pin
/// every run length rather than whichever this host's thread count
/// picks.
#[allow(clippy::too_many_arguments)]
pub(super) fn paged_sinks_in_runs(
    q: &[f32],
    store: &PagedKvStore,
    block_table: &[usize],
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    seq_len: usize,
    window: Option<usize>,
    sinks: Option<&[f32]>,
    score: Score,
    alibi: Option<&[f32]>,
    per_task: usize,
    graph: AttnGraph,
) -> Vec<f32> {
    assert_eq!(q.len(), n_heads * head_dim);
    if let Some(slopes) = alibi {
        assert_eq!(slopes.len(), n_heads, "ALiBi slopes are per query head");
    }
    assert_eq!(
        head_dim,
        store.head_dim(),
        "the query's head width must be the store's K head width"
    );
    // The V head width is the store's own fact, not an argument: a
    // store built for a model is built at that model's widths
    // (`PagedKvStore::new_split`), and a kernel that took it separately
    // could be handed the K width for it -- which is what every arm did
    // before MiMo-V2 made the two differ.
    let v_head_dim = store.v_head_dim();
    let block_size = store.block_size();
    assert!(
        block_table.len() * block_size >= seq_len,
        "block table too short for seq_len"
    );
    if let Some(sinks) = sinks {
        assert_eq!(
            sinks.len(),
            n_heads,
            "attention sinks are per query head (llama.cpp `attn_sinks` is {{n_head}})"
        );
    }

    let group_size = n_heads / n_kv_heads.max(1);
    let scale = score.kq_scale(head_dim);
    let mut out = vec![0f32; n_heads * v_head_dim];
    // The query is the last cached position; a windowed layer sees only
    // the most recent `window` positions including its own. Identical
    // to the contiguous kernel's `start`, deliberately: a different
    // rounding here would silently shift which token a window drops.
    let start = match window {
        Some(w) => {
            assert!(w > 0, "window must be positive");
            seq_len.saturating_sub(w)
        }
        None => 0,
    };

    let rows = PagedRows {
        store,
        block_table,
        block_size,
        head_dim,
        v_head_dim,
    };
    let head = HeadTerms {
        q,
        head_dim,
        scale,
        attn_softcap: score.softcap,
        sinks,
        alibi,
        q_pos: seq_len as f32 - 1.0,
        bias: None,
    };
    attend_in_head_runs(
        &rows,
        &head,
        &mut out,
        group_size,
        v_head_dim,
        start..seq_len,
        per_task,
        Spread::ThisThread,
        graph,
    );
    out
}
