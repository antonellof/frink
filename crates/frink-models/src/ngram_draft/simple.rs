//! `ngram-simple`: what followed the newest tokens the last time they came
//! up (`common_ngram_simple_draft`).

use super::MapSizes;

pub(super) fn draft(MapSizes { n, m, .. }: MapSizes, history: &[usize]) -> Vec<usize> {
    // Counted without the newest token, as every length here.
    let len = history.len() - 1;
    if len <= n + m + 1 {
        return Vec::new();
    }
    let key = &history[len + 1 - n..];
    // Backwards from the first place that is not the key itself. Position 0
    // is never a match, as in llama.cpp.
    let Some(at) = (1..len - n).rev().find(|&j| history[j..].starts_with(key)) else {
        return Vec::new();
    };
    // The newest token is not among those copied, and fewer than `n` are
    // not worth a draft.
    let copied = m.min(len - (at + n));
    if copied < n {
        return Vec::new();
    }
    history[at + n..][..copied].to_vec()
}
