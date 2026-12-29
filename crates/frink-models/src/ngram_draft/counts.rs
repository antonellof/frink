//! `ngram-cache` (`common/ngram-cache.cpp`): how often each token followed
//! each run of one to four tokens in this request, longest run first.

use std::collections::HashMap;

/// `LLAMA_NGRAM_MAX`.
const LONGEST: usize = 4;
/// Tokens in a draft (`create_state_ngram_cache`).
pub(super) const N_DRAFT: usize = 8;
/// By the run's length: how many followers must have been seen, and the
/// share the most frequent must have (`draft_min_*_lax`).
const MIN_SEEN: [u32; LONGEST] = [2, 2, 1, 1];
const MIN_PERCENT: [u32; LONGEST] = [66, 50, 50, 50];

/// Followers of a run in the order they were first seen, with their counts.
type Followers = Vec<(usize, u32)>;

#[derive(Debug, Clone, Default)]
pub(super) struct Counts {
    /// By length less one. A key is the run, padded with zeros.
    runs: [HashMap<[usize; LONGEST], Followers>; LONGEST],
    counted_to: usize,
}

fn key(run: &[usize]) -> [usize; LONGEST] {
    let mut key = [0; LONGEST];
    key[..run.len()].copy_from_slice(run);
    key
}

impl Counts {
    pub(super) fn draft(&mut self, history: &[usize]) -> Vec<usize> {
        self.count(history);
        if history.len() < 2 {
            return Vec::new();
        }
        let mut tail = history[history.len().saturating_sub(LONGEST)..].to_vec();
        let mut draft = Vec::with_capacity(N_DRAFT);
        while draft.len() < N_DRAFT {
            let Some(next) = self.next(&tail) else {
                break;
            };
            draft.push(next);
            tail.push(next);
        }
        draft
    }

    fn count(&mut self, history: &[usize]) {
        for len in 1..=LONGEST {
            for i in self.counted_to.max(len)..history.len() {
                let run = key(&history[i - len..i]);
                let followers = self.runs[len - 1].entry(run).or_default();
                match followers.iter_mut().find(|(t, _)| *t == history[i]) {
                    Some((_, seen)) => *seen += 1,
                    None => followers.push((history[i], 1)),
                }
            }
        }
        self.counted_to = history.len();
    }

    /// The most frequent follower of the longest run that is sure enough of
    /// it.
    fn next(&self, tail: &[usize]) -> Option<usize> {
        (1..=LONGEST.min(tail.len())).rev().find_map(|len| {
            let followers = self.runs[len - 1].get(&key(&tail[tail.len() - len..]))?;
            let all: u32 = followers.iter().map(|(_, seen)| seen).sum();
            // The first of equals: `max_by_key` would take the last.
            let (token, most) =
                followers
                    .iter()
                    .copied()
                    .reduce(|best, f| if f.1 > best.1 { f } else { best })?;
            (all >= MIN_SEEN[len - 1] && 100 * most >= MIN_PERCENT[len - 1] * all).then_some(token)
        })
    }
}
