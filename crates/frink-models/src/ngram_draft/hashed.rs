//! `ngram-mod` (`common/ngram-mod.cpp` and its driver in
//! `common/speculative.cpp`): one table, from the hash of `n_match` tokens
//! to the token that followed them last.
//!
//! The table does not hold the tokens it was asked for, so a collision
//! drafts nonsense, which costs a verify step. All requests share it, so an
//! answer can draft from another's prompt.

use super::ModSizes;

/// Entries, 16 MiB of them.
const ENTRIES: usize = 4 * 1024 * 1024;
const EMPTY: u32 = u32::MAX;
/// New tokens a request waits for before adding them.
const CHUNK: usize = 32;
/// Drafts in a row of which less than a quarter was kept, after which the
/// table starts over.
const BAD_DRAFTS: usize = 5;

#[derive(Debug)]
pub(super) struct HashedTable {
    n: usize,
    entries: Vec<u32>,
    used: usize,
}

impl HashedTable {
    pub(super) fn new(n_match: usize) -> Self {
        Self::with_entries(n_match, ENTRIES)
    }

    pub(super) fn with_entries(n: usize, entries: usize) -> Self {
        HashedTable {
            n,
            entries: vec![EMPTY; entries],
            used: 0,
        }
    }

    fn place(&self, key: impl Iterator<Item = usize>) -> usize {
        let hash = key.fold(0u64, |hash, t| {
            hash.wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(t as u64)
        });
        (hash % self.entries.len() as u64) as usize
    }

    /// Every key of `tokens` that starts in `from..to`, with its follower.
    fn add(&mut self, tokens: &[usize], from: usize, to: usize) {
        for i in from..to {
            let at = self.place(tokens[i..i + self.n].iter().copied());
            self.used += usize::from(self.entries[at] == EMPTY);
            self.entries[at] = tokens[i + self.n] as u32;
        }
    }

    fn reset(&mut self) {
        self.entries.fill(EMPTY);
        self.used = 0;
    }

    #[cfg(test)]
    pub(super) fn used(&self) -> usize {
        self.used
    }
}

#[derive(Debug, Clone)]
pub(super) struct HashedDrafter {
    sizes: ModSizes,
    /// Where the next key to add starts.
    added_to: usize,
    drafted: usize,
    bad: usize,
}

impl HashedDrafter {
    pub(super) fn begin(sizes: ModSizes, table: &mut HashedTable, prompt: &[usize]) -> Self {
        let added_to = prompt.len().saturating_sub(table.n);
        table.add(prompt, 0, added_to);
        // More than a quarter full collides too often.
        if prompt.len() >= table.n && table.used * 4 > table.entries.len() {
            table.reset();
        }
        HashedDrafter {
            sizes,
            added_to,
            drafted: 0,
            bad: 0,
        }
    }

    /// `before` is the history without its newest token.
    pub(super) fn draft(
        &mut self,
        table: &mut HashedTable,
        before: &[usize],
        newest: usize,
    ) -> Vec<usize> {
        self.drafted = 0;
        let n = table.n;
        if before.len() < n {
            return Vec::new();
        }
        if self.added_to + CHUNK < before.len() {
            table.add(before, self.added_to, before.len() - n);
            self.added_to = before.len() - n;
        }
        // The key, then the draft: each token drafted is part of the next
        // key.
        let mut tokens = before[before.len() + 1 - n..].to_vec();
        tokens.push(newest);
        for i in 0..self.sizes.n_max {
            let next = table.entries[table.place(tokens[i..].iter().copied())];
            if next == EMPTY {
                if i < self.sizes.n_min {
                    return Vec::new();
                }
                break;
            }
            tokens.push(next as usize);
        }
        let draft = tokens.split_off(n);
        self.drafted = draft.len();
        draft
    }

    pub(super) fn accepted(&mut self, table: &mut HashedTable, agreed: usize) {
        if self.drafted == 0 {
            return;
        }
        if agreed * 4 >= self.drafted {
            self.bad = 0;
            return;
        }
        self.bad += 1;
        if self.bad >= BAD_DRAFTS {
            table.reset();
            self.bad = 0;
            self.added_to = 0;
        }
    }
}
