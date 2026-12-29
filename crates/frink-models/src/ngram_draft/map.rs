//! `ngram-map-k` and `ngram-map-k4v` (`common/ngram-map.cpp`): keys of `n`
//! tokens, remembered with what followed them.
//!
//! `ngram-map-k` drafts what followed the key's last occurrence, as many
//! tokens as were kept of the key's last draft. `ngram-map-k4v` counts up to
//! four continuations of a key, and drafts only when one of them is at least
//! twice as frequent as the others together.
//!
//! llama.cpp also repairs a map whose history was cut, between two requests
//! of a slot. A map here lives for one request, whose history only grows.

use super::MapSizes;

/// Continuations kept for a key (`COMMON_NGRAM_MAX_VALUES`).
const VALUES: usize = 4;
/// `COMMON_NGRAM_MAX_VALUE_COUNT`.
const MAX_COUNT: u16 = 16380;
/// Places in the index from a key's hash to where it stands
/// (`COMMON_NGRAM_HASH_MAP_SIZE`).
const INDEX: usize = 262_144;

#[derive(Debug, Clone, Copy)]
struct Value {
    /// Where the continuation starts; 0 is an empty place.
    at: usize,
    seen: u16,
    /// Tokens kept of its last draft.
    kept: usize,
}

#[derive(Debug, Clone)]
struct Key {
    at: usize,
    /// How far its continuations are counted.
    counted_to: usize,
    hits: u16,
    values: [Value; VALUES],
}

#[derive(Debug, Clone)]
pub(super) struct NgramMap {
    sizes: MapSizes,
    /// `ngram-map-k`: no continuations are counted.
    key_only: bool,
    keys: Vec<Key>,
    /// From a key's hash to a place it stood at, 0 for none.
    index: Vec<u32>,
    /// The last place in `index`.
    indexed_to: usize,
    prompt_len: usize,
    /// The key and continuation of the last draft.
    last: Option<(usize, usize)>,
}

/// `common_ngram_map_hash`, reduced to a place in the index.
fn place(tokens: &[usize]) -> usize {
    let hash = tokens.iter().fold(0u32, |hash, &t| {
        hash.wrapping_mul(2_654_435_761).wrapping_add(t as u32)
    });
    hash as usize % INDEX
}

impl NgramMap {
    pub(super) fn begin(sizes: MapSizes, key_only: bool, prompt_len: usize) -> Self {
        NgramMap {
            sizes,
            key_only,
            keys: Vec::new(),
            index: vec![0; INDEX],
            indexed_to: 0,
            prompt_len,
            last: None,
        }
    }

    pub(super) fn draft(&mut self, history: &[usize]) -> Vec<usize> {
        self.last = None;
        let MapSizes { n, m, min_hits } = self.sizes;
        let len = history.len() - 1;
        // The index holds 32-bit places.
        if len < 2 * n + m || u32::try_from(len).is_err() {
            return Vec::new();
        }
        let key = &history[len + 1 - n..];
        let found = self.find(history, key);
        self.index_up_to(history, len);
        let Some(at) = found else {
            return Vec::new();
        };

        let slot = match self
            .keys
            .iter()
            .position(|k| history[k.at..].starts_with(key))
        {
            Some(slot) => slot,
            None => {
                let empty = Value {
                    at: 0,
                    seen: 0,
                    kept: m,
                };
                self.keys.push(Key {
                    at,
                    counted_to: 0,
                    hits: 0,
                    values: [empty; VALUES],
                });
                self.keys.len() - 1
            }
        };
        let entry = &mut self.keys[slot];
        entry.hits = (entry.hits + 1).min(MAX_COUNT);

        let value = if self.key_only {
            0
        } else if entry.hits < min_hits {
            return Vec::new();
        } else {
            entry.count_to(at, history, key, m);
            match entry.dominant() {
                Some(value) => value,
                None => return Vec::new(),
            }
        };
        self.last = Some((slot, value));
        let drafted = m.min(entry.values[value].kept);
        history[at + n..][..drafted].to_vec()
    }

    /// The places a key may stand at and still be followed by `m` tokens,
    /// latest first: the prompt's before the answer's, which a later turn
    /// may not hold. Those up to `indexed_to` are the index's to answer.
    fn places(&self, len: usize) -> impl Iterator<Item = usize> {
        let span = self.sizes.n + self.sizes.m + 1;
        let floor = self.indexed_to;
        let prompt = self.prompt_len.saturating_sub(span);
        let answer = (self.prompt_len.max(floor) + 1..=len - span).rev();
        (floor + 1..=prompt).rev().chain(answer)
    }

    fn find(&self, history: &[usize], key: &[usize]) -> Option<usize> {
        let len = history.len() - 1;
        let indexed = self.index[place(key)] as usize;
        if indexed != 0
            && indexed < len - self.sizes.n - self.sizes.m - 1
            && history[indexed..].starts_with(key)
        {
            return Some(indexed);
        }
        self.places(len).find(|&j| history[j..].starts_with(key))
    }

    /// Adds the places since the last draft. The first key to take a place
    /// keeps it.
    fn index_up_to(&mut self, history: &[usize], len: usize) {
        for j in self.places(len) {
            let entry = &mut self.index[place(&history[j..j + self.sizes.n])];
            if *entry == 0 {
                *entry = j as u32;
            }
        }
        let last = len - self.sizes.n - self.sizes.m - 1;
        self.indexed_to = self.indexed_to.max(last);
    }

    pub(super) fn accepted(&mut self, agreed: usize) {
        if let Some((key, value)) = self.last {
            self.keys[key].values[value].kept = agreed;
        }
    }
}

impl Key {
    /// Counts what followed the key at every place up to `to`. A fifth
    /// continuation is not counted.
    fn count_to(&mut self, to: usize, history: &[usize], key: &[usize], m: usize) {
        for i in self.counted_to..=to {
            if !history[i..].starts_with(key) {
                continue;
            }
            let start = i + key.len();
            let follows = &history[start..start + m];
            let slot = self
                .values
                .iter()
                .position(|v| v.at == 0 || &history[v.at..v.at + m] == follows);
            if let Some(slot) = slot {
                let value = &mut self.values[slot];
                if value.at == 0 {
                    *value = Value {
                        at: start,
                        seen: 0,
                        kept: m,
                    };
                }
                value.seen = (value.seen + 1).min(MAX_COUNT);
            }
        }
        self.counted_to = to;
    }

    fn dominant(&self) -> Option<usize> {
        let mut most = 0;
        for (slot, value) in self.values.iter().enumerate() {
            if value.seen > self.values[most].seen {
                most = slot;
            }
        }
        let all: u32 = self.values.iter().map(|v| u32::from(v.seen)).sum();
        let top = u32::from(self.values[most].seen);
        let others = all - top;
        (others == 0 || top >= 2 * others).then_some(most)
    }
}
