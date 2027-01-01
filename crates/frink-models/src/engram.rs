//! Engram (`engram_hash`, `build_engram`, `deepseek41.cpp`): on a few
//! layers, what a hashed n-gram table holds for the last tokens is added
//! to the residual streams, gated by how well it matches each of them.
//!
//! The table stays on disk ([`RowTable`]).

pub(crate) mod load;

use frink_core::ggml_f32::vec_sum;
use frink_core::matmul::rms_scale;
use frink_core::weight_matrix::WeightMatrix;

use crate::models::deepseek4::graph::mul_mat;
use crate::models::deepseek4::hc::{sigmoid, HC_MULT};
use crate::row_table::RowTable;

/// The n-gram hash: `ple.*` and `engram.*`, one set of multipliers and
/// buckets per Engram layer, back to back.
#[derive(Clone, Debug)]
pub struct Hash {
    pub n_gram: usize,
    pub heads_per_ngram: usize,
    /// `[module][n_gram]`.
    pub multipliers: Vec<u64>,
    /// `[module][column]`: rows per bucket range, and the range's first
    /// row in the table.
    pub buckets: Vec<u32>,
    pub offsets: Vec<u32>,
    /// `engram.token_map`: a token's id in the hashed vocabulary.
    pub token_map: Vec<i32>,
    pub pad_id: usize,
}

impl Hash {
    /// Table rows per token and module: every order from 2 to `n_gram`,
    /// `heads_per_ngram` times.
    pub fn columns(&self) -> usize {
        self.n_gram.saturating_sub(1) * self.heads_per_ngram
    }

    /// Rows the table must have.
    pub fn n_rows(&self) -> usize {
        let ends = self.offsets.iter().zip(&self.buckets);
        ends.map(|(&o, &b)| o as usize + b as usize)
            .max()
            .unwrap_or(0)
    }

    /// The table rows of the token at the end of `history` (the tokens up
    /// to and including it; only the last `n_gram` are read) for `module`.
    ///
    /// A place before the sequence's start, or a token outside the map,
    /// is dead: it and every older place hash as the pad token.
    pub fn rows(&self, module: usize, history: &[usize], out: &mut Vec<u32>) {
        let pad = i64::from(self.token_map[self.pad_id]);
        let compressed = |t: usize| self.token_map.get(t).map(|&c| i64::from(c));
        let mut alive = true;
        let mut token = |back: usize| {
            let t = history.len().checked_sub(back + 1).map(|at| history[at]);
            let c = t.and_then(compressed).filter(|&c| c != -1);
            alive &= c.is_some();
            c.filter(|_| alive).unwrap_or(pad) as u64
        };
        let mult = &self.multipliers[module * self.n_gram..][..self.n_gram];
        let first = module * self.columns();
        let mut rolling = token(0).wrapping_mul(mult[0]);
        for (order, &m) in mult.iter().enumerate().skip(1) {
            rolling ^= token(order).wrapping_mul(m);
            for head in 0..self.heads_per_ngram {
                let column = first + (order - 1) * self.heads_per_ngram + head;
                let row = rolling % u64::from(self.buckets[column]);
                out.push(row as u32 + self.offsets[column]);
            }
        }
    }
}

/// One Engram layer's weights.
pub struct Site {
    pub layer: usize,
    /// `engram_kv`: the rows to one key per stream, then one value.
    pub kv: WeightMatrix,
    /// `engram_gate`, `[HC_MULT, n_embd]`.
    pub gate: Vec<f32>,
}

/// `sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))`, 0 counting as
/// positive.
fn gate(dot: f32) -> f32 {
    let magnitude = dot.abs().max(1e-6).sqrt();
    sigmoid(magnitude * if dot < 0.0 { -1.0 } else { 1.0 })
}

impl Site {
    /// `build_engram` for `n` tokens: `rows` is what the table holds for
    /// them, `streams` their `[n, HC_MULT, n_embd]` residual.
    fn add(&self, rows: &[f32], streams: &mut [f32], n: usize, rms_eps: f32) {
        let d = streams.len() / n / HC_MULT;
        let scale = 1.0 / (d as f32).sqrt();
        let kv = mul_mat(&self.kv, rows, n);
        for (streams, kv) in streams
            .chunks_exact_mut(HC_MULT * d)
            .zip(kv.chunks_exact((HC_MULT + 1) * d))
        {
            let (keys, value) = kv.split_at(HC_MULT * d);
            for ((x, key), weight) in streams
                .chunks_exact_mut(d)
                .zip(keys.chunks_exact(d))
                .zip(self.gate.chunks_exact(d))
            {
                let (sx, sk) = (rms_scale(x, rms_eps), rms_scale(key, rms_eps));
                let products: Vec<f32> = x
                    .iter()
                    .zip(key)
                    .zip(weight)
                    .map(|((x, k), w)| (x * sx) * (k * sk) * w)
                    .collect();
                let g = gate(vec_sum(&products) * scale);
                for (x, v) in x.iter_mut().zip(value) {
                    *x += v * g;
                }
            }
        }
    }
}

/// The Engram layers of a file.
pub struct Engram {
    pub hash: Hash,
    pub table: RowTable,
    /// In layer order: module `e` of the hash is `sites[e]`'s.
    pub sites: Vec<Site>,
}

impl Engram {
    /// How many tokens before a batch its hashes read.
    pub fn reach(&self) -> usize {
        self.hash.n_gram - 1
    }

    /// What the table holds for the last `n` tokens of `history`, per
    /// site: one gather for the whole ubatch, before its first layer.
    pub fn lookup(&self, history: &[usize], n: usize) -> Vec<Vec<f32>> {
        let mut ids = Vec::new();
        for module in 0..self.sites.len() {
            for end in history.len() - n + 1..=history.len() {
                self.hash.rows(module, &history[..end], &mut ids);
            }
        }
        let rows = self.table.gather(&ids);
        let each = n * self.hash.columns() * self.table.width;
        rows.chunks_exact(each).map(<[f32]>::to_vec).collect()
    }

    /// Adds `found` (from [`Self::lookup`]) to the streams in front of
    /// layer `il`, if it is an Engram layer.
    pub fn add(&self, il: usize, found: &[Vec<f32>], streams: &mut [f32], n: usize, rms_eps: f32) {
        if let Some(e) = self.sites.iter().position(|s| s.layer == il) {
            self.sites[e].add(&found[e], streams, n, rms_eps);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn hash() -> Hash {
        Hash {
            n_gram: 3,
            heads_per_ngram: 2,
            multipliers: vec![3, 5, 7, (1 << 61) + 1, (1 << 62) + 3, 11],
            buckets: vec![101, 103, 107, 109, 113, 127, 131, 137],
            offsets: vec![0, 101, 204, 311, 420, 533, 660, 791],
            token_map: vec![4, 9, 2, 6, 9, -1],
            pad_id: 2,
        }
    }

    fn rows(module: usize, history: &[usize]) -> Vec<u32> {
        let mut out = Vec::new();
        hash().rows(module, history, &mut out);
        out
    }

    /// Written out by hand: token `3` after `1` after `0`, mapped to 6, 9
    /// and 4.
    #[test]
    fn a_row_is_the_rolling_hash_in_its_own_bucket_range() {
        let two = (6 * 3) ^ (9 * 5);
        let three = two ^ (4 * 7);
        assert_eq!(
            rows(0, &[0, 1, 3]),
            [
                two % 101,
                101 + two % 103,
                204 + three % 107,
                311 + three % 109
            ]
            .map(|r: u32| r)
        );
        // The second module's products wrap past 64 bits.
        let two = 6u64.wrapping_mul((1 << 61) + 1) ^ 9u64.wrapping_mul((1 << 62) + 3);
        assert_eq!(rows(1, &[0, 1, 3])[0], 420 + (two % 113) as u32);
    }

    /// A dead place pads itself and everything older, even a live token;
    /// tokens the map sends to one id are one token.
    #[test]
    fn a_dead_token_blocks_every_older_one() {
        let pad = 2;
        assert_eq!(rows(0, &[3]), rows(0, &[pad, pad, 3]), "before the start");
        for dead in [5, 6, 999] {
            assert_eq!(rows(0, &[0, dead, 3]), rows(0, &[pad, pad, 3]));
            assert_eq!(rows(0, &[0, 1, dead]), rows(0, &[pad, pad, pad]));
        }
        assert_ne!(rows(0, &[0, 1, 3]), rows(0, &[pad, 1, 3]));
        assert_eq!(rows(0, &[0, 1, 3]), rows(0, &[0, 4, 3]));
        // Only the last `n_gram` tokens count.
        assert_eq!(rows(1, &[2, 0, 1, 3]), rows(1, &[0, 1, 3]));
    }

    #[test]
    fn the_gate_is_a_half_at_zero_and_monotonic_in_its_sign() {
        assert_eq!(gate(0.0), sigmoid(1e-3));
        assert_eq!(gate(4.0), sigmoid(2.0));
        assert_eq!(gate(-4.0), sigmoid(-2.0));
        assert!(gate(-1e-9) < 0.5 && gate(1e-9) > 0.5);
    }
}
