//! Engram: on a few layers, what a hashed n-gram table holds for the last
//! tokens is added to the residual streams, gated by how well it matches
//! each of them. `engram_hash` and `build_engram` of `deepseek41.cpp` and of
//! `hy-v4-flash.cpp`, which differ in
//!
//! | | DeepSeek-V4.1 | Hy4 Flash |
//! |---|---|---|
//! | what a dead place does to the hash | [`Dead::WithOlder`] | [`Dead::Alone`] |
//! | what is added | [`Delta::Value`] | [`Delta::Scaled`] |
//! | the epsilon of the norms | the model's | [`FLT_EPSILON`](f32::EPSILON) |
//! | the streams | 4 | the file's count |
//!
//! The table stays on disk ([`RowTable`]).

pub(crate) mod load;

use std::borrow::Cow;
use std::sync::Arc;

use frink_core::ggml_f32::vec_sum;
use frink_core::matmul::rms_scale;
use frink_core::weight_matrix::WeightMatrix;

use crate::models::deepseek4::graph::mul_mat;
use crate::models::deepseek4::hc::sigmoid;
use crate::row_table::RowTable;

/// What a place without an id in the hashed vocabulary does to an n-gram:
/// one before the sequence's start, a token past the end of the map, or one
/// that the map sends to -1. It hashes as the pad token either way.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dead {
    /// So does every older place (`deepseek41.cpp`):
    /// `blocked = blocked || c == DSV41_ENGRAM_DEAD;`
    WithOlder,
    /// No other place does (`hy-v4-flash.cpp:376-379`):
    /// `toks[s] = c == HY_V4_FLASH_ENGRAM_DEAD ? pad : c;`
    Alone,
}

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
    pub dead: Dead,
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

    /// `token`'s id in the hashed vocabulary, `None` for a dead one.
    fn id(&self, token: usize) -> Option<i64> {
        let id = self.token_map.get(token).map(|&c| i64::from(c));
        id.filter(|&c| c != -1)
    }

    /// The table rows of the token at the end of `history` (the tokens up
    /// to and including it; only the last `n_gram` are read) for `module`.
    pub fn rows(&self, module: usize, history: &[usize], out: &mut Vec<u32>) {
        let pad = i64::from(self.token_map[self.pad_id]);
        let mut blocked = false;
        let mut token = |back: usize| {
            let t = history.len().checked_sub(back + 1).map(|at| history[at]);
            let c = t.and_then(|t| self.id(t));
            blocked |= c.is_none() && self.dead == Dead::WithOlder;
            c.filter(|_| !blocked).unwrap_or(pad) as u64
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

impl Hash {
    /// The table rows of `tokens`, which follow `history` and join it:
    /// `[module][token][column]`.
    fn batch(&self, history: &mut History, tokens: &[usize]) -> Vec<u32> {
        let (all, n) = (&mut history.0, tokens.len());
        all.extend_from_slice(tokens);
        let mut ids = Vec::new();
        for module in 0..self.multipliers.len() / self.n_gram {
            for end in all.len() - n + 1..=all.len() {
                self.rows(module, &all[..end], &mut ids);
            }
        }
        let old = all.len().saturating_sub(self.n_gram - 1);
        all.drain(..old);
        ids
    }
}

/// The last tokens of a sequence, as many as the hash of the next one reads.
///
/// It is not `Clone` and it cannot be cut back, because what came before
/// those tokens is gone: after a cut by one the oldest place of the next
/// n-gram would be missing, and would hash as the pad token without a word.
/// No engine with Engram shares, copies or rewinds a sequence today. One
/// that is given a prefix cache, a context shift or drafts has to bring the
/// tokens back from where it keeps them, or refuse a file with Engram.
#[derive(Debug, Default)]
pub struct History(Vec<usize>);

/// What a batch's hashes found.
pub struct Found {
    /// The table's rows, a site each.
    pub(crate) rows: Vec<Vec<f32>>,
    /// Token by token, whether it is without an id itself.
    pub(crate) dead: Vec<bool>,
}

/// What a site adds to a stream.
pub enum Delta {
    /// The value, times the stream's gate. A dead token adds the value of
    /// the pad token's n-gram.
    Value,
    /// See [`Scaled`].
    Scaled(Box<Scaled>),
}

/// Hy4 Flash's (`hy-v4-flash.cpp:508-563`): every row of the table is
/// normed, the projection has a bias, and the normed value is scaled by the
/// stream's gate and, channel by channel, by weights.
///
/// A dead token adds nothing. The comment over its hash says "only an
/// embedding position is invalid", but the code makes a token that the map
/// sends to -1 invalid too (`:374,388`):
/// `const bool dead = c == HY_V4_FLASH_ENGRAM_DEAD;` and
/// `valid[i*n_cols + col] = dead ? 0.0f : 1.0f;`. The code is followed.
pub struct Scaled {
    /// Values of one row of the table.
    pub width: usize,
    /// `engram_lookup_norm`, `[column][width]`: a weight for each channel of
    /// a normed row.
    pub lookup_norm: Arc<[f32]>,
    /// `engram_kv_b`, `[streams + 1, n_embd]`.
    pub bias: Arc<[f32]>,
    /// `engram_pre_gamma`, `[n_embd]`.
    pub gamma: Arc<[f32]>,
    /// `engram_hc_scale`, `[streams, n_embd]`: added to the gate.
    pub scale: Arc<[f32]>,
}

/// One Engram layer's weights.
pub struct Site {
    pub layer: usize,
    /// `engram_kv`: the rows to one key per stream, then one value.
    pub kv: WeightMatrix,
    /// `engram_gate`, `[streams, n_embd]`.
    pub gate: Arc<[f32]>,
    pub delta: Delta,
}

/// `sigmoid(copysign(sqrt(max(|dot|, 1e-6)), dot))`, 0 counting as
/// positive.
fn gate(dot: f32) -> f32 {
    let magnitude = dot.abs().max(1e-6).sqrt();
    sigmoid(magnitude * if dot < 0.0 { -1.0 } else { 1.0 })
}

impl Scaled {
    /// A token's rows of the table, normed.
    fn normed(&self, rows: &[f32], eps: f32) -> Vec<f32> {
        let weights = self.lookup_norm.chunks_exact(self.width);
        let rows = rows.chunks_exact(self.width).zip(weights);
        rows.flat_map(|(row, weight)| {
            let scale = rms_scale(row, eps);
            row.iter().zip(weight).map(move |(x, w)| x * scale * w)
        })
        .collect()
    }
}

impl Site {
    /// `build_engram` for a batch: `rows` is what the table holds for its
    /// tokens, `dead` says which have no id, `streams` is their
    /// `[n, count, n_embd]` residual.
    fn add(&self, rows: &[f32], dead: &[bool], streams: &mut [f32], eps: f32) {
        let n = dead.len();
        let all = streams.len() / n;
        // A key for each stream, and the value.
        let d = self.kv.rows() - all;
        let scale = 1.0 / (d as f32).sqrt();
        let rows = match &self.delta {
            Delta::Value => Cow::Borrowed(rows),
            Delta::Scaled(s) => {
                let tokens = rows.chunks_exact(rows.len() / n);
                Cow::Owned(tokens.flat_map(|rows| s.normed(rows, eps)).collect())
            }
        };
        let mut kv = mul_mat(&self.kv, &rows, n);
        let tokens = streams.chunks_exact_mut(all);
        for ((streams, kv), &dead) in tokens.zip(kv.chunks_exact_mut(all + d)).zip(dead) {
            match &self.delta {
                Delta::Value => {}
                Delta::Scaled(_) if dead => continue,
                Delta::Scaled(s) => kv.iter_mut().zip(&*s.bias).for_each(|(x, b)| *x += b),
            }
            let (keys, value) = kv.split_at_mut(all);
            if let Delta::Scaled(s) = &self.delta {
                let scale = rms_scale(value, eps);
                let by = value.iter_mut().zip(&*s.gamma);
                by.for_each(|(v, gamma)| *v = *v * scale * gamma);
            }
            for (i, ((x, key), weight)) in streams
                .chunks_exact_mut(d)
                .zip(keys.chunks_exact(d))
                .zip(self.gate.chunks_exact(d))
                .enumerate()
            {
                let (sx, sk) = (rms_scale(x, eps), rms_scale(key, eps));
                let products: Vec<f32> = x
                    .iter()
                    .zip(key)
                    .zip(weight)
                    .map(|((x, k), w)| (x * sx) * (k * sk) * w)
                    .collect();
                let g = gate(vec_sum(&products) * scale);
                match &self.delta {
                    Delta::Value => x.iter_mut().zip(&*value).for_each(|(x, v)| *x += v * g),
                    Delta::Scaled(s) => {
                        let by = value.iter().zip(&s.scale[i * d..]);
                        let by = x.iter_mut().zip(by);
                        by.for_each(|(x, (v, channel))| *x += v * (g + channel));
                    }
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
    /// Of every norm here.
    pub eps: f32,
}

impl Engram {
    /// What the table holds for `tokens`, which follow `history` and join
    /// it: one gather for the whole ubatch, before its first layer.
    pub fn lookup(&self, history: &mut History, tokens: &[usize]) -> Found {
        let rows = self.table.gather(&self.hash.batch(history, tokens));
        let each = tokens.len() * self.hash.columns() * self.table.width;
        Found {
            rows: rows.chunks_exact(each).map(<[f32]>::to_vec).collect(),
            dead: tokens.iter().map(|&t| self.hash.id(t).is_none()).collect(),
        }
    }

    /// Adds `found` to the streams in front of layer `il`, if it is an
    /// Engram layer.
    pub fn add(&self, il: usize, found: &Found, streams: &mut [f32]) {
        if let Some(e) = self.sites.iter().position(|s| s.layer == il) {
            self.sites[e].add(&found.rows[e], &found.dead, streams, self.eps);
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
            dead: Dead::WithOlder,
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

    /// A dead place pads itself and, in DeepSeek-V4.1, everything older,
    /// even a live token; tokens the map sends to one id are one token.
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

    /// In Hy4 Flash the other places of the n-gram keep their tokens.
    #[test]
    fn a_dead_token_alone_is_padded() {
        let alone = Hash {
            dead: Dead::Alone,
            ..hash()
        };
        let rows_of = |history: &[usize]| {
            let mut out = Vec::new();
            alone.rows(0, history, &mut out);
            out
        };
        let pad = 2;
        for dead in [5, 6, 999] {
            assert_eq!(rows_of(&[0, dead, 3]), rows_of(&[0, pad, 3]));
            assert_eq!(rows_of(&[0, 1, dead]), rows_of(&[0, 1, pad]));
            assert_ne!(rows_of(&[0, dead, 3]), rows(0, &[0, dead, 3]));
        }
        assert_eq!(rows_of(&[3]), rows_of(&[pad, pad, 3]), "before the start");
        assert_eq!(rows_of(&[0, 1, 3]), rows(0, &[0, 1, 3]), "all alive");
    }

    /// A batch may end anywhere in an n-gram, and be shorter than one.
    #[test]
    fn a_batch_boundary_inside_an_n_gram_changes_no_row() {
        let tokens = [0, 1, 5, 3, 4, 2, 0, 3, 1];
        for dead in [Dead::WithOlder, Dead::Alone] {
            let hash = Hash { dead, ..hash() };
            // Cut after token `i` where bit `i` is set: every split there is.
            let of = |cuts: u32| {
                let mut history = History::default();
                let mut by_token = vec![Vec::new(); tokens.len()];
                let mut from = 0;
                for to in 1..=tokens.len() {
                    if to < tokens.len() && cuts & (1 << (to - 1)) == 0 {
                        continue;
                    }
                    let ids = hash.batch(&mut history, &tokens[from..to]);
                    let rows = ids.chunks_exact(hash.columns());
                    for (i, rows) in rows.enumerate() {
                        by_token[from + i % (to - from)].extend_from_slice(rows);
                    }
                    from = to;
                }
                by_token
            };
            let whole = of(0);
            for cuts in 1..1 << (tokens.len() - 1) {
                assert_eq!(of(cuts), whole, "{dead:?}, cuts {cuts:b}");
            }
        }
    }

    /// One token, one stream of two channels and the value, by hand.
    #[test]
    fn a_scaled_value_is_normed_gated_and_offset() {
        // The key is the row, the value (3, 4) from the bias alone.
        let kv = vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let site = Site {
            layer: 0,
            kv: WeightMatrix::F32(frink_core::tensor::Tensor::new(kv, vec![4, 2])),
            gate: vec![2.0, 1.0].into(),
            delta: Delta::Scaled(Box::new(Scaled {
                width: 2,
                lookup_norm: vec![1.0, 2.0].into(),
                bias: vec![0.0, 0.0, 3.0, 4.0].into(),
                gamma: vec![0.5, 2.0].into(),
                scale: vec![0.25, -1.0].into(),
            })),
        };
        let rms = |x: [f64; 2]| ((x[0] * x[0] + x[1] * x[1]) / 2.0).sqrt();
        let (row, x) = ([0.001f32, -0.003], [1.0f32, -2.0]);
        let eps = f32::EPSILON;
        let of = |x: [f32; 2]| {
            let x = x.map(f64::from);
            let by = (rms(x).powi(2) + f64::from(eps)).sqrt();
            x.map(|v| v / by)
        };
        // A small row: the epsilon is a fortieth of its mean square.
        let normed = of(row);
        let key = of([normed[0] as f32, 2.0 * normed[1] as f32]);
        let q = of(x);
        let dot = (2.0 * q[0] * key[0] + q[1] * key[1]) / 2f64.sqrt();
        let g = f64::from(gate(dot as f32));
        let value = of([3.0, 4.0]);
        let want = [
            1.0 + value[0] * 0.5 * (g + 0.25),
            -2.0 + value[1] * 2.0 * (g - 1.0),
        ];
        let mut streams = x;
        site.add(&row, &[false], &mut streams, eps);
        for (got, want) in streams.iter().zip(want) {
            assert!((f64::from(*got) - want).abs() < 1e-6, "{got} for {want}");
        }
        let mut streams = x;
        site.add(&row, &[true], &mut streams, eps);
        assert_eq!(streams, x, "a dead token takes nothing");
    }

    #[test]
    fn the_gate_is_a_half_at_zero_and_monotonic_in_its_sign() {
        assert_eq!(gate(0.0), sigmoid(1e-3));
        assert_eq!(gate(4.0), sigmoid(2.0));
        assert_eq!(gate(-4.0), sigmoid(-2.0));
        assert!(gate(-1e-9) < 0.5 && gate(1e-9) > 0.5);
    }
}
