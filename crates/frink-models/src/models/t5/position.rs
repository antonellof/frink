//! T5's relative positions: the distance between two tokens picks a
//! bucket, and the bucket a bias per head (`build_pos_bias`,
//! `llama-graph.cpp:3358`).

use half::f16;

/// `llama_relative_position_bucket` (`llama-graph.cpp:5236`) for a key at
/// `key` and a query at `query`. Near distances have a bucket each, far
/// ones share them by their logarithm, up to 128. With `both_ways` half of
/// the buckets are for the keys after the query.
fn bucket(key: usize, query: usize, n_buckets: usize, both_ways: bool) -> usize {
    const MAX_DISTANCE: f64 = 128.0;
    let relative = key as i64 - query as i64;
    let (n_buckets, first, distance) = if both_ways {
        let half = n_buckets / 2;
        let after = if relative > 0 { half } else { 0 };
        (half, after, relative.unsigned_abs())
    } else {
        (n_buckets, 0, (-relative).max(0) as u64)
    };
    let max_exact = n_buckets / 2;
    let within = if distance < max_exact as u64 {
        distance as usize
    } else {
        // C++'s types: `logf` in f32, the quotient by `log` in f64, the
        // sum back in f32 for `floorf`.
        let ratio = (1.0 * distance as f64 / max_exact as f64) as f32;
        let far = f64::from(ratio.ln() * (n_buckets - max_exact) as f32)
            / (MAX_DISTANCE / max_exact as f64).ln();
        let bucket = ((max_exact as f64 + far) as f32).floor() as usize;
        bucket.min(n_buckets - 1)
    };
    first + within
}

/// `attn_rel_b`: a bias per head for each bucket.
pub struct RelativeBias {
    /// `[n_buckets, n_head]`.
    pub table: Vec<f32>,
    pub n_head: usize,
}

impl RelativeBias {
    fn n_buckets(&self) -> usize {
        self.table.len() / self.n_head
    }

    /// The bias of the query at `query` for the keys `0..n_keys`, a row
    /// per head. A decoder's query (`both_ways` false) does not see the
    /// keys after it, which the caller leaves out.
    ///
    /// `rounded` is for a context with flash attention: its mask is f16,
    /// and the bias is cast to the mask's type before it is added
    /// (`llama-graph.cpp:3590`).
    pub fn rows(&self, query: usize, n_keys: usize, both_ways: bool, rounded: bool) -> Vec<f32> {
        let mut out = vec![0.0; self.n_head * n_keys];
        for key in 0..n_keys {
            let b = bucket(key, query, self.n_buckets(), both_ways);
            for h in 0..self.n_head {
                let x = self.table[b * self.n_head + h];
                out[h * n_keys + key] = if rounded {
                    f16::from_f32(x).to_f32()
                } else {
                    x
                };
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const DISTANCES: [i64; 23] = [
        -300, -128, -127, -91, -64, -20, -17, -16, -9, -8, -3, -1, 0, 1, 3, 8, 9, 16, 20, 64, 91,
        127, 300,
    ];

    /// What `llama_relative_position_bucket` at the pin returns, compiled
    /// alone, for a key at each of the distances from its query.
    #[test]
    fn the_buckets_are_llama_cpps() {
        for (both_ways, n_buckets, want) in [
            (
                false,
                32,
                [
                    31, 31, 31, 29, 26, 17, 16, 16, 9, 8, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
            ),
            (
                false,
                8,
                [
                    7, 7, 7, 7, 7, 5, 5, 5, 4, 4, 3, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
            ),
            (
                true,
                32,
                [
                    15, 15, 15, 15, 14, 10, 10, 10, 8, 8, 3, 1, 0, 17, 19, 24, 24, 26, 26, 30, 31,
                    31, 31,
                ],
            ),
            (
                true,
                8,
                [
                    3, 3, 3, 3, 3, 3, 3, 3, 2, 2, 2, 1, 0, 5, 6, 6, 6, 7, 7, 7, 7, 7, 7,
                ],
            ),
        ] {
            let got = DISTANCES.map(|d| bucket((1000 + d) as usize, 1000, n_buckets, both_ways));
            assert_eq!(got, want, "both_ways {both_ways}, {n_buckets} buckets");
        }
    }

    #[test]
    fn a_context_with_flash_attention_rounds_the_bias() {
        let bias = RelativeBias {
            table: vec![0.1; 8 * 2],
            n_head: 2,
        };
        assert_eq!(bias.rows(1, 2, true, false), [0.1; 4]);
        assert_eq!(
            bias.rows(1, 2, true, true),
            [f16::from_f32(0.1).to_f32(); 4]
        );
    }
}
