//! The three residual streams (`build_trunk`'s `read` and `write`,
//! `nemochonk.cpp:243-255`): learned constants, the same for every token
//! and channel.
//!
//! Upstream keeps the streams interleaved, `[3, n_embd * n_tokens]`, and
//! multiplies by `{3}` and `{3, 3}` tensors. Both products go through
//! `ggml_vec_dot_f32` (`tinyBLAS` wants four rows), whose three elements
//! are its scalar tail: `fma(x2, w2, fma(x1, w1, x0 * w0))`. Here each
//! stream is its own plane and [`vec_mad`] is that FMA, a term at a
//! time.
//!
//! That is for F32 weights. A BF16 one is another product: ggml rounds
//! the other operand to bf16 and sums in f64 ([`ggml_bf16::vec_dot`],
//! whose AVX2 lanes three elements do not reach, and no `tinyBLAS` for
//! one row or three). The converter stores the mixes so, so a real file's
//! streams are rounded on every write.

use frink_core::ggml_bf16;
use frink_core::ggml_f32::vec_mad;
use frink_core::matmul::rms_norm;
use frink_core::par;

/// `hyper_connection.count`; the loader refuses any other.
pub const N_STREAM: usize = 3;

/// The stored type of a stream matrix, which picks ggml's product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stored {
    F32,
    Bf16,
}

/// Weights over the streams, `rows[r][stream]`, and their stored type.
pub struct Weights<const R: usize> {
    pub rows: [[f32; N_STREAM]; R],
    pub stored: Stored,
}

/// A weighted sum of the streams and the RMS norm after it.
pub struct Read {
    pub weights: Weights<1>,
    pub norm: Vec<f32>,
}

/// Where a sublayer sits in the streams: what it reads and how its
/// answer is written.
pub struct Site {
    pub read: Read,
    /// One weight per stream, for the update.
    pub write: Weights<1>,
    /// `rows[dst][src]`. The converter writes a diagonal one.
    pub mix: Weights<N_STREAM>,
}

/// The streams of one ubatch, each `[n_tokens][n_embd]`.
pub struct Streams {
    planes: [Vec<f32>; N_STREAM],
    n_embd: usize,
}

impl<const R: usize> Weights<R> {
    /// `sum_s rows[row][s] * planes[s][at]`, as `ggml_mul_mat` gives it.
    fn sum(
        &self,
        row: usize,
        planes: &[Vec<f32>; N_STREAM],
        at: std::ops::Range<usize>,
        out: &mut [f32],
    ) {
        let w = &self.rows[row];
        let [a, b, c] = std::array::from_fn(|s| &planes[s][at.clone()]);
        match self.stored {
            Stored::F32 => {
                for (o, x) in out.iter_mut().zip(a) {
                    *o = x * w[0];
                }
                vec_mad(out, b, w[1]);
                vec_mad(out, c, w[2]);
            }
            Stored::Bf16 => {
                let term = |w: f32, x: f32| f64::from(w * ggml_bf16::round(x));
                for (((o, &a), &b), &c) in out.iter_mut().zip(a).zip(b).zip(c) {
                    *o = (term(w[0], a) + term(w[1], b) + term(w[2], c)) as f32;
                }
            }
        }
    }
}

impl Weights<1> {
    /// `out += w[stream] * update`, the product rounded before the sum
    /// (`ggml_add` of two `ggml_mul_mat`s).
    fn add(&self, stream: usize, update: &[f32], out: &mut [f32]) {
        let w = self.rows[0][stream];
        for (o, &u) in out.iter_mut().zip(update) {
            *o += w * match self.stored {
                Stored::F32 => u,
                Stored::Bf16 => ggml_bf16::round(u),
            };
        }
    }
}

impl Streams {
    /// Every stream starts as the embedding.
    pub fn new(embedding: Vec<f32>, n_embd: usize) -> Self {
        Self {
            planes: std::array::from_fn(|_| embedding.clone()),
            n_embd,
        }
    }

    /// `read` for the tokens from `first` on.
    pub fn read(&self, r: &Read, first: usize, eps: f32) -> Vec<f32> {
        let d = self.n_embd;
        let mut out = vec![0f32; self.planes[0].len() - first * d];
        par::chunks_mut(&mut out, d, 1, |i, row| {
            let at = (first + i) * d;
            r.weights.sum(0, &self.planes, at..at + d, row);
            let normed = rms_norm(row, &r.norm, eps);
            row.copy_from_slice(&normed);
        });
        out
    }

    /// `streams = mix @ streams + write x update`.
    pub fn write(&mut self, site: &Site, update: &[f32]) {
        let d = self.n_embd;
        assert_eq!(update.len(), self.planes[0].len());
        let next = std::array::from_fn(|dst| {
            let mut plane = vec![0f32; update.len()];
            par::chunks_mut(&mut plane, d, 1, |i, row| {
                let at = i * d..(i + 1) * d;
                site.mix.sum(dst, &self.planes, at.clone(), row);
                site.write.add(dst, &update[at], row);
            });
            plane
        });
        self.planes = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32s<const R: usize>(rows: [[f32; 3]; R]) -> Weights<R> {
        Weights {
            rows,
            stored: Stored::F32,
        }
    }

    /// Each product against [`ggml_bf16::vec_dot`], ggml's own, on
    /// streams and weights that rounding moves; with F32 weights of the
    /// same values the answers differ. The mixes of a real file are BF16
    /// and every fixture's were F32: the streams went unrounded, 2.3e-3
    /// nats from libllama on Nano's first token (#885).
    #[test]
    fn a_bf16_weight_rounds_what_it_multiplies() {
        let n = 40;
        let wave = |f: f32| -> Vec<f32> { (0..n).map(|i| (i as f32 * f).sin() * 1.7).collect() };
        let planes = [wave(0.37), wave(0.71), wave(0.93)];
        let update = wave(0.53);
        let rows = [[0.83, -0.11, 0.07], [0.12, 0.79, 0.05], [0.03, 0.09, 0.91]]
            .map(|row| row.map(ggml_bf16::round));
        let run = |stored| {
            let mut s = Streams {
                planes: planes.clone(),
                n_embd: n,
            };
            let read = Read {
                weights: Weights {
                    rows: [rows[1]],
                    stored,
                },
                norm: vec![1.0; n],
            };
            let before = s.read(&read, 0, 1e-5);
            let site = Site {
                read,
                write: Weights {
                    rows: [rows[0]],
                    stored,
                },
                mix: Weights { rows, stored },
            };
            s.write(&site, &update);
            (before, s.planes)
        };
        let dot = |row: &[f32; 3], i: usize| {
            let x: [f32; 3] = std::array::from_fn(|s| ggml_bf16::round(planes[s][i]));
            ggml_bf16::vec_dot(row, &x)
        };
        let sums: Vec<f32> = (0..n).map(|i| dot(&rows[1], i)).collect();
        let want = std::array::from_fn(|dst| {
            (0..n)
                .map(|i| dot(&rows[dst], i) + rows[0][dst] * ggml_bf16::round(update[i]))
                .collect::<Vec<f32>>()
        });
        let (read, streams) = run(Stored::Bf16);
        assert_eq!(read, rms_norm(&sums, &vec![1.0; n], 1e-5));
        assert_eq!(streams, want);
        let (f32_read, f32_streams) = run(Stored::F32);
        assert_ne!(read, f32_read);
        for (a, b) in streams.iter().zip(&f32_streams) {
            assert_ne!(a, b);
        }
    }

    /// A mix that is not symmetric: row `dst` weighs the sources, and the
    /// old streams are read until every new one is written.
    #[test]
    fn a_write_mixes_the_old_streams_by_destination_row() {
        let mut s = Streams::new(vec![1.0, 2.0], 2);
        let unit = |w: [f32; 3]| Read {
            weights: f32s([w]),
            norm: vec![1.0; 2],
        };
        let site = Site {
            read: unit([1.0, 0.0, 0.0]),
            write: f32s([[1.0, 10.0, 100.0]]),
            mix: f32s([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]]),
        };
        s.write(&site, &[0.5, 0.25]);
        assert_eq!(s.planes, [[1.5, 2.25], [6.0, 4.5], [51.0, 27.0]]);
        // The permutation sends each stream to the row that names it.
        s.write(&site, &[0.0, 0.0]);
        assert_eq!(s.planes, [[6.0, 4.5], [51.0, 27.0], [1.5, 2.25]]);
    }
}
