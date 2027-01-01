//! Residual streams mixed by learned constants, the same for every token and
//! channel: NemoChonk's three (`build_trunk`'s `read` and `write`,
//! `nemochonk.cpp:243-255`) and `metis16`'s, whose count the file states and
//! whose constants differ from pass to pass (`hc_read` and `hc_write`,
//! `metis16.cpp:179-198`).
//!
//! Upstream keeps the streams interleaved, `[n_stream, n_embd * n_tokens]`,
//! and multiplies by `{n_stream}` and `{n_stream, n_stream}` tensors; here each
//! stream is its own plane. Which sum ggml rounds depends on the count:
//!
//! - Fewer than four go through `ggml_vec_dot_f32` (`tinyBLAS` wants four
//!   rows), whose elements are then its scalar tail:
//!   `fma(x2, w2, fma(x1, w1, x0 * w0))`. [`vec_mad`] is that FMA, a term at a
//!   time.
//! - From four on the shape picks the kernel, and [`mul_mat_dot`] is the one
//!   ggml picks.
//!
//! That is for F32 weights. A BF16 one is another product: ggml rounds
//! the other operand to bf16 and sums in f64 ([`ggml_bf16::vec_dot`],
//! whose AVX2 lanes three elements do not reach, and no `tinyBLAS` for
//! one row or three). NemoChonk's converter stores the mixes so, and a real
//! file's streams are rounded on every write; `metis16`'s are always F32.

use std::sync::Arc;

use frink_core::ggml_bf16;
use frink_core::ggml_f32::{mul_mat_dot, vec_mad, vec_sum};
use frink_core::matmul::rms_norm;
use frink_core::par;

/// The stored type of a stream matrix, which picks ggml's product.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stored {
    F32,
    /// Of fewer than four streams.
    Bf16,
}

/// Weights over the streams, `[rows][n_stream]`, and their stored type.
pub struct Weights {
    rows: Vec<f32>,
    n_stream: usize,
    stored: Stored,
}

/// A weighted sum of the streams and the RMS norm after it.
pub struct Read {
    pub weights: Weights,
    pub norm: Arc<[f32]>,
}

/// Where a sublayer sits in the streams: what it reads and how its
/// answer is written.
pub struct Site {
    pub read: Read,
    /// One weight per stream, for the update.
    pub write: Weights,
    /// `[dst][src]`.
    pub mix: Weights,
}

/// The streams of one ubatch, each `[n_tokens][n_embd]`.
pub struct Streams {
    planes: Vec<Vec<f32>>,
    n_embd: usize,
}

impl Weights {
    pub fn new(rows: Vec<f32>, n_stream: usize, stored: Stored) -> Self {
        assert!(n_stream > 0 && rows.len().is_multiple_of(n_stream));
        assert!(stored == Stored::F32 || n_stream < 4, "see the module doc");
        Self {
            rows,
            n_stream,
            stored,
        }
    }

    /// `[rows][n_stream]`.
    #[cfg(feature = "metal")]
    pub(crate) fn rows(&self) -> &[f32] {
        &self.rows
    }

    /// `sum_s rows[row][s] * planes[s][at]`, as `ggml_mul_mat` gives it over
    /// all the channels of the ubatch at once.
    fn sum(&self, row: usize, planes: &[Vec<f32>], at: std::ops::Range<usize>, out: &mut [f32]) {
        assert_eq!(planes.len(), self.n_stream);
        let n = self.n_stream;
        let w = &self.rows[row * n..(row + 1) * n];
        match self.stored {
            Stored::F32 if n < 4 => {
                for (o, x) in out.iter_mut().zip(&planes[0][at.clone()]) {
                    *o = x * w[0];
                }
                for (plane, &w) in planes.iter().zip(w).skip(1) {
                    vec_mad(out, &plane[at.clone()], w);
                }
            }
            Stored::F32 => {
                let dot = mul_mat_dot(self.rows.len() / n, planes[0].len(), n);
                let mut channel = vec![0f32; n];
                for (o, i) in out.iter_mut().zip(at) {
                    for (c, plane) in channel.iter_mut().zip(planes) {
                        *c = plane[i];
                    }
                    *o = dot(w, &channel);
                }
            }
            Stored::Bf16 => {
                for (o, i) in out.iter_mut().zip(at) {
                    let terms = planes.iter().zip(w);
                    *o = terms
                        .map(|(p, w)| f64::from(w * ggml_bf16::round(p[i])))
                        .sum::<f64>() as f32;
                }
            }
        }
    }

    /// `out += w[stream] * update`, the product rounded before the sum
    /// (`ggml_add` of two `ggml_mul_mat`s).
    fn add(&self, stream: usize, update: &[f32], out: &mut [f32]) {
        let w = self.rows[stream];
        for (o, &u) in out.iter_mut().zip(update) {
            *o += w * match self.stored {
                Stored::F32 => u,
                Stored::Bf16 => ggml_bf16::round(u),
            };
        }
    }
}

impl Streams {
    /// `n_stream` streams that all start as the embedding.
    pub fn new(embedding: Vec<f32>, n_embd: usize, n_stream: usize) -> Self {
        Self {
            planes: vec![embedding; n_stream],
            n_embd,
        }
    }

    /// Each stream starts as the embedding plus its own row of `starts`,
    /// `[n_stream][n_embd]`.
    pub fn apart(embedding: Vec<f32>, starts: &[f32], n_embd: usize) -> Self {
        let mut s = Self::new(embedding, n_embd, starts.len() / n_embd);
        for (plane, start) in s.planes.iter_mut().zip(starts.chunks_exact(n_embd)) {
            for row in plane.chunks_exact_mut(n_embd) {
                row.iter_mut().zip(start).for_each(|(x, b)| *x += b);
            }
        }
        s
    }

    pub fn planes(&self) -> &[Vec<f32>] {
        &self.planes
    }

    pub fn planes_mut(&mut self) -> &mut [Vec<f32>] {
        &mut self.planes
    }

    /// The plain mean over the streams.
    pub fn mean(&self) -> Vec<f32> {
        mean(&self.planes)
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
        let next = (0..self.planes.len()).map(|dst| {
            let mut plane = vec![0f32; update.len()];
            par::chunks_mut(&mut plane, d, 1, |i, row| {
                let at = i * d..(i + 1) * d;
                site.mix.sum(dst, &self.planes, at.clone(), row);
                site.write.add(dst, &update[at], row);
            });
            plane
        });
        self.planes = next.collect();
    }
}

/// `ggml_mean` over planes of one length: the sum, then the division.
pub fn mean(planes: &[Vec<f32>]) -> Vec<f32> {
    let n = planes.len();
    let mut channel = vec![0f32; n];
    (0..planes[0].len())
        .map(|i| {
            for (c, plane) in channel.iter_mut().zip(planes) {
                *c = plane[i];
            }
            vec_sum(&channel) / n as f32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn f32s<const R: usize>(rows: [[f32; 3]; R]) -> Weights {
        Weights::new(rows.concat(), 3, Stored::F32)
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
                planes: planes.to_vec(),
                n_embd: n,
            };
            let read = Read {
                weights: Weights::new(rows[1].to_vec(), 3, stored),
                norm: vec![1.0; n].into(),
            };
            let before = s.read(&read, 0, 1e-5);
            let site = Site {
                read,
                write: Weights::new(rows[0].to_vec(), 3, stored),
                mix: Weights::new(rows.concat(), 3, stored),
            };
            s.write(&site, &update);
            (before, s.planes)
        };
        let dot = |row: &[f32; 3], i: usize| {
            let x: [f32; 3] = std::array::from_fn(|s| ggml_bf16::round(planes[s][i]));
            ggml_bf16::vec_dot(row, &x)
        };
        let sums: Vec<f32> = (0..n).map(|i| dot(&rows[1], i)).collect();
        let want: [Vec<f32>; 3] = std::array::from_fn(|dst| {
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
        let mut s = Streams::new(vec![1.0, 2.0], 2, 3);
        let unit = |w: [f32; 3]| Read {
            weights: f32s([w]),
            norm: vec![1.0; 2].into(),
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

    /// Four streams go through the kernel ggml picks for the shape, one
    /// channel at a time; the FMA chain of three rounds differently.
    #[test]
    fn four_streams_take_ggmls_kernel_for_the_shape() {
        let n = 64;
        let planes: Vec<Vec<f32>> = [0.37, 0.71, 0.93, 1.19]
            .iter()
            .map(|f| (0..n).map(|i| (i as f32 * f).sin() * 1.7).collect())
            .collect();
        let rows: Vec<f32> = (0..16).map(|i| (i as f32 * 0.77).cos()).collect();
        let w = Weights::new(rows.clone(), 4, Stored::F32);
        let columns: Vec<f32> = (0..n * 4).map(|i| planes[i % 4][i / 4]).collect();
        let mut chains_differ = false;
        for dst in 0..4 {
            let mut got = vec![0f32; n];
            w.sum(dst, &planes, 0..n, &mut got);
            for (i, x) in columns.as_chunks::<4>().0.iter().enumerate() {
                let want = frink_core::ggml_f32::mul_mat_col(&rows, 4, x, n)[dst];
                assert_eq!(got[i], want, "row {dst}, channel {i}");
                let w = &rows[dst * 4..];
                let chain = (1..4).fold(x[0] * w[0], |s, k| x[k].mul_add(w[k], s));
                chains_differ |= chain != want;
            }
        }
        assert!(chains_differ);
    }

    #[test]
    fn streams_start_apart_and_their_mean_is_over_them() {
        let s = Streams::apart(vec![1.0, 2.0, 3.0, 4.0], &[1.0, 0.0, 0.0, 10.0], 2);
        assert_eq!(s.planes, [[2.0, 2.0, 4.0, 4.0], [1.0, 12.0, 3.0, 14.0]]);
        assert_eq!(s.mean(), [1.5, 7.0, 3.5, 9.0]);
    }
}
