//! The three residual streams (`build_trunk`'s `read` and `write`,
//! `nemochonk.cpp:243-255`): learned constants, the same for every token
//! and channel.
//!
//! Upstream keeps the streams interleaved, `[3, n_embd * n_tokens]`, and
//! multiplies by `{3}` and `{3, 3}` tensors. Both products go through
//! `ggml_vec_dot_f32` (`tinyBLAS` wants four rows), whose three elements
//! are its scalar tail: `fma(x2, w2, fma(x1, w1, x0 * w0))`. Here each
//! stream is its own plane and [`add_scaled`] is that FMA, a term at a
//! time.

use frink_core::ggml_f32::add_scaled;
use frink_core::matmul::rms_norm;
use frink_core::par;

/// `hyper_connection.count`; the loader refuses any other.
pub const N_STREAM: usize = 3;

/// A weighted sum of the streams and the RMS norm after it.
pub struct Read {
    pub weights: [f32; N_STREAM],
    pub norm: Vec<f32>,
}

/// Where a sublayer sits in the streams: what it reads and how its
/// answer is written.
pub struct Site {
    pub read: Read,
    pub write: [f32; N_STREAM],
    /// `mix[dst][src]`. The converter writes a diagonal one.
    pub mix: [[f32; N_STREAM]; N_STREAM],
}

/// The streams of one ubatch, each `[n_tokens][n_embd]`.
pub struct Streams {
    planes: [Vec<f32>; N_STREAM],
    n_embd: usize,
}

/// `sum_s weights[s] * planes[s][range]`.
fn weighted(
    planes: &[Vec<f32>; N_STREAM],
    weights: &[f32; N_STREAM],
    at: std::ops::Range<usize>,
    out: &mut [f32],
) {
    for (o, x) in out.iter_mut().zip(&planes[0][at.clone()]) {
        *o = x * weights[0];
    }
    for s in 1..N_STREAM {
        add_scaled(out, &planes[s][at.clone()], weights[s]);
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
            weighted(&self.planes, &r.weights, at..at + d, row);
            let normed = rms_norm(row, &r.norm, eps);
            row.copy_from_slice(&normed);
        });
        out
    }

    /// `streams = mix @ streams + write x update`, the second product
    /// rounded before the sum (`ggml_add` of two `ggml_mul_mat`s).
    pub fn write(&mut self, site: &Site, update: &[f32]) {
        let d = self.n_embd;
        assert_eq!(update.len(), self.planes[0].len());
        let next = std::array::from_fn(|dst| {
            let mut plane = vec![0f32; update.len()];
            par::chunks_mut(&mut plane, d, 1, |i, row| {
                let at = i * d..(i + 1) * d;
                weighted(&self.planes, &site.mix[dst], at.clone(), row);
                for (o, u) in row.iter_mut().zip(&update[at]) {
                    *o += site.write[dst] * u;
                }
            });
            plane
        });
        self.planes = next;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A mix that is not symmetric: row `dst` weighs the sources, and the
    /// old streams are read until every new one is written.
    #[test]
    fn a_write_mixes_the_old_streams_by_destination_row() {
        let mut s = Streams::new(vec![1.0, 2.0], 2);
        let unit = |w: [f32; 3]| Read {
            weights: w,
            norm: vec![1.0; 2],
        };
        let site = Site {
            read: unit([1.0, 0.0, 0.0]),
            write: [1.0, 10.0, 100.0],
            mix: [[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]],
        };
        s.write(&site, &[0.5, 0.25]);
        assert_eq!(s.planes, [[1.5, 2.25], [6.0, 4.5], [51.0, 27.0]]);
        // The permutation sends each stream to the row that names it.
        s.write(&site, &[0.0, 0.0]);
        assert_eq!(s.planes, [[6.0, 4.5], [51.0, 27.0], [1.5, 2.25]]);
    }
}
