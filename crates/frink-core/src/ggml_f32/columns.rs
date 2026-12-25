//! `ggml_mul_mat(v^T, kq)` without writing `v^T`: every output of one
//! column of `kq` at once, off the rows of `v` in the order a K/V cache
//! holds them.
//!
//! ggml transposes the cache so that each output is one dot along the
//! keys. The dot's lanes are keys: key `t` goes to lane `t % lanes`
//! whatever the output, so a register of that lane per output, fed with
//! `v[t] * kq[t]`, holds the same partial sums, and closing the lanes
//! in the kernel's order gives the same bits. The key count must be
//! whole steps of the kernel, which a cache padded to 256 cells is
//! (`attention::ggml_kq::N_KV_PAD`), so no leftover loop is written.

use super::{takes_sgemm, vec_mad, F32Body};

/// How the kernel a product takes spreads keys over lanes and closes
/// them.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Form {
    /// `ggml_vec_dot_f32`: registers of `epr` lanes, folded by halves,
    /// then the pairwise close.
    Dot { arr: usize, epr: usize },
    /// One `tinyBLAS` cell: one register.
    Cell { epr: usize },
    /// No `GGML_SIMD`: f32 products summed in f64.
    Wide,
}

impl Form {
    fn of(sgemm: bool, body: F32Body) -> Self {
        match body {
            F32Body::Neon if sgemm => Self::Cell { epr: 4 },
            F32Body::Avx if sgemm => Self::Cell { epr: 8 },
            F32Body::Neon => Self::Dot { arr: 4, epr: 4 },
            F32Body::Avx => Self::Dot { arr: 4, epr: 8 },
            F32Body::Sse3 => Self::Dot { arr: 8, epr: 4 },
            F32Body::Scalar => Self::Wide,
        }
    }

    fn lanes(self) -> usize {
        match self {
            Self::Dot { arr, epr } => arr * epr,
            Self::Cell { epr } => epr,
            Self::Wide => 1,
        }
    }
}

/// The `[width]` outputs of one column, being summed over the keys.
pub struct ColumnSums {
    form: Form,
    width: usize,
    lanes: Vec<f32>,
    wide: Vec<f64>,
}

impl ColumnSums {
    /// Sums for `width` outputs over `n_keys` keys, by the kernel
    /// `ggml_mul_mat` takes for `n` columns ([`takes_sgemm`]).
    pub fn new(width: usize, n: usize, n_keys: usize) -> Self {
        let form = Form::of(takes_sgemm(width, n, n_keys), F32Body::host());
        assert!(
            n_keys.is_multiple_of(form.lanes()),
            "{n_keys} keys are not whole steps of {form:?}"
        );
        let wide = form == Form::Wide;
        Self {
            form,
            width,
            lanes: vec![0.0; if wide { 0 } else { form.lanes() * width }],
            wide: vec![0.0; if wide { width } else { 0 }],
        }
    }

    /// Adds key `t`'s row times its weight. A key of weight 0 may be
    /// left out: it adds zeros.
    pub fn add(&mut self, t: usize, row: &[f32], weight: f32) {
        assert_eq!(row.len(), self.width, "a row of another width");
        if self.form == Form::Wide {
            for (s, &x) in self.wide.iter_mut().zip(row) {
                *s += f64::from(x * weight);
            }
            return;
        }
        let at = t % self.form.lanes() * self.width;
        vec_mad(&mut self.lanes[at..at + self.width], row, weight);
    }

    /// Closes the lanes into `out`.
    pub fn finish(mut self, out: &mut [f32]) {
        let w = self.width;
        assert_eq!(out.len(), w);
        let (mut regs, epr, cell) = match self.form {
            Form::Wide => {
                for (o, s) in out.iter_mut().zip(&self.wide) {
                    *o = *s as f32;
                }
                return;
            }
            Form::Dot { arr, epr } => (arr, epr, false),
            Form::Cell { epr } => (1, epr, true),
        };
        // `GGML_F32_VEC_REDUCE`: the upper half onto the lower.
        while regs > 1 {
            regs /= 2;
            let (low, high) = self.lanes.split_at_mut(regs * epr * w);
            add(low, &high[..regs * epr * w]);
        }
        if epr == 8 {
            let (low, high) = self.lanes.split_at_mut(4 * w);
            add(low, &high[..4 * w]);
        }
        let mut lane = self.lanes.chunks_exact(w);
        let [a, b, c, d] = std::array::from_fn(|_| lane.next().expect("four lanes"));
        // `hadd` and `vaddvq_f32` pair neighbours; `hsum(__m256)` pairs
        // across (`movehl`, then `movehdup`).
        let (b, c) = if cell && epr == 8 { (c, b) } else { (b, c) };
        for (i, o) in out.iter_mut().enumerate() {
            *o = (a[i] + b[i]) + (c[i] + d[i]);
        }
    }
}

fn add(to: &mut [f32], from: &[f32]) {
    for (a, b) in to.iter_mut().zip(from) {
        *a += b;
    }
}

#[cfg(test)]
mod tests {
    use super::super::{sgemm_dot, vec_dot};
    use super::*;

    /// Each output is the dot along the keys that `ggml_mul_mat` takes
    /// over the transposed rows, bit for bit, for both kernels, with
    /// keys of weight 0 left out.
    #[test]
    fn column_sums_are_the_dots_over_the_transposed_rows() {
        let mut x = 11u64;
        let mut rnd = || {
            x = x
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            ((x >> 40) as f32 / (1u64 << 24) as f32) - 0.5
        };
        let n_keys = 256;
        let mut sgemm_seen = false;
        for width in [8, 12, 6, 33] {
            let v: Vec<f32> = (0..n_keys * width).map(|_| rnd()).collect();
            let w: Vec<f32> = (0..n_keys)
                .map(|t| if t % 7 == 3 || t > 200 { 0.0 } else { rnd() })
                .collect();
            for n in [1, 6] {
                let mut sums = ColumnSums::new(width, n, n_keys);
                for (t, row) in v.chunks_exact(width).enumerate() {
                    if w[t] != 0.0 {
                        sums.add(t, row, w[t]);
                    }
                }
                let mut got = vec![0f32; width];
                sums.finish(&mut got);
                let sgemm = takes_sgemm(width, n, n_keys);
                sgemm_seen |= sgemm;
                for (d, got) in got.iter().enumerate() {
                    let col: Vec<f32> = v.iter().skip(d).step_by(width).copied().collect();
                    let want = if sgemm {
                        sgemm_dot(&col, &w)
                    } else {
                        vec_dot(&col, &w)
                    };
                    assert_eq!(got.to_bits(), want.to_bits(), "width {width} n {n} out {d}");
                }
            }
        }
        assert_eq!(sgemm_seen, super::super::has_sgemm());
    }
}
