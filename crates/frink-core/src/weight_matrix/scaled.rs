//! A factor a file holds beside a weight, `<tensor>.scale`: ggml's
//! `ggml_mul_mat_ext` and `ggml_mul_mat_id_ext` multiply the finished f32
//! product by it. Every `NVFP4` weight has one, and old BitNet exports
//! and Talkie have them on weights of other kinds.
//!
//! It lives on the matrix, as [`WeightMatrix::Scaled`], so that no caller
//! has a scale to remember: every product a matrix computes has it. A
//! path that reads past the methods for raw bytes gets `None`, or gets it
//! from [`WeightMatrix::scale_parts`], which hands out the bytes and the
//! factor together.
//!
//! The order is ggml's, and it decides the last bit: the row dot closes in
//! f32, and that value is multiplied, on the host here and in a kernel of
//! its own on Metal. Folding the factor into a block's scale would round
//! elsewhere.

use super::WeightMatrix;
use crate::tensor::Tensor;

/// `out *= scale`, as `ggml_compute_forward_mul_mat` ends.
pub(super) fn scale_output(out: &mut [f32], scale: f32) {
    out.iter_mut().for_each(|v| *v *= scale);
}

/// [`scale_output`] on a product that is owned.
pub(super) fn scale_owned(mut out: Vec<f32>, scale: f32) -> Vec<f32> {
    scale_output(&mut out, scale);
    out
}

impl WeightMatrix {
    /// `self`, every product of which is multiplied by `scale`.
    ///
    /// It goes under a fold and an adapter, so it is attached before
    /// either ([`Self::fold_hadamard`], [`Self::attach_lora`]).
    pub fn scaled(self, scale: f32) -> Self {
        assert!(
            !matches!(
                self,
                WeightMatrix::Adapted { .. }
                    | WeightMatrix::Folded { .. }
                    | WeightMatrix::Scaled { .. }
            ),
            "a weight's scale is attached first, and once"
        );
        WeightMatrix::Scaled {
            base: Box::new(self),
            scale,
        }
    }

    /// The matrix whose bytes a launch reads and what its product is
    /// multiplied by, together, so that no launch can take one and forget
    /// the other. `(self, None)` where there is no scale. Not under a fold
    /// or an adapter: [`Self::launch_parts`] and [`Self::base`] come first.
    pub fn scale_parts(&self) -> (&WeightMatrix, Option<f32>) {
        match self {
            WeightMatrix::Scaled { base, scale } => (base, Some(*scale)),
            _ => (self, None),
        }
    }

    /// `part`, rows cut out of this matrix's base, with this matrix's
    /// scale.
    pub fn scaled_like(&self, part: WeightMatrix) -> WeightMatrix {
        match self.scale_parts().1 {
            Some(scale) => part.scaled(scale),
            None => part,
        }
    }

    /// `product` of the matrix under the scale, then the scale: how a
    /// caller with a product of its own over the storage has it.
    pub fn scaled_product(&self, product: impl FnOnce(&WeightMatrix) -> Vec<f32>) -> Vec<f32> {
        let (base, scale) = self.scale_parts();
        let out = product(base);
        match scale {
            Some(scale) => scale_owned(out, scale),
            None => out,
        }
    }

    /// Rows `start..start + n` of a plain-float matrix, copied, as a
    /// matrix that multiplies as this one does; `None` for other storage.
    pub fn plain_float_rows(&self, start: usize, n: usize) -> Option<WeightMatrix> {
        let (base, _) = self.scale_parts();
        let t = base.f32_rows()?;
        let cols = t.cols();
        let data = t.data.get(start * cols..(start + n) * cols)?.to_vec();
        let part = base.plain_float_like(Tensor::new(data, vec![n, cols]));
        Some(self.scaled_like(part))
    }
}

#[cfg(test)]
mod tests;
