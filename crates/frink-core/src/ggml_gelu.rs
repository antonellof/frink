//! `ggml_gelu` as ggml's CPU backend computes it (#969): a lookup in an
//! f16 table, not the tanh formula the table is filled with.
//!
//! `ggml_vec_gelu_f32` under `GGML_GELU_FP16`, which the pin always
//! defines (`ggml-cpu/vec.h`), gives 0 at or below -10 and the input at or
//! above 10. Anything between is rounded to f16 and looked up, so input
//! and answer both carry f16's eleven bits. ggml's CUDA and Metal kernels
//! run the formula in f32, and frink's do too.
//!
//! A gated GELU ([`crate::matmul::geglu`]) looks its gate up here as well,
//! as `ggml_vec_geglu_f32` does.

use std::sync::OnceLock;

use half::f16;
use half::slice::HalfFloatSliceExt;

/// The table, one f16 answer for every f16 input.
pub struct GeluTable(Box<[f16]>);

impl GeluTable {
    /// The host's, filled once. A loop borrows it before it starts.
    pub fn host() -> &'static GeluTable {
        static TABLE: OnceLock<GeluTable> = OnceLock::new();
        TABLE.get_or_init(|| GeluTable::filled(crate::ggml_f32::loop_contracts()))
    }

    /// As a ggml build fills it (`ggml_cpu_init`); `fused` if that build
    /// contracts `a*b + c`.
    fn filled(fused: bool) -> Self {
        let entry = |bits| f16::from_f32(formula(f16::from_bits(bits).to_f32(), fused));
        GeluTable((0..=u16::MAX).map(entry).collect())
    }

    /// `ggml_gelu` of one value.
    #[inline]
    pub fn at(&self, x: f32) -> f32 {
        if x <= -10.0 {
            0.0
        } else if x >= 10.0 {
            x
        } else {
            self.0[usize::from(f16::from_f32(x).to_bits())].to_f32()
        }
    }

    /// [`Self::at`] of every value of `x`, into `out`. The conversions to
    /// f16 and back run a block at a time, so the CPU's own are looked for
    /// once a block and not once a value.
    pub fn map(&self, x: &[f32], out: &mut [f32]) {
        const BLOCK: usize = 64;
        assert_eq!(x.len(), out.len());
        let mut halves = [f16::ZERO; BLOCK];
        for (x, out) in x.chunks(BLOCK).zip(out.chunks_mut(BLOCK)) {
            let halves = &mut halves[..x.len()];
            halves.convert_from_f32_slice(x);
            for h in halves.iter_mut() {
                *h = self.0[usize::from(h.to_bits())];
            }
            halves.convert_to_f32_slice(out);
            for (o, &x) in out.iter_mut().zip(x) {
                if x <= -10.0 {
                    *o = 0.0;
                } else if x >= 10.0 {
                    *o = x;
                }
            }
        }
    }
}

/// `ggml_gelu_f32`. Its `1 + A*x*x` is the one sum a compiler can fuse.
fn formula(x: f32, fused: bool) -> f32 {
    const GELU_COEF_A: f32 = 0.044715;
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    let ax = GELU_COEF_A * x;
    let inner = if fused {
        ax.mul_add(x, 1.0)
    } else {
        1.0 + ax * x
    };
    0.5 * x * (1.0 + (SQRT_2_OVER_PI * x * inner).tanh())
}

/// `ggml_gelu` of every value, in place.
pub fn vec_gelu(x: &mut [f32]) {
    let table = GeluTable::host();
    const BLOCK: usize = 256;
    let mut out = [0.0; BLOCK];
    for x in x.chunks_mut(BLOCK) {
        let out = &mut out[..x.len()];
        table.map(x, out);
        x.copy_from_slice(out);
    }
}

#[cfg(test)]
mod tests;
