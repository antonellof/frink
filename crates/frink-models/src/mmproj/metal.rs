//! The vision encoder's ops on Metal (docs/plans/multimodal.md, step
//! 6b): [`VisionOps`] over `frink_metal::vision`, so the vision graphs
//! run on the device as written ([`super::backend`]). The whole tower
//! is one command buffer; the host reads back the window order's
//! permutation (Qwen2.5-VL), the deepstack rows (Qwen3-VL), the grid
//! Gemma 3 pools, the grid Pixtral's merger unfolds, the rows LLaVA's
//! class token joins and leaves, and the answer.
//!
//! The arithmetic is ggml-metal's, not ggml CPU's: the GEMM stages both
//! sides as half, or as bfloat for BF16 (`kernel_mul_mm`), GELU is the tanh form in f32 rather
//! than the CPU's f16 table, and the norms and softmax sum in the
//! kernels' order. The CPU encoder is held to libmtmd bit for bit; this
//! one is held to it within the rounding those choices make
//! (`tests/mmproj_metal_graphs.rs`).

use frink_metal::gpu::MetalError;
use frink_metal::vision::{
    VisionBuf, VisionNorm, VisionRopeLayout, VisionRopeTable, VisionSession, VisionWeight,
};
use half::f16;

use super::backend::VisionOps;
use super::config::{MmprojError, Qkv};
use super::ops::{Linear, Matrix, Norm, NormKind, RopePairs, VisionRope};

fn device(e: MetalError) -> MmprojError {
    MmprojError::Device(e.to_string())
}

/// The vision ops on the system's Metal device.
pub struct MetalOps {
    s: VisionSession,
}

impl MetalOps {
    pub fn new() -> Result<Self, MmprojError> {
        Ok(Self {
            s: VisionSession::new().map_err(device)?,
        })
    }
}

/// `m`'s rows `[r0, r0 + rows)` as the device takes them.
fn weight_rows(m: &Matrix, r0: usize, rows: usize) -> VisionWeight<'_> {
    let cols = m.cols();
    let span = r0 * cols..(r0 + rows) * cols;
    match m {
        Matrix::F32 { data, .. } => VisionWeight::F32(&data[span]),
        Matrix::F16 { data, .. } => VisionWeight::F16(&data[span]),
        Matrix::Bf16 { data, .. } => VisionWeight::Bf16(&data[span]),
        Matrix::Q8_0 { data, .. } => {
            // Q8_0 rows are whole blocks, so a row span is a byte span.
            let row_bytes = cols / frink_quant::Q8_0_BLOCK_ELEMS * frink_quant::Q8_0_BLOCK_BYTES;
            VisionWeight::Q8_0(&data[r0 * row_bytes..(r0 + rows) * row_bytes])
        }
        Matrix::Q4_1 { data, .. } => {
            let row_bytes = cols / frink_quant::Q4_1_BLOCK_ELEMS * frink_quant::Q4_1_BLOCK_BYTES;
            VisionWeight::Q4_1(&data[r0 * row_bytes..(r0 + rows) * row_bytes])
        }
    }
}

impl MetalOps {
    /// Rows `[r0, r0 + rows)` of `l`, the bias's too: all of it, or one
    /// of a fused QKV's three parts.
    fn linear_rows(
        &mut self,
        l: &Linear,
        r0: usize,
        rows: usize,
        x: &VisionBuf,
        n: usize,
    ) -> Result<VisionBuf, MmprojError> {
        let bias = l.b.as_deref().map(|b| &b[r0..r0 + rows]);
        self.s
            .matmul(weight_rows(&l.w, r0, rows), rows, l.w.cols(), bias, x, n)
            .map_err(device)
    }
}

impl VisionOps for MetalOps {
    type Act = VisionBuf;
    type Rope = VisionRopeTable;

    fn upload(&mut self, host: Vec<f32>) -> Result<VisionBuf, MmprojError> {
        self.s.upload(&host).map_err(device)
    }

    fn read(&mut self, x: &VisionBuf) -> Result<Vec<f32>, MmprojError> {
        self.s.read(x).map_err(device)
    }

    fn download(&mut self, x: VisionBuf) -> Result<Vec<f32>, MmprojError> {
        self.read(&x)
    }

    /// `im2col`'s rows put in `order` on the host (the product is row by
    /// row, so the order can come first), then each kernel's product on
    /// the device and their sum.
    fn patches(
        &mut self,
        kernels: &[Matrix],
        cols: &[f16],
        k: usize,
        order: &[usize],
    ) -> Result<VisionBuf, MmprojError> {
        let Some(first) = kernels.first() else {
            return Err(MmprojError::Invalid(
                "a patch embedding with no kernel".into(),
            ));
        };
        let n = order.len();
        let mut ordered = Vec::with_capacity(n * k);
        for &at in order {
            ordered.extend(cols[at * k..(at + 1) * k].iter().map(|v| v.to_f32()));
        }
        let x = self.s.upload(&ordered).map_err(device)?;
        let e = first.rows();
        let conv = |s: &mut VisionSession, m: &Matrix| {
            let w = match m {
                Matrix::F32 { data, .. } => VisionWeight::PatchKernel(data),
                _ => weight_rows(m, 0, e),
            };
            s.matmul(w, e, k, None, &x, n).map_err(device)
        };
        let sum = conv(&mut self.s, first)?;
        for m in &kernels[1..] {
            let c = conv(&mut self.s, m)?;
            self.s.add(&sum, &c).map_err(device)?;
        }
        Ok(sum)
    }

    fn norm(
        &mut self,
        norm: &Norm,
        x: &VisionBuf,
        width: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<VisionBuf, MmprojError> {
        let kind = match kind {
            NormKind::Layer => VisionNorm::Layer,
            NormKind::Rms => VisionNorm::Rms,
        };
        self.s
            .norm(kind, x, width, eps, norm.w.as_deref(), norm.b.as_deref())
            .map_err(device)
    }

    fn linear(&mut self, l: &Linear, x: &VisionBuf, n: usize) -> Result<VisionBuf, MmprojError> {
        self.linear_rows(l, 0, l.w.rows(), x, n)
    }

    /// A fused QKV is three products over its rows' three thirds: each
    /// output is one row's dot, so the thirds are the fused product's
    /// columns.
    fn qkv(
        &mut self,
        qkv: &Qkv,
        x: &VisionBuf,
        n: usize,
        width: usize,
    ) -> Result<[VisionBuf; 3], MmprojError> {
        Ok(match qkv {
            Qkv::Split { q, k, v } => [
                self.linear(q, x, n)?,
                self.linear(k, x, n)?,
                self.linear(v, x, n)?,
            ],
            Qkv::Fused(l) => [
                self.linear_rows(l, 0, width, x, n)?,
                self.linear_rows(l, width, width, x, n)?,
                self.linear_rows(l, 2 * width, width, x, n)?,
            ],
        })
    }

    fn rope_table(
        &mut self,
        rope: &VisionRope,
        positions: &[(usize, usize)],
    ) -> Result<VisionRopeTable, MmprojError> {
        let layout = match rope.pairs() {
            RopePairs::SplitHalf => VisionRopeLayout::Mrope,
            RopePairs::Adjacent if rope.interleaves() => VisionRopeLayout::TwoD,
            RopePairs::Adjacent => VisionRopeLayout::TwoDSame,
        };
        self.s
            .rope_table(positions, rope.d_head(), layout)
            .map_err(device)
    }

    fn rotate(
        &mut self,
        x: &mut VisionBuf,
        n_head: usize,
        _rope: &VisionRope,
        table: &VisionRopeTable,
    ) -> Result<(), MmprojError> {
        self.s.rope(x, n_head, table).map_err(device)
    }

    /// Query `t` sees every key, or its window's (`window_ends`, the
    /// blocks' ends in tokens).
    fn attention(
        &mut self,
        q: &VisionBuf,
        k: &VisionBuf,
        v: &VisionBuf,
        heads: (usize, usize),
        (n_q, n_kv): (usize, usize),
        window_ends: Option<&[usize]>,
    ) -> Result<VisionBuf, MmprojError> {
        let visible = visible_ranges((n_q, n_kv), window_ends)?;
        self.s.attention(q, k, v, heads, &visible).map_err(device)
    }

    fn add(&mut self, acc: &mut VisionBuf, x: &VisionBuf) -> Result<(), MmprojError> {
        self.s.add(acc, x).map_err(device)
    }

    fn add_rows(&mut self, x: &mut VisionBuf, bias: &[f32]) -> Result<(), MmprojError> {
        self.s.add_rows(x, bias).map_err(device)
    }

    fn mul_rows(&mut self, x: &mut VisionBuf, scale: &[f32]) -> Result<(), MmprojError> {
        self.s.mul_rows(x, scale).map_err(device)
    }

    fn gelu(&mut self, x: &mut VisionBuf) -> Result<(), MmprojError> {
        self.s.gelu(x).map_err(device)
    }

    fn gelu_erf(&mut self, x: &mut VisionBuf) -> Result<(), MmprojError> {
        self.s.gelu_erf(x).map_err(device)
    }

    fn gelu_quick(&mut self, x: &mut VisionBuf, _width: usize) -> Result<(), MmprojError> {
        self.s.gelu_quick(x).map_err(device)
    }

    fn swiglu(&mut self, gate: &VisionBuf, up: &VisionBuf) -> Result<VisionBuf, MmprojError> {
        self.s.swiglu(gate, up).map_err(device)
    }
}

/// The keys `[lo, hi)` of `n_kv` each of `n_q` queries sees: all of them,
/// or the window (`ends`, ascending, the last `n_kv`, as many queries as
/// keys) the query is in. The same blocks `frink_core`'s
/// `Visible::Blocks` gives the CPU kernels.
pub fn visible_ranges(
    (n_q, n_kv): (usize, usize),
    window_ends: Option<&[usize]>,
) -> Result<Vec<(u32, u32)>, MmprojError> {
    let u = |v: usize| {
        u32::try_from(v).map_err(|_| MmprojError::Device(format!("{n_kv} tokens is past u32")))
    };
    let Some(ends) = window_ends else {
        return Ok(vec![(0, u(n_kv)?); n_q]);
    };
    if n_q != n_kv || ends.last() != Some(&n_kv) || ends.windows(2).any(|w| w[0] >= w[1]) {
        return Err(MmprojError::Invalid(format!(
            "attention windows ending at {ends:?} do not tile {n_kv} tokens for {n_q} queries"
        )));
    }
    let mut out = Vec::with_capacity(n_q);
    let mut lo = 0;
    for &hi in ends {
        out.extend(std::iter::repeat_n((u(lo)?, u(hi)?), hi - lo));
        lo = hi;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Windows of 4, 2 and 2 tokens: each query sees its own block and
    /// nothing past it; no windows is every key for every query.
    #[test]
    fn each_query_sees_its_windows_keys() {
        let r = visible_ranges((8, 8), Some(&[4, 6, 8])).unwrap();
        assert_eq!(
            r,
            [
                (0, 4),
                (0, 4),
                (0, 4),
                (0, 4),
                (4, 6),
                (4, 6),
                (6, 8),
                (6, 8)
            ]
        );
        assert_eq!(visible_ranges((3, 3), None).unwrap(), [(0, 3); 3]);
        // A resampler's queries each see every key, however many.
        assert_eq!(visible_ranges((2, 5), None).unwrap(), [(0, 5); 2]);
        assert!(visible_ranges((2, 5), Some(&[5])).is_err());
        assert!(visible_ranges((8, 8), Some(&[4, 6])).is_err());
        assert!(visible_ranges((8, 8), Some(&[4, 4, 8])).is_err());
    }
}
