//! Where a vision tower's ops run (docs/plans/multimodal.md, step 6b).
//!
//! The vision graphs ([`super::graph`], [`super::qwen2vl`],
//! [`super::qwen3vl`], [`super::gemma3`], [`super::pixtral`], [`super::llava`]) are
//! written once, against [`VisionOps`]: the order of the blocks, what
//! feeds what, the window order, the deepstack taps, Gemma 3's pool and
//! Pixtral's merger and row breaks are theirs, and a
//! backend supplies only the ops (ADR 0004). [`Host`] is the CPU encoder of steps 1 to 3, each op the
//! ggml CPU arithmetic of [`super::ops`], so its answer is what it was
//! before the graph took a backend; `super::metal`'s is the device's.
//!
//! An activation stays where its backend keeps it ([`VisionOps::Act`]):
//! on Metal the whole tower is encoded into one command buffer, and the
//! host reads only the permutations (Qwen2.5-VL's window order, the
//! deepstack concatenation), Gemma 3's pooled grid, Pixtral's normed
//! grid (for its merger's im2col), LLaVA's rows where the class row joins
//! and where the projector's are picked, and the answer.

use half::f16;

use frink_core::attention::ggml_fa::bidirectional::{bidirectional_attention, EncoderMask};

use super::config::{MmprojError, Qkv};
use super::ops::{gelu_quick_row, mul_mat_f16, Cols, Linear, Matrix, Norm, NormKind, VisionRope};

#[cfg(doc)]
use super::graph::PatchGrid;

/// The ops a vision graph runs, on one backend.
pub trait VisionOps {
    /// Rows of floats, wherever this backend keeps them.
    type Act;
    /// One image's 2D rope angles (Qwen-VL's M-RoPE, Pixtral's 2D
    /// RoPE), built once and read by every block.
    type Rope;

    /// Host rows to an activation.
    fn upload(&mut self, host: Vec<f32>) -> Result<Self::Act, MmprojError>;
    /// An activation's rows on the host, after everything before it ran.
    fn read(&mut self, x: &Self::Act) -> Result<Vec<f32>, MmprojError>;
    /// [`Self::read`], consuming the activation.
    fn download(&mut self, x: Self::Act) -> Result<Vec<f32>, MmprojError>;

    /// The patch embedding: `cols` is `im2col`'s rows in raster order
    /// (one row of `k` per patch, rounded to f16), `kernels` the
    /// convolution's kernels (`[n_embd, k]` each: Qwen-VL's Conv3D has
    /// two halves, SigLIP's Conv2D one). Returns the sum of every
    /// kernel's product per patch, row `t` the patch at raster index
    /// `order[t]` (Qwen-VL's merge order, [`PatchGrid::patch_of`]; the
    /// identity for Gemma 3).
    fn patches(
        &mut self,
        kernels: &[Matrix],
        cols: &[f16],
        k: usize,
        order: &[usize],
    ) -> Result<Self::Act, MmprojError>;
    /// `build_norm` over rows of `width`.
    fn norm(
        &mut self,
        norm: &Norm,
        x: &Self::Act,
        width: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<Self::Act, MmprojError>;
    /// `W x + b` for `n` rows of `x`.
    fn linear(&mut self, l: &Linear, x: &Self::Act, n: usize) -> Result<Self::Act, MmprojError>;
    /// Q, K and V for `n` rows, each `n` rows of `width`.
    fn qkv(
        &mut self,
        qkv: &Qkv,
        x: &Self::Act,
        n: usize,
        width: usize,
    ) -> Result<[Self::Act; 3], MmprojError>;
    /// The rope angles of tokens at patch `(row, column)` positions.
    fn rope_table(
        &mut self,
        rope: &VisionRope,
        positions: &[(usize, usize)],
    ) -> Result<Self::Rope, MmprojError>;
    /// `x` (`[token, head, d_head]`) turned by `table`, in place.
    fn rotate(
        &mut self,
        x: &mut Self::Act,
        n_head: usize,
        rope: &VisionRope,
        table: &Self::Rope,
    ) -> Result<(), MmprojError>;
    /// `softmax(Q K^T / sqrt(d_head)) V`, `n_q` queries over `n_kv` keys of
    /// `n_head` heads, every key visible or (`window_ends`, the two
    /// counts then equal) only the token's window's.
    fn attention(
        &mut self,
        q: &Self::Act,
        k: &Self::Act,
        v: &Self::Act,
        heads: (usize, usize),
        counts: (usize, usize),
        window_ends: Option<&[usize]>,
    ) -> Result<Self::Act, MmprojError>;
    /// `acc += x`.
    fn add(&mut self, acc: &mut Self::Act, x: &Self::Act) -> Result<(), MmprojError>;
    /// `x[r] += bias` for every row of `bias.len()`.
    fn add_rows(&mut self, x: &mut Self::Act, bias: &[f32]) -> Result<(), MmprojError>;
    /// `x[r] *= scale` for every row (`ggml_mul` by a vector).
    fn mul_rows(&mut self, x: &mut Self::Act, scale: &[f32]) -> Result<(), MmprojError>;
    /// `ggml_gelu`, in place.
    fn gelu(&mut self, x: &mut Self::Act) -> Result<(), MmprojError>;
    /// `ggml_gelu_erf`, in place.
    fn gelu_erf(&mut self, x: &mut Self::Act) -> Result<(), MmprojError>;
    /// `ggml_gelu_quick` over rows of `width`, in place.
    fn gelu_quick(&mut self, x: &mut Self::Act, width: usize) -> Result<(), MmprojError>;
    /// `ggml_swiglu_split(gate, up)`.
    fn swiglu(&mut self, gate: &Self::Act, up: &Self::Act) -> Result<Self::Act, MmprojError>;
}

/// Where a graph hands its intermediates, under libmtmd's names for
/// them (`MTMD_EMBD_TENSOR`, `tools/oracle/mtmd_embd.cpp`). A backend
/// that keeps activations on a device reads one back only when there is
/// a tap to hand it to.
pub struct Tap<'t>(Option<&'t mut TapFn<'t>>);

/// What a tap is handed: the intermediate's name and its rows.
pub type TapFn<'t> = dyn FnMut(&str, &[f32]) + 't;

impl<'t> Tap<'t> {
    pub fn none() -> Self {
        Self(None)
    }

    pub fn new(f: &'t mut TapFn<'t>) -> Self {
        Self(Some(f))
    }

    pub fn emit<B: VisionOps>(
        &mut self,
        b: &mut B,
        name: impl FnOnce() -> String,
        x: &B::Act,
    ) -> Result<(), MmprojError> {
        if let Some(f) = self.0.as_mut() {
            let host = b.read(x)?;
            f(&name(), &host);
        }
        Ok(())
    }
}

/// The host CPU, in ggml's CPU arithmetic ([`super::ops`]).
pub struct Host;

impl VisionOps for Host {
    type Act = Vec<f32>;
    type Rope = Vec<Vec<(f32, f32)>>;

    fn upload(&mut self, host: Vec<f32>) -> Result<Vec<f32>, MmprojError> {
        Ok(host)
    }

    fn read(&mut self, x: &Vec<f32>) -> Result<Vec<f32>, MmprojError> {
        Ok(x.clone())
    }

    fn download(&mut self, x: Vec<f32>) -> Result<Vec<f32>, MmprojError> {
        Ok(x)
    }

    /// `ggml_conv_2d` is `im2col` into f16, then `ggml_mul_mat(im2col,
    /// kernel)`: an F16 `src0` of one row per patch against the
    /// kernel's `n_embd` columns ([`mul_mat_f16`]), each kernel's added
    /// in order (`ggml_add`), then put in `order`.
    fn patches(
        &mut self,
        kernels: &[Matrix],
        cols: &[f16],
        k: usize,
        order: &[usize],
    ) -> Result<Vec<f32>, MmprojError> {
        let Some(first) = kernels.first() else {
            return Err(MmprojError::Invalid(
                "a patch embedding with no kernel".into(),
            ));
        };
        let e = first.rows();
        let n_patches = order.len();
        let conv = |m: &Matrix| match m {
            Matrix::F32 { data, .. } => Ok(mul_mat_f16(cols, k, Cols::F32(data), e)),
            Matrix::F16 { data, .. } => Ok(mul_mat_f16(cols, k, Cols::F16(data), e)),
            // The loader refuses these (`Reader::patch_kernel`).
            Matrix::Bf16 { .. } | Matrix::Q8_0 { .. } | Matrix::Q4_1 { .. } => Err(
                MmprojError::Refused(format!("a {} patch kernel", m.type_name())),
            ),
        };
        let mut sum = conv(first)?;
        for m in &kernels[1..] {
            for (s, c) in sum.iter_mut().zip(conv(m)?) {
                *s += c;
            }
        }
        let mut out = vec![0f32; n_patches * e];
        for (t, &at) in order.iter().enumerate() {
            for oc in 0..e {
                out[t * e + oc] = sum[oc * n_patches + at];
            }
        }
        Ok(out)
    }

    fn norm(
        &mut self,
        norm: &Norm,
        x: &Vec<f32>,
        width: usize,
        eps: f32,
        kind: NormKind,
    ) -> Result<Vec<f32>, MmprojError> {
        Ok(norm.forward(x, width, eps, kind))
    }

    fn linear(&mut self, l: &Linear, x: &Vec<f32>, n: usize) -> Result<Vec<f32>, MmprojError> {
        Ok(l.forward(x, n))
    }

    fn qkv(
        &mut self,
        qkv: &Qkv,
        x: &Vec<f32>,
        n: usize,
        width: usize,
    ) -> Result<[Vec<f32>; 3], MmprojError> {
        Ok(qkv.forward(x, n, width))
    }

    fn rope_table(
        &mut self,
        rope: &VisionRope,
        positions: &[(usize, usize)],
    ) -> Result<Self::Rope, MmprojError> {
        Ok(positions.iter().map(|&(y, x)| rope.cache(y, x)).collect())
    }

    fn rotate(
        &mut self,
        x: &mut Vec<f32>,
        n_head: usize,
        rope: &VisionRope,
        table: &Self::Rope,
    ) -> Result<(), MmprojError> {
        let d = x.len() / table.len().max(1) / n_head.max(1);
        for (t, cache) in table.iter().enumerate() {
            for h in 0..n_head {
                let at = (t * n_head + h) * d;
                rope.rotate(&mut x[at..at + d], cache);
            }
        }
        Ok(())
    }

    fn attention(
        &mut self,
        q: &Vec<f32>,
        k: &Vec<f32>,
        v: &Vec<f32>,
        (n_head, d_head): (usize, usize),
        counts: (usize, usize),
        window_ends: Option<&[usize]>,
    ) -> Result<Vec<f32>, MmprojError> {
        Ok(bidirectional_attention(
            q,
            k,
            v,
            (n_head, n_head),
            d_head,
            counts,
            1.0 / (d_head as f32).sqrt(),
            window_ends.map_or(EncoderMask::None, EncoderMask::Windows),
        ))
    }

    fn add(&mut self, acc: &mut Vec<f32>, x: &Vec<f32>) -> Result<(), MmprojError> {
        for (c, r) in acc.iter_mut().zip(x) {
            *c += r;
        }
        Ok(())
    }

    fn add_rows(&mut self, x: &mut Vec<f32>, bias: &[f32]) -> Result<(), MmprojError> {
        for row in x.chunks_exact_mut(bias.len()) {
            for (v, b) in row.iter_mut().zip(bias) {
                *v += b;
            }
        }
        Ok(())
    }

    fn mul_rows(&mut self, x: &mut Vec<f32>, scale: &[f32]) -> Result<(), MmprojError> {
        for row in x.chunks_exact_mut(scale.len()) {
            for (v, s) in row.iter_mut().zip(scale) {
                *v *= s;
            }
        }
        Ok(())
    }

    fn gelu(&mut self, x: &mut Vec<f32>) -> Result<(), MmprojError> {
        frink_core::ggml_gelu::vec_gelu(x);
        Ok(())
    }

    /// `ggml_vec_gelu_erf_f32`: scalar `erff` on every ISA.
    fn gelu_erf(&mut self, x: &mut Vec<f32>) -> Result<(), MmprojError> {
        for v in x.iter_mut() {
            *v = frink_core::erf::gelu_erf(*v);
        }
        Ok(())
    }

    fn gelu_quick(&mut self, x: &mut Vec<f32>, width: usize) -> Result<(), MmprojError> {
        for row in x.chunks_exact_mut(width) {
            gelu_quick_row(row);
        }
        Ok(())
    }

    /// `silu(gate) * up` with ggml's vector `ggml_v_silu` per ISA.
    fn swiglu(&mut self, gate: &Vec<f32>, up: &Vec<f32>) -> Result<Vec<f32>, MmprojError> {
        Ok(frink_core::matmul::swiglu(gate, up))
    }
}
