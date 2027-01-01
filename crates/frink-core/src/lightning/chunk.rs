//! Lightning attention over a chunk of tokens, in the four products of
//! `minimax-01.cpp:315-388`. Only ggml-metal's GEMM needs it: see
//! [`super`].

use crate::tensor::Tensor;

/// The most tokens llama.cpp gives the graph at once (its default
/// `n_ubatch`). Token by token matrices are this wide at most.
pub const N_UBATCH: usize = 512;

/// `slices` products of computed tensors: `x[s] · w[s]ᵀ` of `w[s]`,
/// `[rows][cols]`, and `x[s]`, `[batch][cols]`, as `[batch][rows]`.
pub struct Product<'a> {
    pub w: &'a [f32],
    pub x: &'a [f32],
    pub slices: usize,
    pub rows: usize,
    pub cols: usize,
    pub batch: usize,
}

impl Product<'_> {
    /// In f32 on the host, as ggml-metal's f32 kernels multiply: only a
    /// chunk that needs its GEMM ([`rounds`]) has such products at all.
    pub fn exact(&self) -> Vec<f32> {
        let (matrix, input) = (self.rows * self.cols, self.batch * self.cols);
        (0..self.slices)
            .flat_map(|s| {
                let w = self.w[s * matrix..(s + 1) * matrix].to_vec();
                let x = self.x[s * input..(s + 1) * input].to_vec();
                crate::matmul::matmul_f32_for_metal(
                    &Tensor::new(x, vec![self.batch, self.cols]),
                    &Tensor::new(w, vec![self.rows, self.cols]),
                )
                .data
            })
            .collect()
    }

    /// As the backend in use multiplies it: on Metal in the GEMM where
    /// ggml-metal would, in f32 otherwise.
    pub fn run(&self) -> Vec<f32> {
        #[cfg(feature = "metal")]
        if crate::weight_matrix::metal_dense_enabled() {
            let p = frink_metal::gpu::ComputedProduct {
                w: self.w,
                x: self.x,
                slices: self.slices,
                rows: self.rows,
                cols: self.cols,
                batch: self.batch,
            };
            match frink_metal::gpu::launch_computed_gemm(&p) {
                Ok(Some(out)) => return out,
                Ok(None) => {}
                Err(e) => eprintln!("frink: Metal f32 GEMM failed, the host multiplies: {e}"),
            }
        }
        self.exact()
    }
}

/// Whether one of the four products over `n` tokens rounds on the backend
/// in use. Two are over the head's width and two over the tokens.
pub fn rounds(head_dim: usize, n: usize) -> bool {
    #[cfg(feature = "metal")]
    if crate::weight_matrix::metal_dense_enabled() {
        use frink_metal::gpu::f32_takes_gemm;
        return f32_takes_gemm(head_dim, n) || f32_takes_gemm(n, n) || f32_takes_gemm(n, head_dim);
    }
    let _ = (head_dim, n);
    false
}

/// `n` tokens of one sequence, `q`, `k` and `v` as `[heads][n][head_dim]`.
pub struct Chunk<'a> {
    pub q: &'a [f32],
    pub k: &'a [f32],
    pub v: &'a [f32],
    pub n: usize,
    pub head_dim: usize,
    /// One a head ([`super::slopes`]).
    pub slopes: &'a [f32],
    /// The layer's ([`super::slope_scale`]).
    pub scale: f32,
}

impl Chunk<'_> {
    /// `[heads][n][head_dim]`, and `state` past the chunk. `state` is laid
    /// out as [`super::lightning_step`] has it, a head after the other.
    /// Every product goes through `product`.
    pub fn run(&self, state: &mut [f32], product: impl Fn(&Product<'_>) -> Vec<f32>) -> Vec<f32> {
        let (n, d, heads) = (self.n, self.head_dim, self.slopes.len());
        for part in [self.q, self.k, self.v] {
            assert_eq!(part.len(), heads * n * d);
        }
        assert_eq!(state.len(), heads * d * d);
        let decay = |h: usize, steps: usize| (-self.slopes[h] * steps as f32 * self.scale).exp();
        // Each head's `[rows][cols]` as `[cols][rows]`.
        let turned = |m: &[f32], rows: usize, cols: usize| -> Vec<f32> {
            m.chunks(rows * cols)
                .flat_map(|m| (0..cols).flat_map(move |c| (0..rows).map(move |r| m[r * cols + c])))
                .collect()
        };
        // Row `t` of head `h` times `by(h, t)`.
        let decayed = |m: &[f32], by: &dyn Fn(usize, usize) -> f32| -> Vec<f32> {
            let rows = m.chunks(d).enumerate();
            rows.flat_map(|(i, row)| {
                let f = by(i / n, i % n);
                row.iter().map(move |x| x * f)
            })
            .collect()
        };
        let over = |w: &[f32], x: &[f32], rows: usize, cols: usize, batch: usize| {
            product(&Product {
                w,
                x,
                slices: heads,
                rows,
                cols,
                batch,
            })
        };

        // `qkv_none_diag`: what came before the chunk.
        let q_s = decayed(self.q, &|h, t| decay(h, t + 1));
        let mut out = over(&turned(state, d, d), &q_s, d, d, n);

        // `qk`, decayed by the distance, nothing from a later token.
        let mut qk = over(self.k, self.q, n, d, n);
        for (h, of_head) in qk.chunks_mut(n * n).enumerate() {
            let by_distance: Vec<f32> = (0..n).map(|s| decay(h, s)).collect();
            for (j, row) in of_head.chunks_mut(n).enumerate() {
                for (i, x) in row.iter_mut().enumerate() {
                    *x *= if i <= j { by_distance[j - i] } else { 0.0 };
                }
            }
        }
        let v_turned = turned(self.v, n, d);
        let within = over(&v_turned, &qk, d, n, n);
        for (o, x) in out.iter_mut().zip(within) {
            *o += x;
        }

        // `kv_cur`, `[v][k]` a head, on the decayed state.
        let k_s = decayed(self.k, &|h, t| decay(h, n - t - 1));
        let fresh = over(&turned(&k_s, n, d), &v_turned, d, n, d);
        for ((h, of_head), fresh) in state
            .chunks_mut(d * d)
            .enumerate()
            .zip(turned(&fresh, d, d).chunks(d * d))
        {
            let whole = decay(h, n);
            for (s, x) in of_head.iter_mut().zip(fresh) {
                *s = *s * whole + x;
            }
        }
        out
    }
}

#[cfg(test)]
mod tests;
